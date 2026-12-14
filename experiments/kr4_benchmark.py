"""KR4 benchmark: shared-energy DBPCN vs ELBO-PCN."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import jax
import numpy as np

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.linear_gaussian as lg
from bpcn.data.types import Targets
from bpcn.utils import MIN_WEIGHT_LOG_VARIANCE
from experiments._artifacts import atomic_write_json

ELBO_PCN_ROOT = Path(r"C:\Users\HP\Documents\ELBO-PCN")
ELBO_PCN_PYTHON = ELBO_PCN_ROOT / ".venv" / "Scripts" / "python.exe"
ELBO_PCN_ENTRY = ELBO_PCN_ROOT / "scripts" / "kr4_entry.py"
SCRATCH_DIR = Path(__file__).resolve().parents[1] / "runs" / "benchmark" / "npz_cache"


class _DuckLayer:

    def __init__(self, mean: np.ndarray, variance: np.ndarray, residual_variance: np.ndarray | None = None):
        self.mean = mean
        self._variance = variance
        self.residual_variance = residual_variance

    def weight_variance(self) -> np.ndarray:
        return self._variance


@dataclass
class ElboOutcome:
    cell: lg.CellResult
    weight_mean: np.ndarray
    weight_variance: np.ndarray
    bias_mean: np.ndarray
    bias_variance: np.ndarray
    mean_v_z: np.ndarray
    mean_v_p: np.ndarray
    wall_clock_seconds: float


def _write_input_npz(path: Path, spec: lg.CellSpec, protocol: lg._Protocol, data, seed: int,
                      downstream_noise_correction: bool = False) -> None:
    dimension = protocol.dimension
    frozen_mean = np.eye(dimension, dtype=np.float64)
    frozen_variance = np.full((dimension, dimension), float(np.exp(MIN_WEIGHT_LOG_VARIANCE)))
    np.savez(
        path,
        inputs=data.train_inputs.astype(np.float32),
        targets=data.train_targets.astype(np.float32),
        frozen_weight_mean=frozen_mean.astype(np.float32),
        frozen_weight_variance=frozen_variance.astype(np.float32),
        hidden_residual_variance=np.asarray(lg._hidden_residual_variance(spec.stage, protocol), np.float64),
        output_residual_variance=np.asarray(spec.output_residual_variance, np.float64),
        prior_std=np.asarray(protocol.prior_std, np.float64),
        batch_size=np.asarray(protocol.batch_size, np.int64),
        max_epochs=np.asarray(protocol.max_epochs, np.int64),
        convergence_tolerance=np.asarray(protocol.convergence_tolerance, np.float64),
        convergence_patience=np.asarray(protocol.convergence_patience, np.int64),
        seed=np.asarray(seed, np.int64),
        downstream_noise_correction=np.asarray(int(downstream_noise_correction), np.int64),
    )


def _run_entry_script(input_path: Path, output_path: Path, timeout: float = 3600.0) -> None:
    if not ELBO_PCN_PYTHON.exists():
        raise FileNotFoundError(f"ELBO-PCN venv python not found at {ELBO_PCN_PYTHON}")
    if not ELBO_PCN_ENTRY.exists():
        raise FileNotFoundError(f"ELBO-PCN entry script not found at {ELBO_PCN_ENTRY}")
    result = subprocess.run(
        [str(ELBO_PCN_PYTHON), str(ELBO_PCN_ENTRY), str(input_path), str(output_path)],
        cwd=str(ELBO_PCN_ROOT), capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ELBO-PCN entry script failed (exit {result.returncode}):\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )


@contextlib.contextmanager
def _elbo_predictive_nll(bias_mean: np.ndarray, hidden_residual_variance: float, output_residual_variance: float):
    """ELBO-PC predictive moments for the dbpcn_predictive_nll metric during one call."""
    original = lg._dbpcn_predictive_nll

    def elbo_nll(network, test_inputs, test_targets) -> float:
        layer = network.layers[0]
        mean = np.asarray(test_inputs, np.float64) @ np.asarray(layer.mean, np.float64).T + bias_mean
        variance = (
            hidden_residual_variance
            + (np.asarray(test_inputs, np.float64) ** 2) @ np.asarray(layer.weight_variance(), np.float64).T
            + output_residual_variance
        )
        residual = np.asarray(test_targets, np.float64) - mean
        per_dim = 0.5 * (np.log(2.0 * np.pi * variance) + residual ** 2 / variance)
        return float(per_dim.sum(axis=1).mean())

    lg._dbpcn_predictive_nll = elbo_nll
    try:
        yield
    finally:
        lg._dbpcn_predictive_nll = original


def train_and_grade(spec: lg.CellSpec, protocol: lg._Protocol, data, seed: int = 0,
                     scratch_dir: Path = SCRATCH_DIR, downstream_noise_correction: bool = False) -> ElboOutcome:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_corrected" if downstream_noise_correction else ""
    input_path = scratch_dir / f"{spec.cell_id}_seed{seed}{suffix}_in.npz"
    output_path = scratch_dir / f"{spec.cell_id}_seed{seed}{suffix}_out.npz"
    _write_input_npz(input_path, spec, protocol, data, seed, downstream_noise_correction)
    start = time.perf_counter()
    _run_entry_script(input_path, output_path)
    wall_clock_total = time.perf_counter() - start

    with np.load(output_path) as out:
        weight_mean = np.asarray(out["weight_mean"], np.float64)
        weight_variance = np.asarray(out["weight_variance"], np.float64)
        bias_mean = np.asarray(out["bias_mean"], np.float64)
        bias_variance = np.asarray(out["bias_variance"], np.float64)
        epochs = int(out["epochs"])
        status = str(out["status"])
        wall_clock_seconds = float(out["wall_clock_seconds"])
        mean_v_z = np.asarray(out["mean_v_z"], np.float64)
        mean_v_p = np.asarray(out["mean_v_p"], np.float64)

    frozen_mean = np.eye(protocol.dimension, dtype=np.float64)
    frozen_variance = np.full((protocol.dimension, protocol.dimension), float(np.exp(MIN_WEIGHT_LOG_VARIANCE)))
    network = type("ElboDuckNetwork", (), {})()
    network.layers = (_DuckLayer(weight_mean, weight_variance), _DuckLayer(frozen_mean, frozen_variance))

    noise_covariance = lg._noise_covariance(spec, data.true_weight, protocol)
    exact = lg._exact_posterior(data.train_inputs, data.train_targets, noise_covariance, protocol.prior_std)
    metrics = None
    if status != "NON_FINITE":
        h = lg._hidden_residual_variance(spec.stage, protocol)
        with _elbo_predictive_nll(bias_mean, h, spec.output_residual_variance):
            metrics = lg._cell_metrics(network, spec, exact, data, protocol)
    target_variance = lg._resolve_target_variance(spec, protocol)
    off_diagonal = noise_covariance - np.diag(np.diag(noise_covariance))
    cell = lg.CellResult(
        spec=spec, status=status, converged=(status == "COMPLETE"), epochs=epochs,
        final_mean_delta=None, final_log_variance_delta=None,
        target_variance=target_variance, hidden_residual_variance=lg._hidden_residual_variance(spec.stage, protocol),
        noise_diagonal_mean=float(np.diag(noise_covariance).mean()), noise_off_diagonal_max=float(np.abs(off_diagonal).max()),
        metrics=metrics, stationarity=None, history_tail=(),
    )
    return ElboOutcome(cell=cell, weight_mean=weight_mean, weight_variance=weight_variance,
                       bias_mean=bias_mean, bias_variance=bias_variance,
                       mean_v_z=mean_v_z, mean_v_p=mean_v_p, wall_clock_seconds=wall_clock_seconds)


def run_twelve_cell_elbo(max_epochs: int = 4000, seed: int = 0) -> Mapping[str, Any]:
    """T1 cross-check: ELBO-PC only, 12 Stage-B cells, protocol-noise mapping, this repo's own
    grader. Compare per cell against ELBO-PCN/docs/cp4lg_findings.md §3a."""
    protocol = replace(lg._Protocol(), max_epochs=max_epochs)
    cells = {}
    per_cell = []
    for case in lg._CASES:
        for output_variance in protocol.output_residual_variances:
            for target_mode in lg._TARGET_VARIANCE_MODES:
                spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                data = lg._make_dataset(spec, protocol)
                outcome = train_and_grade(spec, protocol, data, seed=seed)
                cells[spec.cell_id] = outcome.cell
                m = outcome.cell.metrics
                per_cell.append({
                    "cell_id": spec.cell_id, "status": outcome.cell.status, "epochs": outcome.cell.epochs,
                    "wall_clock_seconds": outcome.wall_clock_seconds,
                    "relative_mean_error": m.relative_mean_error if m else None,
                    "relative_variance_error": m.relative_variance_error if m else None,
                    "weight_variance_ratio": m.weight_variance_ratio if m else None,
                    "coverage_95": m.coverage_95 if m else None,
                })
                print(f"{spec.cell_id:45s} status={outcome.cell.status:13s} epochs={outcome.cell.epochs:5d} "
                      f"ratio={per_cell[-1]['weight_variance_ratio']:.4g} "
                      f"wall_clock={outcome.wall_clock_seconds:.1f}s", flush=True)

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    print(f"classification: {classification['status']} -- {classification['summary']}")
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


# cp4lg_findings.md §3a, seed 0, max_epochs 4000, protocol-noise mapping -- read, not re-derived.
_CP4LG_T1_REFERENCE = {
    "B_hidden__independent__b0p01__yv_matched": {"relative_variance_error": 0.5134, "weight_variance_ratio": 0.4865},
    "B_hidden__independent__b0p1__yv_matched": {"relative_variance_error": 0.9115, "weight_variance_ratio": 0.0885},
    "B_hidden__duplicate_agree__b0p01__yv_matched": {"relative_variance_error": 0.5419, "weight_variance_ratio": 0.4583},
    "B_hidden__duplicate_agree__b0p1__yv_matched": {"relative_variance_error": 0.9167, "weight_variance_ratio": 0.0834},
    "B_hidden__collinear__b0p01__yv_matched": {"relative_variance_error": 0.0000, "weight_variance_ratio": 1.0000},
    "B_hidden__collinear__b0p1__yv_matched": {"relative_variance_error": 0.0004, "weight_variance_ratio": 0.9996},
}


def compare_t1_to_cp4lg(result: Mapping[str, Any], threshold: float = 0.02) -> list:
    flags = []
    by_cell = {row["cell_id"]: row for row in result["per_cell"]}
    for cell_id, row in by_cell.items():
        base_id = cell_id.replace("yv_production", "yv_matched")
        ref = _CP4LG_T1_REFERENCE.get(base_id)
        if ref is None or row["weight_variance_ratio"] is None:
            continue
        rel_diff = abs(row["weight_variance_ratio"] - ref["weight_variance_ratio"]) / max(abs(ref["weight_variance_ratio"]), 1e-12)
        if rel_diff > threshold:
            flags.append({"cell_id": cell_id, "this_run": row["weight_variance_ratio"],
                          "cp4lg": ref["weight_variance_ratio"], "relative_difference": rel_diff})
    return flags


def run_downstream_correction_test(max_epochs: int = 4000, seed: int = 0) -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=max_epochs)
    cells = [
        lg.CellSpec("B_hidden", "independent", 0.01, "matched"),
        lg.CellSpec("B_hidden", "independent", 0.1, "matched"),
        lg.CellSpec("B_hidden", "duplicate_agree", 0.1, "matched"),
    ]
    rows = []
    for spec in cells:
        data = lg._make_dataset(spec, protocol)
        for corrected in (False, True):
            outcome = train_and_grade(spec, protocol, data, seed=seed, downstream_noise_correction=corrected)
            m = outcome.cell.metrics
            row = {
                "cell_id": spec.cell_id, "corrected": corrected, "status": outcome.cell.status,
                "epochs": outcome.cell.epochs,
                "weight_variance_ratio": m.weight_variance_ratio if m else None,
                "relative_variance_error": m.relative_variance_error if m else None,
            }
            rows.append(row)
            print(f"{spec.cell_id:45s} corrected={corrected!s:5s} status={outcome.cell.status:13s} "
                  f"ratio={row['weight_variance_ratio']}", flush=True)
    return {"rows": rows}


def run_twelve_cell_elbo_multiseed(seeds=(0, 1, 2), max_epochs: int = 4000,
                                    downstream_noise_correction: bool = False) -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=max_epochs)
    per_seed = {}
    for seed in seeds:
        cells = {}
        per_cell = []
        for case in lg._CASES:
            for output_variance in protocol.output_residual_variances:
                for target_mode in lg._TARGET_VARIANCE_MODES:
                    spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                    data = lg._make_dataset(spec, protocol)
                    outcome = train_and_grade(spec, protocol, data, seed=seed,
                                               downstream_noise_correction=downstream_noise_correction)
                    cells[spec.cell_id] = outcome.cell
                    m = outcome.cell.metrics
                    per_cell.append({
                        "cell_id": spec.cell_id, "status": outcome.cell.status, "epochs": outcome.cell.epochs,
                        "wall_clock_seconds": outcome.wall_clock_seconds,
                        "relative_mean_error": m.relative_mean_error if m else None,
                        "relative_variance_error": m.relative_variance_error if m else None,
                        "weight_variance_ratio": m.weight_variance_ratio if m else None,
                        "coverage_95": m.coverage_95 if m else None,
                    })
                    print(f"seed={seed} {spec.cell_id:45s} status={outcome.cell.status:13s} "
                          f"epochs={outcome.cell.epochs:5d} ratio={per_cell[-1]['weight_variance_ratio']:.4g}", flush=True)
        gates = lg._evaluate_gates(cells, protocol)
        classification = lg._classify(gates, cells, protocol)
        print(f"seed={seed} classification: {classification['status']} -- {classification['summary']}", flush=True)
        per_seed[seed] = {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}
    return {"per_seed": per_seed, "downstream_noise_correction": downstream_noise_correction}


def run_n_sweep_elbo(seeds=(0, 1, 2), downstream_noise_correction: bool = False,
                      n_values=(124, 252, 500, 1000, 2000, 4000)) -> Mapping[str, Any]:
    """Step 5(d): ELBO-PC N sweep (tracking, reference cell), with or without the correction."""
    base = lg._Protocol()
    rows = []
    for n in n_values:
        for seed in seeds:
            protocol = replace(
                base, training_samples=n, batch_size=n // 4,
                data_seed=base.data_seed + seed, network_seed=base.network_seed + seed,
                training_seed=base.training_seed + seed,
            )
            spec = amb._SPEC
            data = lg._make_dataset(spec, protocol)
            outcome = train_and_grade(spec, protocol, data, seed=seed,
                                       downstream_noise_correction=downstream_noise_correction)
            m = outcome.cell.metrics
            row = {"n": n, "seed": seed, "status": outcome.cell.status, "epochs": outcome.cell.epochs,
                   "weight_variance_ratio": m.weight_variance_ratio if m else None}
            if m is not None:
                row["weight_variance"] = float(np.asarray(outcome.cell.metrics.mean_weight_variance))
            rows.append(row)
            print(f"N={n:5d} seed={seed} status={outcome.cell.status:13s} ratio={row['weight_variance_ratio']}", flush=True)

    converged = [r for r in rows if r["status"] == "COMPLETE"]
    fit = None
    if len({r["n"] for r in converged}) >= 2:
        from scipy.stats import linregress
        result = linregress(np.log([r["n"] for r in converged]), np.log([r["weight_variance"] for r in converged]))
        fit = {"slope": float(result.slope), "se": float(result.stderr), "r2": float(result.rvalue ** 2)}
        print(f"ELBO N-slope (corrected={downstream_noise_correction}): {fit['slope']:.4f} +- {fit['se']:.4f}", flush=True)
    return {"rows": rows, "fit": fit, "downstream_noise_correction": downstream_noise_correction}


class _DuckTargets:
    def __init__(self, mean):
        self.mean = mean


class _DuckBatch:
    def __init__(self, inputs, targets_mean):
        self.inputs = inputs
        self.targets = _DuckTargets(targets_mean)


def run_wald_on_elbo_twelve_cell(seeds=(0, 1, 2), max_epochs: int = 4000) -> Mapping[str, Any]:
    import experiments.diagnostic_p5h_layer_wald_test as p5h

    protocol = replace(lg._Protocol(), max_epochs=max_epochs)
    per_seed = {}
    for seed in seeds:
        cells = {}
        per_cell = []
        for case in lg._CASES:
            for output_variance in protocol.output_residual_variances:
                for target_mode in lg._TARGET_VARIANCE_MODES:
                    spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                    data = lg._make_dataset(spec, protocol)
                    outcome = train_and_grade(spec, protocol, data, seed=seed)
                    noise_covariance = lg._noise_covariance(spec, data.true_weight, protocol)
                    exact = lg._exact_posterior(data.train_inputs, data.train_targets, noise_covariance, protocol.prior_std)
                    cell = outcome.cell
                    wald_info = None
                    if outcome.cell.status != "NON_FINITE":
                        frozen = _DuckLayer(np.eye(protocol.dimension), np.full((protocol.dimension, protocol.dimension), 1e-6),
                                            residual_variance=np.full((protocol.dimension,), spec.output_residual_variance))
                        network = type("ElboWaldNet", (), {})()
                        network.layers = (_DuckLayer(outcome.weight_mean, outcome.weight_variance), frozen)
                        batch = _DuckBatch(data.train_inputs, data.train_targets)
                        wald_info = p5h._raw_residual_regression_full_cov(network, [batch])
                        total_layer = _DuckLayer(outcome.weight_mean, wald_info["total_sigma2"])
                        total_network = type("ElboWaldTotalNet", (), {})()
                        total_network.layers = (total_layer, _DuckLayer(np.eye(protocol.dimension),
                                                 np.full((protocol.dimension, protocol.dimension), 1e-6)))
                        h = lg._hidden_residual_variance(spec.stage, protocol)
                        with _elbo_predictive_nll(outcome.bias_mean, h, spec.output_residual_variance):
                            metrics = lg._cell_metrics(total_network, spec, exact, data, protocol)
                        cell = replace(cell, metrics=metrics)
                    cells[spec.cell_id] = cell
                    per_cell.append({
                        "cell_id": spec.cell_id, "status": cell.status,
                        "wald": wald_info["wald"] if wald_info else None,
                        "p_value": wald_info["p_value"] if wald_info else None,
                        "detected": wald_info["detected"] if wald_info else None,
                        "weight_variance_ratio": cell.metrics.weight_variance_ratio if cell.metrics else None,
                    })
                    print(f"seed={seed} {spec.cell_id:45s} status={cell.status:13s} "
                          f"wald={per_cell[-1]['wald']} p={per_cell[-1]['p_value']} "
                          f"detected={per_cell[-1]['detected']} ratio={per_cell[-1]['weight_variance_ratio']}", flush=True)
        gates = lg._evaluate_gates(cells, protocol)
        classification = lg._classify(gates, cells, protocol)
        print(f"seed={seed} ELBO+W classification: {classification['status']} -- {classification['summary']}", flush=True)
        per_seed[seed] = {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}
    return {"per_seed": per_seed}


def _elbo_raw_e2(outcome: ElboOutcome, data) -> float:
    predictive_mean = data.train_inputs @ outcome.weight_mean.T
    return float(np.mean((data.train_targets - predictive_mean) ** 2))


def run_ambiguous_benchmark_elbo(seeds=(0, 1, 2), downstream_noise_correction: bool = False,
                                  calibration_candidates=(0.01, 1.0, 3.0, 6.0, 8.0, 9.0, 12.0, 16.0, 24.0, 32.0)
                                  ) -> Mapping[str, Any]:
    protocol = lg._Protocol()

    def run_condition(seed_offset, ambiguous, hidden_variance):
        spec = amb._SPEC
        data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
        outcome = train_and_grade(spec, protocol, data, seed=seed_offset,
                                   downstream_noise_correction=downstream_noise_correction)
        row = {"status": outcome.cell.status, "epochs": outcome.cell.epochs, "hidden_variance_used": hidden_variance}
        if outcome.cell.status != "NON_FINITE":
            row["weight_variance"] = float(outcome.weight_variance.mean())
            row["e_mean_sq_raw"] = _elbo_raw_e2(outcome, data)
            row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
        return row

    ambiguous_row = run_condition(0, True, 0.01)
    target_e2 = ambiguous_row.get("e_mean_sq_raw")
    print(f"ELBO ambiguous e_mean_sq_raw (seed 0, target) = {target_e2}", flush=True)

    attempts = []
    for candidate in calibration_candidates:
        row = run_condition(0, False, candidate)
        attempts.append({"hidden_variance": candidate, **row})
        print(f"  calib hv={candidate:.4g} -> status={row['status']} e2={row.get('e_mean_sq_raw')}", flush=True)
    valid = [a for a in attempts if a.get("status") == "COMPLETE" and "e_mean_sq_raw" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq_raw"] - target_e2)) if valid else None
    matched_variance = best["hidden_variance"] if best else 0.01
    achieved_ratio = (best["e_mean_sq_raw"] / target_e2) if best else None
    within_tolerance = abs(achieved_ratio - 1.0) <= 0.10 if achieved_ratio else False
    print(f"ELBO chosen hidden_variance={matched_variance} ratio_to_target={achieved_ratio} within_10pct={within_tolerance}", flush=True)

    trials = []
    for seed in seeds:
        trial = {"seed": seed, "conditions": {}}
        for name, ambiguous_flag, hidden_variance in (
            ("clean", False, 0.01), ("noise_matched_clean", False, matched_variance), ("ambiguous", True, 0.01),
        ):
            row = run_condition(seed, ambiguous_flag, hidden_variance)
            trial["conditions"][name] = row
            print(f"seed={seed} {name:20s} status={row['status']} weight_var={row.get('weight_variance')} "
                  f"e2={row.get('e_mean_sq_raw')}", flush=True)
        if all(trial["conditions"][c]["status"] == "COMPLETE" for c in ("ambiguous", "noise_matched_clean")):
            trial["ambiguous_over_noise_matched_ratio"] = (
                trial["conditions"]["ambiguous"]["weight_variance"] / trial["conditions"]["noise_matched_clean"]["weight_variance"]
            )
            trial["ambiguous_sigma2_over_mean_true_w2"] = (
                trial["conditions"]["ambiguous"]["weight_variance"] / trial["conditions"]["ambiguous"]["mean_true_weight_sq"]
            )
        trials.append(trial)

    ratios = [t["ambiguous_over_noise_matched_ratio"] for t in trials if "ambiguous_over_noise_matched_ratio" in t]
    sigma2_over_true = [t["ambiguous_sigma2_over_mean_true_w2"] for t in trials if "ambiguous_sigma2_over_mean_true_w2" in t]
    print(f"ELBO (corrected={downstream_noise_correction}) HEADLINE: mean ratio(amb/nmc)="
          f"{np.mean(ratios) if ratios else 'n/a'} amb_sigma2/mean(W_true^2)={np.mean(sigma2_over_true) if sigma2_over_true else 'n/a'}", flush=True)
    return {
        "downstream_noise_correction": downstream_noise_correction,
        "calibration_target_e2": target_e2, "calibration_attempts": attempts,
        "chosen_hidden_variance": matched_variance, "achieved_e2_ratio_to_target": achieved_ratio,
        "within_10pct_tolerance": within_tolerance, "trials": trials,
        "summary": {"mean_ambiguous_over_noise_matched_ratio": float(np.mean(ratios)) if ratios else None,
                    "mean_ambiguous_sigma2_over_mean_true_w2": float(np.mean(sigma2_over_true)) if sigma2_over_true else None},
    }


ELBO_PCN_T4_ENTRY = ELBO_PCN_ROOT / "scripts" / "kr4_t4_entry.py"


def _write_t4_input_npz(path: Path, protocol, data, seed: int, downstream_noise_correction: bool = False,
                         inference_num_steps: int = 20) -> None:
    d = protocol.dimension
    frozen_variance = np.full((d, d), 1e-6)
    np.savez(
        path,
        inputs=data.train_inputs.astype(np.float32), targets=data.train_targets.astype(np.float32),
        frozen1_weight_mean=data.W2.astype(np.float32), frozen1_weight_variance=frozen_variance.astype(np.float32),
        frozen2_weight_mean=data.W3.astype(np.float32), frozen2_weight_variance=frozen_variance.astype(np.float32),
        h1=np.asarray(protocol.h1, np.float64), h2=np.asarray(protocol.h2, np.float64),
        b=np.asarray(protocol.b, np.float64), prior_std=np.asarray(protocol.prior_std, np.float64),
        batch_size=np.asarray(protocol.batch_size, np.int64), max_epochs=np.asarray(protocol.max_epochs, np.int64),
        convergence_tolerance=np.asarray(protocol.convergence_tolerance, np.float64),
        convergence_patience=np.asarray(protocol.convergence_patience, np.int64),
        seed=np.asarray(seed, np.int64),
        downstream_noise_correction=np.asarray(int(downstream_noise_correction), np.int64),
        inference_num_steps=np.asarray(inference_num_steps, np.int64),
    )


def _run_t4_entry_script(input_path: Path, output_path: Path, timeout: float = 3600.0) -> None:
    if not ELBO_PCN_T4_ENTRY.exists():
        raise FileNotFoundError(f"ELBO-PCN T4 entry script not found at {ELBO_PCN_T4_ENTRY}")
    result = subprocess.run(
        [str(ELBO_PCN_PYTHON), str(ELBO_PCN_T4_ENTRY), str(input_path), str(output_path)],
        cwd=str(ELBO_PCN_ROOT), capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ELBO-PCN T4 entry script failed (exit {result.returncode}):\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )


def train_t4_cell_elbo(protocol, data, seed: int = 0, scratch_dir: Path = SCRATCH_DIR,
                        downstream_noise_correction: bool = False, inference_num_steps: int = 20) -> Mapping[str, Any]:
  
    import experiments.diagnostic_kr4_t4_depth as t4depth

    scratch_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_corrected" if downstream_noise_correction else ""
    suffix += "" if inference_num_steps == 20 else f"_steps{inference_num_steps}"
    input_path = scratch_dir / f"t4_seed{seed}{suffix}_in.npz"
    output_path = scratch_dir / f"t4_seed{seed}{suffix}_out.npz"
    _write_t4_input_npz(input_path, protocol, data, seed, downstream_noise_correction, inference_num_steps)
    start = time.perf_counter()
    _run_t4_entry_script(input_path, output_path)
    with np.load(output_path) as out:
        result = dict(out)

    weight_mean = np.asarray(result["weight_mean"], np.float64)
    weight_variance = np.asarray(result["weight_variance"], np.float64)
    exact = t4depth.exact_posterior_depth(data.train_inputs, data.train_targets, data.W2, data.W3,
                                           protocol.h1, protocol.h2, protocol.b, protocol.prior_std)
    d = protocol.dimension
    mean_field_optimum = (1.0 / np.diag(exact["precision"])).reshape(d, d, order="F")
    exact_mean_var = float(exact["diagonal_covariance"].mean())
    mfo_mean = float(mean_field_optimum.mean())
    trained_mean_var = float(weight_variance.mean())
    relative_mean_error = float(np.linalg.norm(weight_mean - exact["mean"]) / max(np.linalg.norm(exact["mean"]), 1e-300))
    covered = np.abs(weight_mean - exact["mean"]) <= 1.96 * np.sqrt(weight_variance)
    return {
        "status": str(result["status"]), "epochs": int(result["epochs"]),
        "wall_clock_seconds": float(result.get("wall_clock_seconds", time.perf_counter() - start)),
        "relative_mean_error": relative_mean_error,
        "weight_variance_ratio": trained_mean_var / exact_mean_var,
        "ratio_trained_mfo": trained_mean_var / mfo_mean,
        "ratio_mfo_exact": mfo_mean / exact_mean_var,
        "coverage_95": float(covered.mean()),
        "mean_weight_variance": trained_mean_var,
        "mean_exact_diagonal_covariance": exact_mean_var,
        "mean_field_optimum": mfo_mean,
        "final_rel_grad": float(result.get("final_rel_grad", float("nan"))),
    }


def run_t4_reference_cell_elbo(seeds=(0, 1, 2), max_epochs: int = 4000,
                                downstream_noise_correction: bool = False,
                                inference_num_steps: int = 20) -> Mapping[str, Any]:
    import experiments.diagnostic_kr4_t4_depth as t4depth

    rows = []
    for seed in seeds:
        protocol = replace(t4depth.DepthProtocol(), max_epochs=max_epochs,
                            data_seed=seed, network_seed=1000 + seed, training_seed=2000 + seed)
        data = t4depth.make_dataset(protocol)
        row = {"seed": seed, **train_t4_cell_elbo(protocol, data, seed=seed,
                                                    downstream_noise_correction=downstream_noise_correction,
                                                    inference_num_steps=inference_num_steps)}
        rows.append(row)
        print(f"[T4-ELBO corrected={downstream_noise_correction} steps={inference_num_steps}] seed={seed} "
              f"status={row['status']} "
              f"epochs={row['epochs']} ratio={row['weight_variance_ratio']:.4g} "
              f"ratio_trained_mfo={row['ratio_trained_mfo']:.4g} ratio_mfo_exact={row['ratio_mfo_exact']:.4g} "
              f"rel_mean_err={row['relative_mean_error']:.4g} final_rel_grad={row['final_rel_grad']:.4g}", flush=True)
    return {"rows": rows}


ELBO_PCN_MNIST_ENTRY = ELBO_PCN_ROOT / "scripts" / "kr4_mnist_entry.py"
ELBO_PCN_GRADE_PREDICTIVE_ENTRY = ELBO_PCN_ROOT / "scripts" / "kr4_grade_predictive.py"
_T6_CP4_HIDDEN_DIMS = (256, 256)  # ELBO-PC's own CP4 architecture (configs/cp4/elbo_pc.yaml), not the 3x512 used elsewhere in T6
_T6_HIDDEN_DIMS = (512, 512, 512)
_T6_NOISE_HIDDEN = 1e-2  # bpcn ModelConfig.hidden_residual_variance default, shared by all 3 hidden layers
_T6_NOISE_OUTPUT = 1e-2  # bpcn ModelConfig.output_residual_variance default -- "same output noise for both"
_T6_BATCH_SIZE = 128
_T6_SEED = 0
_T6_VAL_SIZE = 5000  # held out from the 60k training images; temperature fitted here, never on test
_T6_MC_DRAWS = 100
_T6_LEDGER_EMA_RATE = 0.02  # matches experiments._kr4_t6_ledger / ELBO-PC's own closed_form_S_from convention
_T6_STAGE8_BASELINE_CHECKPOINT = Path("runs/diagnostics/mnist_stage8_bs128/baseline")


def mc_class_probs(mu: np.ndarray, var: np.ndarray, n_draws: int = _T6_MC_DRAWS, seed: int = 0) -> np.ndarray:
    
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    n, k = mu.shape
    std = np.sqrt(np.maximum(var, 0.0))
    rng = np.random.default_rng(seed)
    out = np.zeros((n, k), dtype=np.float64)
    chunk = 2000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        draws = mu[start:end, None, :] + std[start:end, None, :] * rng.standard_normal((end - start, n_draws, k))
        winners = draws.argmax(axis=-1)
        counts = np.stack([(winners == c).sum(axis=-1) for c in range(k)], axis=-1)
        out[start:end] = counts / n_draws
    return out


def fit_temperature(mu: np.ndarray, labels: np.ndarray) -> float:
   
    from scipy.optimize import minimize_scalar

    labels = np.asarray(labels, dtype=np.int64)
    n = mu.shape[0]

    def nll_at(log_t: float) -> float:
        t = float(np.exp(log_t))
        logits = mu / t
        logits = logits - logits.max(axis=-1, keepdims=True)
        probabilities = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
        p_true = probabilities[np.arange(n), labels]
        return float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))

    result = minimize_scalar(nll_at, bounds=(np.log(1e-3), np.log(1e3)), method="bounded")
    return float(np.exp(result.x))


def classification_metrics(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15,
                            saturation_threshold: float = 0.999) -> Mapping[str, float]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n = probabilities.shape[0]
    predictions = np.argmax(probabilities, axis=-1)
    correct = predictions == labels
    accuracy = float(correct.mean())
    p_true = probabilities[np.arange(n), labels]
    nll = float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))
    confidence = probabilities.max(axis=-1)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidence > lo) & (confidence <= hi) if i > 0 else (confidence >= lo) & (confidence <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / n) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return {
        "accuracy": accuracy,
        "nll": nll,
        "ece": ece,
        "mean_p_max": float(confidence.mean()),
        "saturation_fraction": float((confidence > saturation_threshold).mean()),
        "n_bins": n_bins,
        "saturation_threshold": saturation_threshold,
        "sample_count": n,
    }


def load_t6_mnist_data(seed: int = _T6_SEED, val_size: int = _T6_VAL_SIZE):
    import experiments.mnist as mnist_module
    from bpcn.data.types import DatasetSplit

    train_full, test_split = mnist_module.load_full_mnist(seed)
    cut = len(train_full.inputs) - val_size
    train_split = DatasetSplit(train_full.inputs[:cut], train_full.labels[:cut], train_full.class_indices[:cut])
    val_split = DatasetSplit(train_full.inputs[cut:], train_full.labels[cut:], train_full.class_indices[cut:])
    return train_split, val_split, test_split


def load_t6_fashion_mnist_data(seed: int = _T6_SEED, val_size: int = _T6_VAL_SIZE):
    from bpcn.data.mnist import load_mnist_split
    from bpcn.data.types import DatasetSplit

    classes = tuple(range(10))
    train_full = load_mnist_split(classes, train=True, seed=seed, dataset="fashion_mnist")
    test_split = load_mnist_split(classes, train=False, seed=seed, dataset="fashion_mnist")
    cut = len(train_full.inputs) - val_size
    train_split = DatasetSplit(train_full.inputs[:cut], train_full.labels[:cut], train_full.class_indices[:cut])
    val_split = DatasetSplit(train_full.inputs[cut:], train_full.labels[cut:], train_full.class_indices[cut:])
    return train_split, val_split, test_split


def load_t6_mnist_data_cp4_split(val_size: int = _T6_VAL_SIZE):
    return load_t6_mnist_data(seed=0, val_size=val_size)


def _output_moments_for_split(network, split, bpcn_config, key, batch_size: int = 500):
    from bpcn.evaluation.predict import _padded_split
    from bpcn.inference.e_step import infer_target_free
    from bpcn.inference.shared_energy import output_predictive_moments

    inference = bpcn_config.evaluation.resolve_inference(bpcn_config.inference)
    sample_count, batch_count, inputs, _, _, keys = _padded_split(split, batch_size, key)
    mu_parts, var_parts = [], []
    for b in range(batch_count):
        batch_inputs = inputs[b * batch_size:(b + 1) * batch_size]
        latents = infer_target_free(network, batch_inputs, inference, key=keys[b]).latents
        predictive = output_predictive_moments(network, latents)
        mu_parts.append(np.asarray(predictive.mean))
        var_parts.append(np.asarray(predictive.variance))
    mu = np.concatenate(mu_parts, axis=0)[:sample_count]
    var = np.concatenate(var_parts, axis=0)[:sample_count]
    return mu, var


def _grade_moments(val_mu, val_labels, test_mu, test_var, test_labels) -> Mapping[str, Any]:
    primary = classification_metrics(mc_class_probs(test_mu, test_var), test_labels)
    temperature = fit_temperature(val_mu, val_labels)
    logits = test_mu / temperature
    logits = logits - logits.max(axis=-1, keepdims=True)
    temp_probabilities = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    secondary = classification_metrics(temp_probabilities, test_labels)
    return {"primary_mc": primary, "secondary_temperature_scaled": secondary, "fitted_temperature": temperature}


def train_t6_dbpcn(epochs: int, seed: int = _T6_SEED, hidden_log_variance_learning_rate: float = 5e-2,
                    hidden_weight_kl_scale: float = 1.0, ledger_fix: bool = False,
                    dataset: str = "mnist", hidden_dims: tuple[int, ...] = _T6_HIDDEN_DIMS,
                    data_override: tuple | None = None,
                    return_raw_test_moments: bool = False) -> Mapping[str, Any]:
    import experiments.mnist as mnist_module
    from bpcn import InferenceConfig, UpdateConfig, initialize_network, make_batch_step
    from bpcn.data import iter_minibatches

    if data_override is not None:
        train_split, val_split, test_split = data_override
    else:
        load = load_t6_mnist_data if dataset == "mnist" else load_t6_fashion_mnist_data
        train_split, val_split, test_split = load(seed)
    update = replace(UpdateConfig(), hidden_weight_kl_scale=hidden_weight_kl_scale,
                      hidden_log_variance_learning_rate=0.0 if ledger_fix else hidden_log_variance_learning_rate)
    settings = mnist_module.MNISTExperimentConfig(
        variant=mnist_module.MNISTVariant.GAUSSIAN_LOGITS,
        mlp_layers=tuple((d, "relu") for d in hidden_dims),
        batch_size=_T6_BATCH_SIZE, epochs=epochs, evaluate_every=max(epochs, 1), seed=seed,
        update=update, inference=InferenceConfig(),
    )
    bpcn_config = mnist_module.resolve_bpcn_config(settings)
    root_key = jax.random.PRNGKey(settings.seed)
    init_key, training_key = jax.random.split(root_key, 2)
    network = initialize_network(init_key, bpcn_config.model)

    start = time.perf_counter()
    final_estep_residual = None
    if ledger_fix:
        from experiments._kr4_t6_ledger import init_mean_a2, make_estep_residual_probe, make_ledger_batch_step

        v0 = tuple(float(bpcn_config.model.hidden_residual_variance) for _ in hidden_dims)
        batch_step = make_ledger_batch_step(bpcn_config, len(train_split.inputs), v0)
        residual_probe = make_estep_residual_probe(bpcn_config, v0)
        mean_a2 = init_mean_a2(network)
        first = True
        key = training_key
        last_batch = None
        for epoch in range(1, epochs + 1):
            for batch_index, batch in enumerate(iter_minibatches(
                train_split, batch_size=_T6_BATCH_SIZE, class_count=10,
                target_variance=settings.gaussian_target_variance, target_scale=settings.gaussian_target_scale,
                drop_last=True, shuffle_seed=seed + epoch,
            )):
                device_batch = mnist_module._device_batch(batch)
                last_batch = device_batch
                key, batch_key = jax.random.split(key)
                kappa = 1.0 if first else _T6_LEDGER_EMA_RATE
                first = False
                network, mean_a2, _, _ = batch_step(
                    network, mean_a2, kappa, device_batch.inputs, device_batch.target_mean,
                    device_batch.target_variance, batch_key,
                )
            print(f"[T6-DBPCN ledger_fix] epoch {epoch}/{epochs} done", flush=True)
        residual_targets = Targets(mean=last_batch.target_mean, variance=last_batch.target_variance, class_indices=None)
        final_estep_residual = float(residual_probe(network, last_batch.inputs, residual_targets, key))
    else:
        batch_step = make_batch_step(bpcn_config, len(train_split.inputs))
        for epoch in range(1, epochs + 1):
            network, _ = mnist_module.train_epoch(network, train_split, settings, batch_step, epoch, training_key)
            print(f"[T6-DBPCN A0] epoch {epoch}/{epochs} done", flush=True)
    wall_clock = time.perf_counter() - start

    val_mu, val_var = _output_moments_for_split(network, val_split, bpcn_config, jax.random.PRNGKey(seed + 1))
    test_mu, test_var = _output_moments_for_split(network, test_split, bpcn_config, jax.random.PRNGKey(seed + 2))
    metrics = _grade_moments(val_mu, val_split.class_indices, test_mu, test_var, test_split.class_indices)
    result = {"epochs": epochs, "wall_clock_seconds": wall_clock, "variant": "gaussian_logits",
              "ledger_fix": ledger_fix, "dataset": dataset, "seed": seed, **metrics}
    if final_estep_residual is not None:
        result["final_estep_residual"] = final_estep_residual
    if return_raw_test_moments:
        result["test_mu"] = test_mu
        result["test_var"] = test_var
    return result


def _write_t6_input_npz(path: Path, train_split, val_split, test_split, epochs: int, seed: int = _T6_SEED,
                         downstream_noise_correction: bool = False, native_tuned_noise: bool = False) -> None:
    np.savez(
        path,
        train_inputs=train_split.inputs.astype(np.float32),
        train_labels=train_split.class_indices.astype(np.int64),
        val_inputs=val_split.inputs.astype(np.float32),
        val_labels=val_split.class_indices.astype(np.int64),
        test_inputs=test_split.inputs.astype(np.float32),
        test_labels=test_split.class_indices.astype(np.int64),
        hidden_dims=np.asarray(_T6_HIDDEN_DIMS, np.int64),
        noise_hidden=np.asarray(_T6_NOISE_HIDDEN, np.float64),
        noise_output=np.asarray(_T6_NOISE_OUTPUT, np.float64),
        batch_size=np.asarray(_T6_BATCH_SIZE, np.int64),
        epochs=np.asarray(epochs, np.int64),
        seed=np.asarray(seed, np.int64),
        downstream_noise_correction=np.asarray(int(downstream_noise_correction), np.int64),
        native_tuned_noise=np.asarray(int(native_tuned_noise), np.int64),
    )


def _run_t6_entry_script(input_path: Path, output_path: Path, timeout: float = 21600.0) -> None:
    if not ELBO_PCN_MNIST_ENTRY.exists():
        raise FileNotFoundError(f"ELBO-PCN MNIST entry script not found at {ELBO_PCN_MNIST_ENTRY}")
    result = subprocess.run(
        [str(ELBO_PCN_PYTHON), str(ELBO_PCN_MNIST_ENTRY), str(input_path), str(output_path)],
        cwd=str(ELBO_PCN_ROOT), capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ELBO-PCN T6 entry script failed (exit {result.returncode}):\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
    print(result.stdout, flush=True)


def train_t6_elbo(epochs: int, seed: int = _T6_SEED, scratch_dir: Path = SCRATCH_DIR,
                   downstream_noise_correction: bool = False, native_tuned_noise: bool = False,
                   dataset: str = "mnist") -> Mapping[str, Any]:
    if native_tuned_noise and downstream_noise_correction:
        raise ValueError("native_tuned_noise and downstream_noise_correction are mutually exclusive")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    load = load_t6_mnist_data if dataset == "mnist" else load_t6_fashion_mnist_data
    train_split, val_split, test_split = load(seed)
    if native_tuned_noise:
        suffix = f"{dataset}_native_tuned_noise_seed{seed}"
    else:
        suffix = f"{dataset}_{'corrected' if downstream_noise_correction else 'uncorrected'}_seed{seed}"
    input_path = scratch_dir / f"t6_{suffix}_in.npz"
    output_path = scratch_dir / f"t6_{suffix}_out.npz"
    _write_t6_input_npz(input_path, train_split, val_split, test_split, epochs, seed, downstream_noise_correction,
                         native_tuned_noise)
    _run_t6_entry_script(input_path, output_path)
    with np.load(output_path) as out:
        result = dict(out)
    metrics = _grade_moments(result["val_mu"], val_split.class_indices, result["test_mu"], result["test_var"],
                              test_split.class_indices)
    output = {
        "epochs": int(result["epochs"]), "wall_clock_seconds": float(result["wall_clock_seconds"]),
        "final_rel_grad": float(result.get("final_rel_grad", float("nan"))), "variant": "gaussian_logits",
        "downstream_noise_correction": downstream_noise_correction, "native_tuned_noise": native_tuned_noise,
        "dataset": dataset, "seed": seed,
        **metrics,
    }
    if native_tuned_noise:
        output["eb_wall_clock_seconds"] = float(result.get("eb_wall_clock_seconds", float("nan")))
        output["eb_hidden_sigma2"] = result["eb_hidden_sigma2"].tolist() if "eb_hidden_sigma2" in result else None
        output["eb_output_sigma2"] = float(result["eb_output_sigma2"]) if "eb_output_sigma2" in result else None
        output["eb_rounds"] = int(result["eb_rounds"]) if "eb_rounds" in result else None
        output["eb_converged"] = bool(result["eb_converged"]) if "eb_converged" in result else None
    return output


def grade_t6_stage8_reference() -> Mapping[str, Any]:
    from bpcn import load_checkpoint

    if not _T6_STAGE8_BASELINE_CHECKPOINT.exists():
        raise FileNotFoundError(f"Stage 8 baseline checkpoint not found at {_T6_STAGE8_BASELINE_CHECKPOINT}")
    checkpoint = load_checkpoint(_T6_STAGE8_BASELINE_CHECKPOINT)
    _, val_split, test_split = load_t6_mnist_data(_T6_SEED)
    val_mu, val_var = _output_moments_for_split(checkpoint.network, val_split, checkpoint.config,
                                                  jax.random.PRNGKey(_T6_SEED + 1))
    test_mu, test_var = _output_moments_for_split(checkpoint.network, test_split, checkpoint.config,
                                                    jax.random.PRNGKey(_T6_SEED + 2))
    metrics = _grade_moments(val_mu, val_split.class_indices, test_mu, test_var, test_split.class_indices)
    epochs = checkpoint.metadata.get("training", {}).get("epochs")
    return {"epochs": epochs, "variant": "categorical_mean (DBPCN native head, not likelihood-matched; "
                                          "val split was part of this checkpoint's own training)", **metrics}


ELBO_PC_NATIVE_MNIST_REFERENCE = {
    "source": "ELBO-PCN/docs/cp4_findings.md + runs/cp4_summary.md (elbo_pc row, hidden_noise_scale=0.01, "
              "CP3e-selected, 55k/5k split, architecture not matched to Stage 8's 3x512)",
    "variant": "ELBO-PC native noise, not matched",
    "accuracy": 0.9650, "accuracy_3seed_mean": 0.9688, "accuracy_3seed_std": 0.0035,
    "cat_nll": 0.1403, "ece": 0.0270, "brier": 0.0598,
    "params": 538647, "epochs": 10,
}


def run_t6(epochs: int, seed: int = _T6_SEED, dataset: str = "mnist", include_a0: bool = True) -> Mapping[str, Any]:
    
    rows: dict[str, Any] = {}
    if include_a0:
        print(f"=== T6 {dataset}: DBPCN A0 (baseline), epochs={epochs} ===", flush=True)
        rows["dbpcn_a0"] = train_t6_dbpcn(epochs, seed=seed, ledger_fix=False, dataset=dataset)
        print(f"[T6-DBPCN-A0] {rows['dbpcn_a0']}", flush=True)

    print(f"=== T6 {dataset}: DBPCN fixed (soft penalty + ledger), epochs={epochs} ===", flush=True)
    rows["dbpcn_fixed"] = train_t6_dbpcn(epochs, seed=seed, ledger_fix=True, dataset=dataset)
    print(f"[T6-DBPCN-fixed] {rows['dbpcn_fixed']}", flush=True)

    print(f"=== T6 {dataset}: ELBO-PC uncorrected, epochs={epochs} ===", flush=True)
    rows["elbo_uncorrected"] = train_t6_elbo(epochs, seed=seed, downstream_noise_correction=False, dataset=dataset)
    print(f"[T6-ELBO-uncorrected] {rows['elbo_uncorrected']}", flush=True)

    print(f"=== T6 {dataset}: ELBO-PC corrected, epochs={epochs} ===", flush=True)
    rows["elbo_corrected"] = train_t6_elbo(epochs, seed=seed, downstream_noise_correction=True, dataset=dataset)
    print(f"[T6-ELBO-corrected] {rows['elbo_corrected']}", flush=True)

    if dataset == "mnist":
        print("=== T6 MNIST: Stage-8 CATEGORICAL_MEAN reference row ===", flush=True)
        rows["dbpcn_categorical_mean_reference"] = grade_t6_stage8_reference()
        print(f"[T6-reference] {rows['dbpcn_categorical_mean_reference']}", flush=True)
        rows["elbo_pc_native_reference"] = ELBO_PC_NATIVE_MNIST_REFERENCE

    return {"epochs_requested": epochs, "dataset": dataset, **rows}


def run_t6_multiseed_matched(epochs: int = 10, seeds: tuple[int, ...] = (1, 2),
                              datasets: tuple[str, ...] = ("mnist", "fashion_mnist")) -> Mapping[str, Any]:
    
    rows: dict[str, Any] = {}
    for dataset in datasets:
        for seed in seeds:
            key = f"{dataset}_seed{seed}"
            print(f"=== T6-multiseed {key}: DBPCN fixed, epochs={epochs} ===", flush=True)
            dbpcn_result = train_t6_dbpcn(epochs, seed=seed, ledger_fix=True, dataset=dataset)
            print(f"[T6-multiseed-DBPCN-fixed {key}] {dbpcn_result}", flush=True)

            print(f"=== T6-multiseed {key}: ELBO-PC uncorrected (matched noise), epochs={epochs} ===", flush=True)
            elbo_result = train_t6_elbo(epochs, seed=seed, downstream_noise_correction=False, dataset=dataset)
            print(f"[T6-multiseed-ELBO-uncorrected {key}] {elbo_result}", flush=True)

            rows[key] = {"dbpcn_fixed": dbpcn_result, "elbo_uncorrected": elbo_result}
    return rows


def run_t6_native_tuned_noise(epochs: int = 10, seed: int = _T6_SEED,
                               datasets: tuple[str, ...] = ("mnist", "fashion_mnist")) -> Mapping[str, Any]:
   
    rows: dict[str, Any] = {}
    for dataset in datasets:
        print(f"=== T6-native-tuned-noise {dataset}: ELBO-PC, epochs={epochs} ===", flush=True)
        result = train_t6_elbo(epochs, seed=seed, native_tuned_noise=True, dataset=dataset)
        print(f"[T6-native-tuned-noise {dataset}] {result}", flush=True)
        rows[dataset] = result
    return rows


def _run_grade_predictive_entry_script(input_path: Path, output_path: Path, timeout: float = 300.0) -> None:
    if not ELBO_PCN_GRADE_PREDICTIVE_ENTRY.exists():
        raise FileNotFoundError(f"ELBO-PCN grading entry script not found at {ELBO_PCN_GRADE_PREDICTIVE_ENTRY}")
    result = subprocess.run(
        [str(ELBO_PCN_PYTHON), str(ELBO_PCN_GRADE_PREDICTIVE_ENTRY), str(input_path), str(output_path)],
        cwd=str(ELBO_PCN_ROOT), capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ELBO-PCN grading entry script failed (exit {result.returncode}):\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
    print(result.stdout, flush=True)


def grade_with_elbo_pc_predictive(mu: np.ndarray, var: np.ndarray, labels: np.ndarray, tag: str,
                                   scratch_dir: Path = SCRATCH_DIR) -> Mapping[str, Any]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    input_path = scratch_dir / f"grade_predictive_{tag}_in.npz"
    output_path = scratch_dir / f"grade_predictive_{tag}_out.npz"
    np.savez(input_path, mu=np.asarray(mu, np.float64), var=np.asarray(var, np.float64),
             labels=np.asarray(labels, np.int64))
    _run_grade_predictive_entry_script(input_path, output_path)
    with np.load(output_path) as out:
        return {k: float(out[k]) for k in out.files}


def run_t6_dbpcn_cp4_home_setup(epochs: int = 10, seeds: tuple[int, ...] = (0, 1, 2)) -> Mapping[str, Any]:
    data = load_t6_mnist_data_cp4_split()
    rows: dict[str, Any] = {}
    for seed in seeds:
        print(f"=== T6-cp4-home-setup mnist seed={seed}: DBPCN fixed (256-256), epochs={epochs} ===", flush=True)
        train_result = train_t6_dbpcn(epochs, seed=seed, ledger_fix=True, dataset="mnist",
                                       hidden_dims=_T6_CP4_HIDDEN_DIMS, data_override=data,
                                       return_raw_test_moments=True)
        test_mu, test_var = train_result.pop("test_mu"), train_result.pop("test_var")
        print(f"[T6-cp4-home-setup seed={seed}] {train_result}", flush=True)
        _, _, test_split = data
        elbo_metrics = grade_with_elbo_pc_predictive(test_mu, test_var, test_split.class_indices,
                                                       tag=f"cp4_home_mnist_seed{seed}")
        print(f"[T6-cp4-home-setup seed={seed}] elbo_pc_predictive_metrics={elbo_metrics}", flush=True)
        rows[f"seed{seed}"] = {"dbpcn_fixed_own_metrics": train_result, "elbo_pc_predictive_metrics": elbo_metrics}
    return rows


def smoke_test() -> Mapping[str, Any]:
    protocol = lg._Protocol()
    spec = amb._SPEC
    data = lg._make_dataset(spec, protocol)
    outcome = train_and_grade(spec, protocol, data, seed=0)
    cell = outcome.cell
    print(f"status={cell.status} epochs={cell.epochs} wall_clock={outcome.wall_clock_seconds:.2f}s")
    if cell.metrics is not None:
        print(f"relative_mean_error={cell.metrics.relative_mean_error:.6g}")
        print(f"relative_variance_error={cell.metrics.relative_variance_error:.6g}")
        print(f"weight_variance_ratio={cell.metrics.weight_variance_ratio:.6g}")
        print(f"coverage_95={cell.metrics.coverage_95:.6g}")
        print(f"dbpcn_predictive_nll={cell.metrics.dbpcn_predictive_nll:.6g} "
              f"exact_predictive_nll={cell.metrics.exact_predictive_nll:.6g}")
    print(f"mean_v_z={outcome.mean_v_z} mean_v_p={outcome.mean_v_p}")
    return {"cell": cell, "outcome": outcome}


if __name__ == "__main__":
    smoke_test()
