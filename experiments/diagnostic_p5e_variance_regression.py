
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import nnls
from scipy.stats import linregress

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments.diagnostic_p3_precision_ledger import _train_ledger
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
_N_VALUES = (124, 252, 500, 1000, 2000, 4000)
_SEEDS = (0, 1, 2)
_RESIDUAL_FLOOR = 1e-4
OUTPUT_PATH = Path("runs/diagnostics/p5e_variance_regression/results.json")


def _train_to_convergence(config, spec, batches, protocol, fixed_residual_variance=None):
    return _train_ledger(
        config, spec, batches, protocol, reset_each_epoch=True, noise_variant="downstream",
        fixed_residual_variance=fixed_residual_variance,
    )


def _pool_inputs_and_mean_error(network, config, protocol, batches):
    """e_bi = m_z,bi - (W_mean @ x_b)_i, pooled over all batches (the full training set)."""
    e_step_fn = make_estep(_BETA, closed_form=True)
    layer = network.layers[0]
    key = jax.random.PRNGKey(protocol.training_seed)
    inputs_all, mean_error_all = [], []
    for batch in batches:
        key, batch_key = jax.random.split(key)
        latents = e_step_fn(network, batch.inputs, batch.targets, config, batch_key)
        m_z = latents.means[0]
        predictive_mean = batch.inputs @ layer.mean.T
        mean_error = m_z - predictive_mean
        inputs_all.append(np.asarray(batch.inputs))
        mean_error_all.append(np.asarray(mean_error))
    return np.concatenate(inputs_all, axis=0), np.concatenate(mean_error_all, axis=0)


def _nnls_regression(network, config, protocol, batches) -> Mapping[str, Any]:
    inputs, mean_error = _pool_inputs_and_mean_error(network, config, protocol, batches)
    x_sq = inputs ** 2  # (N, input_dim)
    e_sq = mean_error ** 2  # (N, output_dim)
    n, input_dim = x_sq.shape
    output_dim = e_sq.shape[1]
    design = np.concatenate([np.ones((n, 1)), x_sq], axis=1)  # (N, 1+input_dim)

    weight_variance = np.asarray(network.layers[0].weight_variance())  # (output_dim, input_dim) = 1/Lambda
    rho = np.zeros(output_dim)
    s = np.zeros((output_dim, input_dim))
    for i in range(output_dim):
        coeffs, _residual_norm = nnls(design, e_sq[:, i])
        rho[i] = coeffs[0]
        s[i, :] = coeffs[1:]
    delta = np.maximum(0.0, s - (1.0 / weight_variance))
    return {
        "rho": rho, "s": s, "delta": delta, "weight_variance": weight_variance,
        "rho_mean": float(rho.mean()), "s_mean": float(s.mean()), "delta_mean": float(delta.mean()),
    }


def run_twelve_cell() -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=4000)
    cells = {}
    per_cell = []
    for case in lg._CASES:
        for output_variance in protocol.output_residual_variances:
            for target_mode in lg._TARGET_VARIANCE_MODES:
                spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                base_config = lg._build_bpcn_config(spec, protocol)
                config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
                data = lg._make_dataset(spec, protocol)
                target_variance = lg._resolve_target_variance(spec, protocol)
                batches = lg._batches(data, target_variance, protocol)
                network, status, epochs = _train_to_convergence(config, spec, batches, protocol)
                regression = _nnls_regression(network, config, protocol, batches) if status != "NON_FINITE" else None
                covariance = lg._noise_covariance(spec, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = None if status == "NON_FINITE" else lg._cell_metrics(network, spec, exact, data, protocol)
                result = lg.CellResult(
                    spec=spec, status=status, converged=status == "COMPLETE", epochs=epochs,
                    final_mean_delta=None, final_log_variance_delta=None,
                    target_variance=target_variance,
                    hidden_residual_variance=lg._hidden_residual_variance(spec.stage, protocol),
                    noise_diagonal_mean=float(np.diag(covariance).mean()),
                    noise_off_diagonal_max=float(np.abs(covariance - np.diag(np.diag(covariance))).max()),
                    metrics=metrics, stationarity=None, history_tail=(),
                )
                cells[spec.cell_id] = result
                per_cell.append({
                    "cell_id": spec.cell_id, "status": status, "epochs": epochs,
                    "relative_mean_error": metrics.relative_mean_error if metrics else None,
                    "relative_variance_error": metrics.relative_variance_error if metrics else None,
                    "coverage_95": metrics.coverage_95 if metrics else None,
                    "weight_variance_ratio": metrics.weight_variance_ratio if metrics else None,
                    "rho_mean": regression["rho_mean"] if regression else None,
                    "delta_mean": regression["delta_mean"] if regression else None,
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d ratio=%s rho=%s delta=%s",
                    spec.cell_id, status, epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                    f"{per_cell[-1]['rho_mean']:.4g}" if per_cell[-1]["rho_mean"] is not None else "n/a",
                    f"{per_cell[-1]['delta_mean']:.4g}" if per_cell[-1]["delta_mean"] is not None else "n/a",
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    _LOG.info("P5e 12-cell classification: %s -- %s", classification["status"], classification["summary"])
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


def run_n_sweep() -> Mapping[str, Any]:
    base = lg._Protocol()
    rows = []
    for n in _N_VALUES:
        for seed in _SEEDS:
            protocol = replace(
                base, training_samples=n, batch_size=n // 4,
                data_seed=base.data_seed + seed,
                network_seed=base.network_seed + seed,
                training_seed=base.training_seed + seed,
            )
            base_config = lg._build_bpcn_config(dtl._SPEC, protocol)
            config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
            target_variance = lg._resolve_target_variance(dtl._SPEC, protocol)
            data = lg._make_dataset(dtl._SPEC, protocol)
            batches = lg._batches(data, target_variance, protocol)
            network, status, epochs = _train_to_convergence(config, dtl._SPEC, batches, protocol)
            row = {"n": n, "seed": seed, "status": status, "epochs": epochs}
            if status != "NON_FINITE":
                covariance = lg._noise_covariance(dtl._SPEC, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = lg._cell_metrics(network, dtl._SPEC, exact, data, protocol)
                weight_variance = float(network.layers[0].weight_variance().mean())
                row.update(weight_variance=weight_variance, weight_variance_ratio=metrics.weight_variance_ratio)
            rows.append(row)
            _LOG.info(
                "N=%-5d seed=%d status=%-13s epochs=%4d ratio=%s",
                n, seed, status, epochs,
                f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a",
            )

    converged = [r for r in rows if r["status"] == "COMPLETE"]
    fit = linregress(np.log([r["n"] for r in converged]), np.log([r["weight_variance"] for r in converged]))
    _LOG.info("P5e N-sweep full-range log-log slope=%.4f (SE=%.4f); target [-1.15,-0.85]", fit.slope, fit.stderr)
    return {"rows": rows, "slope_fit": {"slope": float(fit.slope), "stderr": float(fit.stderr), "r_squared": float(fit.rvalue ** 2)}}


def _run_ambiguous_condition(protocol, seed_offset, ambiguous, hidden_variance, fixed_residual_variance=None):
    base_config = lg._build_bpcn_config(amb._SPEC, protocol)
    config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    batches = lg._batches(data, target_variance, protocol)
    network, status, epochs = _train_to_convergence(config, amb._SPEC, batches, protocol, fixed_residual_variance)
    row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
    regression = None
    if status != "NON_FINITE":
        row.update(amb._measure(network, config, protocol, batches))
        row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
        regression = _nnls_regression(network, config, protocol, batches)
        row["rho_mean"] = regression["rho_mean"]
        row["s_mean"] = regression["s_mean"]
        row["delta_mean"] = regression["delta_mean"]
    return row, network, config, batches, regression


def run_ambiguous_benchmark(calibration_candidates=(0.01, 1.0, 3.0, 6.0, 9.0, 12.0, 16.0)) -> Mapping[str, Any]:
    protocol = lg._Protocol()
    ambiguous_row, *_ = _run_ambiguous_condition(protocol, 0, True, 0.01)
    target_e2 = ambiguous_row.get("e_mean_sq")
    _LOG.info("P5e ambiguous e_mean_sq (seed 0, target) = %s", target_e2)

    attempts = []
    for candidate in calibration_candidates:
        row, *_ = _run_ambiguous_condition(protocol, 0, False, candidate)
        attempts.append({"hidden_variance": candidate, **row})
        _LOG.info("  calib hv=%.4g -> status=%s e2=%s", candidate, row["status"],
                   f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a")
    valid = [a for a in attempts if a.get("status") == "COMPLETE" and "e_mean_sq" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq"] - target_e2)) if valid else None
    matched_variance = best["hidden_variance"] if best else 0.01
    achieved_ratio = (best["e_mean_sq"] / target_e2) if best else None
    within_tolerance = abs(achieved_ratio - 1.0) <= 0.10 if achieved_ratio else False
    _LOG.info("P5e chosen hidden_variance=%.4g e2_ratio_to_target=%s within_10pct=%s",
               matched_variance, f"{achieved_ratio:.4f}" if achieved_ratio else "n/a", within_tolerance)

    trials = []
    for seed in _SEEDS:
        trial = {"seed": seed, "conditions": {}}
        for name, ambiguous_flag, hidden_variance in (
            ("clean", False, 0.01),
            ("noise_matched_clean", False, matched_variance),
            ("ambiguous", True, 0.01),
        ):
            row, network, config, batches, regression = _run_ambiguous_condition(protocol, seed, ambiguous_flag, hidden_variance)
            trial["conditions"][name] = row
            _LOG.info(
                "seed=%d %-20s status=%-13s weight_var=%s rho=%s delta=%s",
                seed, name, row["status"],
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('rho_mean'):.5g}" if "rho_mean" in row else "n/a",
                f"{row.get('delta_mean'):.5g}" if "delta_mean" in row else "n/a",
            )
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
    _LOG.info(
        "P5e ambiguous benchmark HEADLINE: mean ratio(amb/nmc)=%s amb_sigma2/mean(W_true^2)=%s",
        f"{np.mean(ratios):.4f}" if ratios else "n/a",
        f"{np.mean(sigma2_over_true):.4f}" if sigma2_over_true else "n/a",
    )
    return {
        "calibration_target_e2": target_e2,
        "calibration_attempts": attempts,
        "chosen_hidden_variance": matched_variance,
        "achieved_e2_ratio_to_target": achieved_ratio,
        "within_10pct_tolerance": within_tolerance,
        "trials": trials,
        "summary": {
            "mean_ambiguous_over_noise_matched_ratio": float(np.mean(ratios)) if ratios else None,
            "mean_ambiguous_sigma2_over_mean_true_w2": float(np.mean(sigma2_over_true)) if sigma2_over_true else None,
        },
    }


def run_refinement_check() -> Mapping[str, Any]:
    """Step 3: one outer refinement on the reference cell and ambiguous seed 0 --
    hold residual_variance = rho from round 1 fixed, retrain, recompute the
    regression, report how much rho/s/delta move."""
    protocol = lg._Protocol()
    results = {}
    for label, ambiguous_flag, hidden_variance in (("reference_clean", False, 0.01), ("ambiguous", True, 0.01)):
        row1, network1, config1, batches1, regression1 = _run_ambiguous_condition(protocol, 0, ambiguous_flag, hidden_variance)
        fixed_residual = np.maximum(_RESIDUAL_FLOOR, regression1["rho"])
        row2, network2, config2, batches2, regression2 = _run_ambiguous_condition(
            protocol, 0, ambiguous_flag, hidden_variance, fixed_residual_variance=fixed_residual,
        )
        if regression2 is None:
            # Fixing residual_variance to round 1's (shrinkage-contaminated, far
            # too small) rho estimate destabilizes training outright -- report
            # this plainly rather than crash or paper over it.
            results[label] = {
                "round1": {"rho_mean": regression1["rho_mean"], "s_mean": regression1["s_mean"], "delta_mean": regression1["delta_mean"], "status": row1["status"]},
                "round2": {"status": row2["status"]},
                "note": "round 2 went NON_FINITE with residual_variance fixed to round 1's rho -- "
                        "that estimate is too small (shrinkage-contaminated) to use as a real noise floor.",
            }
            _LOG.info("%s: round1 rho=%.5g delta=%.5g | round2 status=%s (regression not computed)",
                      label, regression1["rho_mean"], regression1["delta_mean"], row2["status"])
            continue
        rho_change = float(np.abs(regression2["rho"] - regression1["rho"]).max() / (np.abs(regression1["rho"]).max() + 1e-12))
        s_change = float(np.abs(regression2["s"] - regression1["s"]).max() / (np.abs(regression1["s"]).max() + 1e-12))
        delta_change = float(np.abs(regression2["delta_mean"] - regression1["delta_mean"]) / (abs(regression1["delta_mean"]) + 1e-12))
        results[label] = {
            "round1": {"rho_mean": regression1["rho_mean"], "s_mean": regression1["s_mean"], "delta_mean": regression1["delta_mean"], "status": row1["status"]},
            "round2": {"rho_mean": regression2["rho_mean"], "s_mean": regression2["s_mean"], "delta_mean": regression2["delta_mean"], "status": row2["status"]},
            "max_relative_rho_change": rho_change, "max_relative_s_change": s_change, "relative_delta_mean_change": delta_change,
            "changed_by_more_than_5pct": max(rho_change, s_change, delta_change) > 0.05,
        }
        _LOG.info(
            "%s: round1 rho=%.5g delta=%.5g | round2 rho=%.5g delta=%.5g | max rel change=%.4f (>5%%: %s)",
            label, regression1["rho_mean"], regression1["delta_mean"], regression2["rho_mean"], regression2["delta_mean"],
            max(rho_change, s_change, delta_change), results[label]["changed_by_more_than_5pct"],
        )
    return results


def run() -> Mapping[str, Any]:
    _LOG.info("=== P5e: 12-cell grid (P4b ledger, static regression) ===")
    twelve_cell = run_twelve_cell()
    _LOG.info("=== P5e: N sweep ===")
    n_sweep = run_n_sweep()
    _LOG.info("=== P5e: ambiguous benchmark ===")
    ambiguous_benchmark = run_ambiguous_benchmark()
    _LOG.info("=== P5e: outer refinement check ===")
    refinement = run_refinement_check()
    return {"twelve_cell": twelve_cell, "n_sweep": n_sweep, "ambiguous_benchmark": ambiguous_benchmark, "refinement": refinement}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
