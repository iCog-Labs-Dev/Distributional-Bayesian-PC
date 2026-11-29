from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

import experiments.diagnostic_estep_soft_penalty as dsp
import experiments.diagnostic_estep_variance_ablation as dva
import experiments.diagnostic_n_scaling as ns
import experiments.diagnostic_soft_penalty_generalization as dsg
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments._artifacts import atomic_write_json

_LOG = logging.getLogger(__name__)
_SCHEMA_VERSION = 1

_BETA = 2.0
_SPEC = dtl._SPEC  # B_hidden__independent__b0p01__yv_matched, same reference cell as n_scaling
_OMEGA_VALUES = (0.0, 0.1, 0.3, 1.0)
_NOISE_VARIANTS = ("residual", "residual_plus_latent")

OUTPUT_PATH = Path("runs/diagnostics/evidence_accumulation/results.json")


def _evidence_config(base_config: lg.BPCNConfig, omega: float, variant: str) -> lg.BPCNConfig:
    update = replace(
        base_config.update,
        hidden_evidence_weight=omega,
        hidden_evidence_noise_variant=variant,
    )
    return replace(base_config, update=update)


def _run_reference_point(omega: float, variant: str) -> Mapping[str, Any]:
    protocol = dtl._PROTOCOL
    base_config = lg._build_bpcn_config(_SPEC, protocol)
    config = _evidence_config(base_config, omega, variant)
    target_variance = lg._resolve_target_variance(_SPEC, protocol)

    (train_inputs, train_hidden, train_targets, test_inputs, test_hidden, test_targets, true_weight) = (
        dtl._make_dataset_with_latent(_SPEC, protocol)
    )
    synthetic_data = lg._SyntheticData(
        train_inputs=train_inputs, train_targets=train_targets,
        test_inputs=test_inputs, test_targets=test_targets, true_weight=true_weight,
    )
    noise_covariance_xy = lg._noise_covariance(_SPEC, true_weight, protocol)
    exact_xy = lg._exact_posterior(train_inputs, train_targets, noise_covariance_xy, protocol.prior_std)

    e_step_fn = dsp.make_soft_penalty_estep(_BETA)
    network, status, epochs, history_tail, batches = dva._train_with_custom_estep(
        e_step_fn, config, _SPEC, synthetic_data, target_variance, protocol
    )
    metrics = lg._cell_metrics(network, _SPEC, exact_xy, synthetic_data, protocol) if status != "NON_FINITE" else None

    return {
        "omega": omega,
        "noise_variant": variant,
        "status": status,
        "epochs": epochs,
        "weight_variance_ratio": metrics.weight_variance_ratio if metrics else None,
        "relative_mean_error": metrics.relative_mean_error if metrics else None,
        "relative_variance_error": metrics.relative_variance_error if metrics else None,
        "coverage_95": metrics.coverage_95 if metrics else None,
    }


def _run_part_a() -> tuple[list[Mapping[str, Any]], tuple[float, str]]:
    rows = []
    for variant in _NOISE_VARIANTS:
        for omega in _OMEGA_VALUES:
            row = _run_reference_point(omega, variant)
            rows.append(row)
            _LOG.info(
                "E2a omega=%.2g variant=%-20s status=%-13s ratio=%s mean_err=%s var_err=%s coverage=%s",
                omega, variant, row["status"],
                _fmt(row["weight_variance_ratio"]), _fmt(row["relative_mean_error"]),
                _fmt(row["relative_variance_error"]), _fmt(row["coverage_95"]),
            )

    candidates = [
        r for r in rows
        if r["omega"] > 0.0 and r["status"] != "NON_FINITE" and r["relative_variance_error"] is not None
    ]
    if not candidates:
        best = (0.0, "residual")
        _LOG.warning("E2a: no finite omega>0 candidate found; falling back to omega=0 (no-op)")
    else:
        best_row = min(
            candidates,
            key=lambda r: (abs(r["relative_variance_error"]), _NOISE_VARIANTS.index(r["noise_variant"])),
        )
        best = (best_row["omega"], best_row["noise_variant"])
    _LOG.info("E2a best setting (min |relative_variance_error| among omega>0): omega=%.2g variant=%s", *best)
    return rows, best


def _run_part_b(omega: float, variant: str) -> Mapping[str, Any]:
    protocol = dtl._PROTOCOL
    specs = dsg._stage_b_specs(protocol)
    e_step_fn = dsp.make_soft_penalty_estep(_BETA)
    cells_by_id: dict[str, lg.CellResult] = {}
    per_cell = []

    for spec in specs:
        base_config = lg._build_bpcn_config(spec, protocol)
        config = _evidence_config(base_config, omega, variant)
        target_variance = lg._resolve_target_variance(spec, protocol)
        (train_inputs, train_hidden, train_targets, test_inputs, test_hidden, test_targets, true_weight) = (
            dtl._make_dataset_with_latent(spec, protocol)
        )
        synthetic_data = lg._SyntheticData(
            train_inputs=train_inputs, train_targets=train_targets,
            test_inputs=test_inputs, test_targets=test_targets, true_weight=true_weight,
        )
        noise_covariance_xy = lg._noise_covariance(spec, true_weight, protocol)
        exact_xy = lg._exact_posterior(train_inputs, train_targets, noise_covariance_xy, protocol.prior_std)

        network, status, epochs, history_tail, _batches = dva._train_with_custom_estep(
            e_step_fn, config, spec, synthetic_data, target_variance, protocol
        )
        cell_result = dsg._build_cell_result(
            spec, status, epochs, history_tail, network, exact_xy, synthetic_data, protocol, target_variance
        )
        cells_by_id[spec.cell_id] = cell_result
        per_cell.append({
            "cell_id": spec.cell_id,
            "status": status,
            "epochs": epochs,
            "relative_mean_error": cell_result.metrics.relative_mean_error if cell_result.metrics else None,
            "relative_variance_error": cell_result.metrics.relative_variance_error if cell_result.metrics else None,
            "coverage_95": cell_result.metrics.coverage_95 if cell_result.metrics else None,
        })
        _LOG.info(
            "E2b %-45s status=%-13s mean_err=%s var_err=%s",
            spec.cell_id, status,
            _fmt(per_cell[-1]["relative_mean_error"]), _fmt(per_cell[-1]["relative_variance_error"]),
        )

    gates = lg._evaluate_gates(cells_by_id, protocol)
    classification = lg._classify(gates, cells_by_id, protocol)
    _LOG.info("E2b classification: %s -- %s", classification["status"], classification["summary"])
    return {"omega": omega, "noise_variant": variant, "per_cell": per_cell,
            "gates": gates["B_hidden"], "classification": classification}


def _run_part_c(omega: float, variant: str) -> Mapping[str, Any]:
    results = []
    for n in ns._N_VALUES:
        for seed_offset in ns._SEED_TRIALS:
            protocol = ns._protocol_for_n(n, seed_offset)
            base_config = lg._build_bpcn_config(ns._SPEC, protocol)
            config = _evidence_config(base_config, omega, variant)
            target_variance = lg._resolve_target_variance(ns._SPEC, protocol)
            (train_inputs, train_hidden, train_targets, test_inputs, test_hidden, test_targets, true_weight) = (
                dtl._make_dataset_with_latent(ns._SPEC, protocol)
            )
            synthetic_data = lg._SyntheticData(
                train_inputs=train_inputs, train_targets=train_targets,
                test_inputs=test_inputs, test_targets=test_targets, true_weight=true_weight,
            )
            noise_covariance_xy = lg._noise_covariance(ns._SPEC, true_weight, protocol)
            exact_xy = lg._exact_posterior(train_inputs, train_targets, noise_covariance_xy, protocol.prior_std)
            prior_scale = 1.0 / n  # tracking mode

            network, status, epochs, total_updates, batches, e_step_fn = ns._train(
                config, protocol, synthetic_data, target_variance, prior_scale
            )
            measured = ns._measure(network, config, protocol, batches, e_step_fn, exact_xy, synthetic_data, prior_scale)
            point = {"n": n, "seed_offset": seed_offset, "status": status, "epochs": epochs, **measured}
            results.append(point)
            _LOG.info(
                "E2c N=%4d seed=%d status=%-13s weight_var=%.5g ratio=%.4g mean_err=%.4f var_err=%.4g coverage=%s",
                n, seed_offset, status, point["weight_variance"], point["weight_variance_ratio"],
                point["relative_mean_error"], point["relative_variance_error"], _fmt(point["coverage_95"]),
            )

    finite = [p for p in results if p["status"] != "NON_FINITE"]
    log_n = np.log(np.asarray([p["n"] for p in finite], dtype=np.float64))
    log_var = np.log(np.asarray([p["weight_variance"] for p in finite], dtype=np.float64))
    fit = stats.linregress(log_n, log_var)
    slope, slope_se, r2 = float(fit.slope), float(fit.stderr), float(fit.rvalue ** 2)
    _LOG.info("E2c N-slope: %.4f +- %.4f (R^2=%.3f)", slope, slope_se, r2)

    return {"omega": omega, "noise_variant": variant, "results": results,
            "n_slope": slope, "n_slope_se": slope_se, "n_slope_r2": r2}


def _fmt(value):
    if value is None:
        return "n/a"
    return f"{value:.4g}"


def run() -> Mapping[str, Any]:
    _LOG.info("=== E2a: reference cell omega/variant sweep ===")
    part_a_rows, (best_omega, best_variant) = _run_part_a()

    _LOG.info("=== E2b: 12 Stage-B cells at omega=%.2g variant=%s ===", best_omega, best_variant)
    part_b = _run_part_b(best_omega, best_variant)

    _LOG.info("=== E2c: N sweep at omega=%.2g variant=%s ===", best_omega, best_variant)
    part_c = _run_part_c(best_omega, best_variant)

    n_slope = part_c["n_slope"]
    slope_in_range = -1.15 <= n_slope <= -0.85
    g_cal_mean_still_passing = part_b["gates"].get("G_CAL_MEAN")
    _LOG.info(
        "SUCCESS CRITERIA: N-slope=%.4f in[-1.15,-0.85]=%s | G_CAL_MEAN=%s",
        n_slope, slope_in_range, g_cal_mean_still_passing,
    )

    return {
        "schema_version": _SCHEMA_VERSION,
        "experiment": "diagnostic_evidence_accumulation",
        "beta": _BETA,
        "best_setting_selection_rule": (
            "among omega>0 rows in part a, min |relative_variance_error|, "
            "tie-broken residual before residual_plus_latent"
        ),
        "best_omega": best_omega,
        "best_noise_variant": best_variant,
        "part_a_reference_cell_sweep": part_a_rows,
        "part_b_twelve_cell_grid": part_b,
        "part_c_n_sweep": part_c,
        "success_criteria": {
            "n_slope_in_range": slope_in_range,
            "g_cal_mean_still_passing": g_cal_mean_still_passing,
        },
    }


def save_result(result: Mapping[str, Any], path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
