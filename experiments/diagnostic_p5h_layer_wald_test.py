
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.stats import chi2

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.linear_gaussian as lg
from experiments.diagnostic_p3_precision_ledger import _train_ledger
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_MEAN_LR = 0.01
_SEEDS = (0, 1, 2)
_ALPHA = 0.01
OUTPUT_PATH = Path("runs/diagnostics/p5h_layer_wald_test/results.json")


def _train_to_convergence(config, spec, batches, protocol):
    return _train_ledger(config, spec, batches, protocol, reset_each_epoch=True, noise_variant="downstream")


def _ols_hc3_full_cov(design: np.ndarray, target: np.ndarray):
    xtx = design.T @ design
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ design.T @ target
    residual = target - design @ beta
    leverage = np.einsum("ni,ij,nj->n", design, xtx_inv, design)
    leverage = np.clip(leverage, 0.0, 1.0 - 1e-8)
    weight = (residual ** 2) / ((1.0 - leverage) ** 2)
    meat = (design * weight[:, None]).T @ design
    cov = xtx_inv @ meat @ xtx_inv
    return beta, cov


def _raw_residual_regression_full_cov(network, batches) -> Mapping[str, Any]:
    layer = network.layers[0]
    inputs_all, residual_all = [], []
    for batch in batches:
        predictive_mean = batch.inputs @ layer.mean.T
        residual = batch.targets.mean - predictive_mean
        inputs_all.append(np.asarray(batch.inputs))
        residual_all.append(np.asarray(residual))
    inputs = np.concatenate(inputs_all, axis=0)
    residual = np.concatenate(residual_all, axis=0)
    x_sq = inputs ** 2
    r_sq = residual ** 2
    n, input_dim = x_sq.shape
    output_dim = r_sq.shape[1]
    design = np.concatenate([np.ones((n, 1)), x_sq], axis=1)

    weight_variance = np.asarray(layer.weight_variance())
    output_residual_variance = np.asarray(network.layers[-1].residual_variance)
    c = np.zeros(output_dim)
    s = np.zeros((output_dim, input_dim))
    slope_cov = np.zeros((output_dim, input_dim, input_dim))
    for i in range(output_dim):
        beta, cov = _ols_hc3_full_cov(design, r_sq[:, i])
        c[i] = beta[0]
        s[i, :] = beta[1:]
        slope_cov[i] = cov[1:, 1:]
    rho = np.maximum(1e-4, c - output_residual_variance)

    wald = 0.0
    for i in range(output_dim):
        wald += float(s[i] @ np.linalg.pinv(slope_cov[i]) @ s[i])
    df = output_dim * input_dim
    p_value = float(chi2.sf(wald, df))
    detected = p_value < _ALPHA

    delta = np.maximum(0.0, s - weight_variance) if detected else np.zeros_like(s)
    total_sigma2 = weight_variance + delta
    return {
        "s": s, "rho": rho, "weight_variance": weight_variance, "delta": delta, "total_sigma2": total_sigma2,
        "wald": wald, "df": df, "p_value": p_value, "detected": detected,
        "s_mean": float(s.mean()), "rho_mean": float(rho.mean()),
        "delta_mean": float(delta.mean()), "total_sigma2_mean": float(total_sigma2.mean()),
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
                regression = _raw_residual_regression_full_cov(network, batches) if status != "NON_FINITE" else None
                covariance = lg._noise_covariance(spec, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = None
                if regression is not None:
                    total_layer = network.layers[0]._replace(log_variance=np.log(regression["total_sigma2"]).astype(np.float32))
                    total_network = network._replace(layers=(total_layer,) + network.layers[1:])
                    metrics = lg._cell_metrics(total_network, spec, exact, data, protocol)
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
                    "weight_variance_ratio": metrics.weight_variance_ratio if metrics else None,
                    "wald": regression["wald"] if regression else None,
                    "p_value": regression["p_value"] if regression else None,
                    "detected": regression["detected"] if regression else None,
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d ratio=%s wald=%s p=%s detected=%s",
                    spec.cell_id, status, epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                    f"{per_cell[-1]['wald']:.2f}" if per_cell[-1]["wald"] is not None else "n/a",
                    f"{per_cell[-1]['p_value']:.4g}" if per_cell[-1]["p_value"] is not None else "n/a",
                    per_cell[-1]["detected"],
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    _LOG.info("P5h 12-cell classification: %s -- %s", classification["status"], classification["summary"])
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


def _run_ambiguous_condition(protocol, seed_offset, ambiguous, hidden_variance):
    base_config = lg._build_bpcn_config(amb._SPEC, protocol)
    config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    batches = lg._batches(data, target_variance, protocol)
    network, status, epochs = _train_to_convergence(config, amb._SPEC, batches, protocol)
    row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
    regression = None
    if status != "NON_FINITE":
        row.update(amb._measure(network, config, protocol, batches))
        row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
        regression = _raw_residual_regression_full_cov(network, batches)
        row["wald"] = regression["wald"]
        row["p_value"] = regression["p_value"]
        row["detected"] = regression["detected"]
        row["s_mean"] = regression["s_mean"]
        row["rho_mean"] = regression["rho_mean"]
        row["delta_mean"] = regression["delta_mean"]
        row["total_sigma2_mean"] = regression["total_sigma2_mean"]
        if ambiguous:
            # per-weight noise: s_ij - W_true,ij^2
            per_weight_error = regression["s"] - data.true_weight ** 2
            row["per_weight_error_mean"] = float(per_weight_error.mean())
            row["per_weight_error_sd"] = float(per_weight_error.std())
    return row, network, config, batches, regression


def run_ambiguous_benchmark(calibration_candidates=(0.01, 1.0, 3.0, 6.0, 9.0, 12.0, 16.0)) -> Mapping[str, Any]:
    protocol = lg._Protocol()
    ambiguous_row, *_ = _run_ambiguous_condition(protocol, 0, True, 0.01)
    target_e2 = ambiguous_row.get("e_mean_sq")
    _LOG.info("P5h ambiguous e_mean_sq (seed 0, target) = %s", target_e2)

    attempts = []
    for candidate in calibration_candidates:
        row, *_ = _run_ambiguous_condition(protocol, 0, False, candidate)
        attempts.append({"hidden_variance": candidate, **row})
    valid = [a for a in attempts if a.get("status") == "COMPLETE" and "e_mean_sq" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq"] - target_e2)) if valid else None
    matched_variance = best["hidden_variance"] if best else 0.01
    achieved_ratio = (best["e_mean_sq"] / target_e2) if best else None
    within_tolerance = abs(achieved_ratio - 1.0) <= 0.10 if achieved_ratio else False
    _LOG.info("P5h chosen hidden_variance=%.4g e2_ratio_to_target=%s within_10pct=%s",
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
                "seed=%d %-20s status=%-13s weight_var=%s wald=%s(df=64) p=%s detected=%s total_sigma2=%s",
                seed, name, row["status"],
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('wald'):.2f}" if "wald" in row else "n/a",
                f"{row.get('p_value'):.4g}" if "p_value" in row else "n/a",
                row.get("detected"),
                f"{row.get('total_sigma2_mean'):.5g}" if "total_sigma2_mean" in row else "n/a",
            )
            if "per_weight_error_mean" in row:
                _LOG.info("  per-weight (s_ij - W_true_ij^2): mean=%.5g sd=%.5g", row["per_weight_error_mean"], row["per_weight_error_sd"])
        if all(trial["conditions"][c]["status"] == "COMPLETE" for c in ("ambiguous", "noise_matched_clean")):
            trial["ambiguous_over_noise_matched_ratio"] = (
                trial["conditions"]["ambiguous"]["total_sigma2_mean"] / trial["conditions"]["noise_matched_clean"]["total_sigma2_mean"]
            )
            trial["ambiguous_total_sigma2_over_mean_true_w2"] = (
                trial["conditions"]["ambiguous"]["total_sigma2_mean"] / trial["conditions"]["ambiguous"]["mean_true_weight_sq"]
            )
        trials.append(trial)

    ratios = [t["ambiguous_over_noise_matched_ratio"] for t in trials if "ambiguous_over_noise_matched_ratio" in t]
    sigma2_over_true = [t["ambiguous_total_sigma2_over_mean_true_w2"] for t in trials if "ambiguous_total_sigma2_over_mean_true_w2" in t]
    _LOG.info(
        "P5h HEADLINE: mean ratio(amb/nmc)=%s amb_sigma2/mean(W_true^2)=%s",
        f"{np.mean(ratios):.4f}" if ratios else "n/a",
        f"{np.mean(sigma2_over_true):.4f}" if sigma2_over_true else "n/a",
    )
    return {
        "calibration_target_e2": target_e2, "chosen_hidden_variance": matched_variance,
        "achieved_e2_ratio_to_target": achieved_ratio, "within_10pct_tolerance": within_tolerance,
        "trials": trials,
        "summary": {
            "mean_ambiguous_over_noise_matched_ratio": float(np.mean(ratios)) if ratios else None,
            "mean_ambiguous_total_sigma2_over_mean_true_w2": float(np.mean(sigma2_over_true)) if sigma2_over_true else None,
        },
    }


def run() -> Mapping[str, Any]:
    _LOG.info("=== P5h: 12-cell grid (layer-level Wald test) ===")
    twelve_cell = run_twelve_cell()
    _LOG.info("=== P5h: ambiguous benchmark ===")
    ambiguous_benchmark = run_ambiguous_benchmark()
    return {"twelve_cell": twelve_cell, "ambiguous_benchmark": ambiguous_benchmark}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
