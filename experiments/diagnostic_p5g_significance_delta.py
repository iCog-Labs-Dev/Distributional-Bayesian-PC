
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.stats import linregress

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments.diagnostic_p3_precision_ledger import _train_ledger
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_MEAN_LR = 0.01
_N_VALUES = (124, 252, 500, 1000, 2000, 4000)
_SEEDS = (0, 1, 2)
_Z_VALUES = (2.0, 3.0, 4.0)
OUTPUT_PATH = Path("runs/diagnostics/p5g_significance_delta/results.json")


def _train_to_convergence(config, spec, batches, protocol):
    return _train_ledger(config, spec, batches, protocol, reset_each_epoch=True, noise_variant="downstream")


def _ols_hc3(design: np.ndarray, target: np.ndarray):
    """Unconstrained OLS with HC3 heteroscedasticity-robust standard errors.
    design: (N, p). target: (N,). Returns (beta, se), both shape (p,)."""
    xtx = design.T @ design
    # pinv, not inv: the collinear cells' squared-input columns are (near-)
    # linearly dependent, making X'X singular.
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ design.T @ target
    residual = target - design @ beta
    leverage = np.einsum("ni,ij,nj->n", design, xtx_inv, design)
    leverage = np.clip(leverage, 0.0, 1.0 - 1e-8)
    weight = (residual ** 2) / ((1.0 - leverage) ** 2)
    meat = (design * weight[:, None]).T @ design
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return beta, se


def _raw_residual_ols_regression(network, batches) -> Mapping[str, Any]:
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
    se_c = np.zeros(output_dim)
    s = np.zeros((output_dim, input_dim))
    se_s = np.zeros((output_dim, input_dim))
    for i in range(output_dim):
        beta, se = _ols_hc3(design, r_sq[:, i])
        c[i], se_c[i] = beta[0], se[0]
        s[i, :], se_s[i, :] = beta[1:], se[1:]
    rho = np.maximum(1e-4, c - output_residual_variance)
    return {
        "c": c, "se_c": se_c, "s": s, "se_s": se_s,
        "weight_variance": weight_variance, "rho": rho,
        "s_mean": float(s.mean()), "se_s_mean": float(se_s.mean()), "rho_mean": float(rho.mean()),
    }


def _apply_threshold(regression: Mapping[str, Any], z: float) -> Mapping[str, Any]:
    delta = np.maximum(0.0, regression["s"] - regression["weight_variance"] - z * regression["se_s"])
    total_sigma2 = regression["weight_variance"] + delta
    return {"delta": delta, "delta_mean": float(delta.mean()), "total_sigma2": total_sigma2,
            "total_sigma2_mean": float(total_sigma2.mean())}


def run_twelve_cell() -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=4000)
    per_z_cells = {z: {} for z in _Z_VALUES}
    per_z_per_cell = {z: [] for z in _Z_VALUES}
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
                regression = _raw_residual_ols_regression(network, batches) if status != "NON_FINITE" else None
                covariance = lg._noise_covariance(spec, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)

                for z in _Z_VALUES:
                    thresholded = _apply_threshold(regression, z) if regression else None
                    metrics = None
                    if thresholded is not None:
                        total_layer = network.layers[0]._replace(log_variance=np.log(thresholded["total_sigma2"]).astype(np.float32))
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
                    per_z_cells[z][spec.cell_id] = result
                    per_z_per_cell[z].append({
                        "cell_id": spec.cell_id, "status": status, "epochs": epochs,
                        "weight_variance_ratio": metrics.weight_variance_ratio if metrics else None,
                        "delta_mean": thresholded["delta_mean"] if thresholded else None,
                        "rho_mean": regression["rho_mean"] if regression else None,
                    })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d | " + " | ".join(f"z={z:g} ratio=%s delta=%s" for z in _Z_VALUES),
                    spec.cell_id, status, epochs,
                    *[x for z in _Z_VALUES for x in (
                        f"{per_z_per_cell[z][-1]['weight_variance_ratio']:.3g}" if per_z_per_cell[z][-1]["weight_variance_ratio"] else "n/a",
                        f"{per_z_per_cell[z][-1]['delta_mean']:.4g}" if per_z_per_cell[z][-1]["delta_mean"] is not None else "n/a",
                    )],
                )

    classifications = {}
    for z in _Z_VALUES:
        gates = lg._evaluate_gates(per_z_cells[z], protocol)
        classification = lg._classify(gates, per_z_cells[z], protocol)
        classifications[z] = {"gates": gates["B_hidden"], "classification": classification}
        _LOG.info("P5g 12-cell classification at z=%g: %s -- %s", z, classification["status"], classification["summary"])
    return {"per_z_per_cell": {str(z): v for z, v in per_z_per_cell.items()}, "per_z_classification": {str(z): v for z, v in classifications.items()}}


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
            _LOG.info("N=%-5d seed=%d status=%-13s ratio=%s", n, seed, status,
                      f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a")

    converged = [r for r in rows if r["status"] == "COMPLETE" and r["n"] != 4000]
    fit = linregress(np.log([r["n"] for r in converged]), np.log([r["weight_variance"] for r in converged]))
    _LOG.info("P5g N-sweep slope excl. N=4000 = %.4f (SE=%.4f); target [-1.15,-0.85]", fit.slope, fit.stderr)
    return {"rows": rows, "slope_fit_excl_n4000": {"slope": float(fit.slope), "stderr": float(fit.stderr)}}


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
        regression = _raw_residual_ols_regression(network, batches)
        row["rho_mean"] = regression["rho_mean"]
        row["s_mean"] = regression["s_mean"]
        row["se_s_mean"] = regression["se_s_mean"]
    return row, network, config, batches, regression


def run_ambiguous_benchmark(calibration_candidates=(0.01, 1.0, 3.0, 6.0, 9.0, 12.0, 16.0)) -> Mapping[str, Any]:
    protocol = lg._Protocol()
    ambiguous_row, *_ = _run_ambiguous_condition(protocol, 0, True, 0.01)
    target_e2 = ambiguous_row.get("e_mean_sq")
    _LOG.info("P5g ambiguous e_mean_sq (seed 0, target) = %s", target_e2)

    attempts = []
    for candidate in calibration_candidates:
        row, *_ = _run_ambiguous_condition(protocol, 0, False, candidate)
        attempts.append({"hidden_variance": candidate, **row})
    valid = [a for a in attempts if a.get("status") == "COMPLETE" and "e_mean_sq" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq"] - target_e2)) if valid else None
    matched_variance = best["hidden_variance"] if best else 0.01
    achieved_ratio = (best["e_mean_sq"] / target_e2) if best else None
    within_tolerance = abs(achieved_ratio - 1.0) <= 0.10 if achieved_ratio else False
    _LOG.info("P5g chosen hidden_variance=%.4g e2_ratio_to_target=%s within_10pct=%s",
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
            per_z = {}
            if regression is not None:
                for z in _Z_VALUES:
                    thresholded = _apply_threshold(regression, z)
                    per_z[z] = {"delta_mean": thresholded["delta_mean"], "total_sigma2_mean": thresholded["total_sigma2_mean"]}
            trial["conditions"][name] = {**row, "per_z": {str(z): v for z, v in per_z.items()}}
            _LOG.info(
                "seed=%d %-20s status=%-13s weight_var=%s rho=%s s_mean=%s se_s=%s | " +
                " | ".join(f"z={z:g} delta=%s sigma2=%s" for z in _Z_VALUES),
                seed, name, row["status"],
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('rho_mean'):.5g}" if "rho_mean" in row else "n/a",
                f"{row.get('s_mean'):.5g}" if "s_mean" in row else "n/a",
                f"{row.get('se_s_mean'):.5g}" if "se_s_mean" in row else "n/a",
                *[x for z in _Z_VALUES for x in (
                    f"{per_z[z]['delta_mean']:.5g}" if per_z else "n/a",
                    f"{per_z[z]['total_sigma2_mean']:.5g}" if per_z else "n/a",
                )],
            )
        for z in _Z_VALUES:
            c_amb = trial["conditions"]["ambiguous"]["per_z"].get(str(z))
            c_nmc = trial["conditions"]["noise_matched_clean"]["per_z"].get(str(z))
            if c_amb and c_nmc and trial["conditions"]["ambiguous"]["status"] == "COMPLETE" and trial["conditions"]["noise_matched_clean"]["status"] == "COMPLETE":
                trial.setdefault("per_z_summary", {})[str(z)] = {
                    "ambiguous_over_noise_matched_ratio": c_amb["total_sigma2_mean"] / c_nmc["total_sigma2_mean"],
                    "ambiguous_total_sigma2_over_mean_true_w2": c_amb["total_sigma2_mean"] / trial["conditions"]["ambiguous"]["mean_true_weight_sq"],
                }
        trials.append(trial)

    summary_by_z = {}
    for z in _Z_VALUES:
        ratios = [t["per_z_summary"][str(z)]["ambiguous_over_noise_matched_ratio"] for t in trials if "per_z_summary" in t and str(z) in t["per_z_summary"]]
        sigma2_over_true = [t["per_z_summary"][str(z)]["ambiguous_total_sigma2_over_mean_true_w2"] for t in trials if "per_z_summary" in t and str(z) in t["per_z_summary"]]
        summary_by_z[str(z)] = {
            "mean_ambiguous_over_noise_matched_ratio": float(np.mean(ratios)) if ratios else None,
            "mean_ambiguous_total_sigma2_over_mean_true_w2": float(np.mean(sigma2_over_true)) if sigma2_over_true else None,
        }
        _LOG.info("P5g z=%g HEADLINE: mean ratio(amb/nmc)=%s amb_sigma2/mean(W_true^2)=%s",
                  z, summary_by_z[str(z)]["mean_ambiguous_over_noise_matched_ratio"], summary_by_z[str(z)]["mean_ambiguous_total_sigma2_over_mean_true_w2"])

    return {
        "calibration_target_e2": target_e2, "chosen_hidden_variance": matched_variance,
        "achieved_e2_ratio_to_target": achieved_ratio, "within_10pct_tolerance": within_tolerance,
        "trials": trials, "summary_by_z": summary_by_z,
    }


def run() -> Mapping[str, Any]:
    _LOG.info("=== P5g: 12-cell grid (OLS+HC3, z in {2,3,4}) ===")
    twelve_cell = run_twelve_cell()
    _LOG.info("=== P5g: N sweep ===")
    n_sweep = run_n_sweep()
    _LOG.info("=== P5g: ambiguous benchmark ===")
    ambiguous_benchmark = run_ambiguous_benchmark()
    return {"twelve_cell": twelve_cell, "n_sweep": n_sweep, "ambiguous_benchmark": ambiguous_benchmark}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
