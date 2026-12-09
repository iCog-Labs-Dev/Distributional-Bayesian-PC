
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.stats import linregress

import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments.diagnostic_p3_precision_ledger import _N_VALUES, _SEEDS, _MEAN_LR, _train_ledger
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)
OUTPUT_PATH = Path("runs/diagnostics/p4b_downstream_noise/results.json")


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
            config = replace(base_config, update=replace(
                base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
            ))
            target_variance = lg._resolve_target_variance(dtl._SPEC, protocol)
            data = lg._make_dataset(dtl._SPEC, protocol)
            batches = lg._batches(data, target_variance, protocol)
            network, status, epochs = _train_ledger(
                config, dtl._SPEC, batches, protocol, reset_each_epoch=True, noise_variant="downstream",
            )
            row = {"n": n, "seed": seed, "status": status, "epochs": epochs}
            if status != "NON_FINITE":
                covariance = lg._noise_covariance(dtl._SPEC, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = lg._cell_metrics(network, dtl._SPEC, exact, data, protocol)
                weight_variance = float(network.layers[0].weight_variance().mean())
                row.update(
                    weight_variance=weight_variance,
                    exact_xy_variance=float(exact.diagonal_covariance.mean()),
                    weight_variance_ratio=metrics.weight_variance_ratio,
                    relative_mean_error=metrics.relative_mean_error,
                    relative_variance_error=metrics.relative_variance_error,
                    coverage_95=metrics.coverage_95,
                )
            rows.append(row)
            _LOG.info(
                "N=%-5d seed=%d status=%-13s epochs=%4d ratio=%s",
                n, seed, status, epochs,
                f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a",
            )

    converged = [r for r in rows if r["status"] == "COMPLETE"]
    slope_fit = None
    if len({r["n"] for r in converged}) >= 2:
        fit = linregress(np.log([r["n"] for r in converged]), np.log([r["weight_variance"] for r in converged]))
        slope_fit = {"slope": float(fit.slope), "stderr": float(fit.stderr), "r_squared": float(fit.rvalue ** 2)}
        _LOG.info("N-sweep log-log slope=%.4f (SE=%.4f, R^2=%.4f); target [-1.15,-0.85]",
                   fit.slope, fit.stderr, fit.rvalue ** 2)
    ratio_within_target = all(
        0.67 <= r["weight_variance_ratio"] <= 1.5 for r in converged if r.get("weight_variance_ratio")
    )
    return {"rows": rows, "slope_fit": slope_fit, "n_converged": len(converged), "n_total": len(rows),
            "ratio_within_0.67_1.5_at_every_n": ratio_within_target}


def run_twelve_cell() -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=4000)
    cells = {}
    per_cell = []
    for case in lg._CASES:
        for output_variance in protocol.output_residual_variances:
            for target_mode in lg._TARGET_VARIANCE_MODES:
                spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                base_config = lg._build_bpcn_config(spec, protocol)
                config = replace(base_config, update=replace(
                    base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
                ))
                data = lg._make_dataset(spec, protocol)
                target_variance = lg._resolve_target_variance(spec, protocol)
                batches = lg._batches(data, target_variance, protocol)
                network, status, epochs = _train_ledger(
                    config, spec, batches, protocol, reset_each_epoch=True, noise_variant="downstream",
                )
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
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d ratio=%s",
                    spec.cell_id, status, epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    in_target = all(
        0.67 <= c["weight_variance_ratio"] <= 1.5 for c in per_cell if c["weight_variance_ratio"]
    )
    _LOG.info("12-cell (downstream-noise ledger) classification: %s -- %s; all ratios in [0.67,1.5]: %s",
               classification["status"], classification["summary"], in_target)
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification,
            "all_ratios_in_0.67_1.5": in_target}


def run() -> Mapping[str, Any]:
    _LOG.info("=== P4b: 12-cell grid, max_epochs=4000 (downstream-noise ledger) ===")
    twelve_cell = run_twelve_cell()
    _LOG.info("=== P4b: N sweep (tracking, downstream-noise ledger) ===")
    n_sweep = run_n_sweep()
    return {"twelve_cell": twelve_cell, "n_sweep": n_sweep}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
