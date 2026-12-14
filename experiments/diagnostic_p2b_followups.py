
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.stats import linregress

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.diagnostic_estep_variance_ablation as dva
import experiments.diagnostic_n_scaling as ns
import experiments.diagnostic_soft_penalty_generalization as dsg
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
_SPEC = dtl._SPEC
_NOISE_MATCHED_HIDDEN_VARIANCE = 6.0
OUTPUT_PATH = Path("runs/diagnostics/p2b_followups/results.json")


def _lr_config(config):
    return replace(config, update=replace(config.update, hidden_mean_learning_rate=_MEAN_LR))


# ---------------------------------------------------------------------------
# Part 2: N sweep, tracking mode, closed_form + lr=0.01
# ---------------------------------------------------------------------------


def run_n_sweep() -> Mapping[str, Any]:
    base = lg._Protocol()
    results = []
    for n in ns.N_VALUES:
        for seed in ns.SEEDS:
            protocol = replace(
                base, training_samples=n, batch_size=n // 4,
                data_seed=base.data_seed + seed, network_seed=base.network_seed + seed,
                training_seed=base.training_seed + seed,
            )
            config = _lr_config(lg._build_bpcn_config(ns._SPEC, protocol))
            target_variance = lg._resolve_target_variance(ns._SPEC, protocol)
            data = lg._make_dataset(ns._SPEC, protocol)
            batches = lg._batches(data, target_variance, protocol)
            prior_scale = 1.0 / n  # tracking mode
            infer = make_estep(_BETA, closed_form=True)
            network, status, epochs = ns.train(infer, config, ns._SPEC, batches, protocol, prior_scale)
            row = {"n": n, "seed": seed, "status": status, "epochs": epochs}
            if status != "NON_FINITE":
                covariance = lg._noise_covariance(ns._SPEC, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                measured = ns._measure(network, config, protocol, batches, infer, exact, data, prior_scale)
                row.update(measured)
            results.append(row)
            _LOG.info(
                "N=%4d seed=%d status=%-13s epochs=%4d weight_var=%s ratio=%s kappa=%s e2=%s",
                n, seed, status, epochs,
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a",
                f"{row.get('kappa'):.4g}" if "kappa" in row else "n/a",
                f"{row.get('e_mean_sq'):.4g}" if "e_mean_sq" in row else "n/a",
            )

    finite = [r for r in results if r["status"] == "COMPLETE"]
    _LOG.info("N-sweep: %d/%d runs COMPLETE", len(finite), len(results))
    fit = None
    if len({r["n"] for r in finite}) >= 2:
        log_n = np.log([r["n"] for r in finite])
        log_wv = np.log([r["weight_variance"] for r in finite])
        result = linregress(log_n, log_wv)
        fit = {"slope": float(result.slope), "se": float(result.stderr), "r2": float(result.rvalue ** 2)}
        _LOG.info("N-slope (weight_variance): %.4f +- %.4f (R^2=%.4f)", fit["slope"], fit["se"], fit["r2"])
    return {"results": results, "fit": fit, "n_converged": len(finite), "n_total": len(results)}


# ---------------------------------------------------------------------------
# Part 3: 12 Stage-B cells, official gates and classification
# ---------------------------------------------------------------------------


def run_twelve_cell_grid() -> Mapping[str, Any]:
    protocol = lg._Protocol()
    infer = make_estep(_BETA, closed_form=True)
    cells = {}
    per_cell = []
    for case in lg._CASES:
        for output_variance in protocol.output_residual_variances:
            for target_mode in lg._TARGET_VARIANCE_MODES:
                spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                config = _lr_config(lg._build_bpcn_config(spec, protocol))
                data = lg._make_dataset(spec, protocol)
                target_variance = lg._resolve_target_variance(spec, protocol)
                result = dsg.train_cell(infer, config, spec, data, target_variance, protocol)
                cells[spec.cell_id] = result
                per_cell.append({
                    "cell_id": spec.cell_id, "status": result.status, "epochs": result.epochs,
                    "relative_mean_error": result.metrics.relative_mean_error if result.metrics else None,
                    "relative_variance_error": result.metrics.relative_variance_error if result.metrics else None,
                    "coverage_95": result.metrics.coverage_95 if result.metrics else None,
                    "weight_variance_ratio": result.metrics.weight_variance_ratio if result.metrics else None,
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%4d ratio=%s",
                    spec.cell_id, result.status, result.epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    _LOG.info("12-cell classification: %s -- %s", classification["status"], classification["summary"])
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


# ---------------------------------------------------------------------------
# Part 4: ambiguous vs noise-matched (hidden_variance=6), closed_form + lr=0.01
# ---------------------------------------------------------------------------


def run_ambiguous_comparison() -> Mapping[str, Any]:
    protocol = lg._Protocol()
    infer = make_estep(_BETA, closed_form=True)
    rows = {}
    for name, ambiguous, hidden_variance in (
        ("clean", False, amb._BASE_HIDDEN_VARIANCE if hasattr(amb, "_BASE_HIDDEN_VARIANCE") else 0.01),
        ("noise_matched_clean", False, _NOISE_MATCHED_HIDDEN_VARIANCE),
        ("ambiguous", True, 0.01),
    ):
        config = _lr_config(lg._build_bpcn_config(amb._SPEC, protocol))
        target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
        data = amb._make_dataset(protocol, 0, ambiguous, hidden_variance)
        batches = lg._batches(data, target_variance, protocol)
        network, status, epochs = dva.train(infer, config, amb._SPEC, batches, protocol)
        row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
        if status != "NON_FINITE":
            row.update(amb._measure(network, config, protocol, batches))
        rows[name] = row
        _LOG.info(
            "%-20s status=%-13s epochs=%4d weight_var=%s e2=%s",
            name, status, epochs,
            f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
            f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a",
        )

    ratio = None
    if all(r["status"] == "COMPLETE" for r in rows.values()):
        ratio = rows["ambiguous"]["weight_variance"] / rows["noise_matched_clean"]["weight_variance"]
        _LOG.info("ambiguous/noise_matched_clean weight_variance ratio = %.4f (earlier finding: 0.840)", ratio)
    return {"conditions": rows, "ratio": ratio}


def run() -> Mapping[str, Any]:
    _LOG.info("=== P2b followup 2: N sweep (closed_form, lr=%.3g) ===", _MEAN_LR)
    n_sweep = run_n_sweep()
    _LOG.info("=== P2b followup 3: 12 Stage-B cells (closed_form, lr=%.3g) ===", _MEAN_LR)
    twelve_cell = run_twelve_cell_grid()
    _LOG.info("=== P2b followup 4: ambiguous vs noise-matched (closed_form, lr=%.3g) ===", _MEAN_LR)
    ambiguous = run_ambiguous_comparison()
    return {"mean_lr": _MEAN_LR, "n_sweep": n_sweep, "twelve_cell_grid": twelve_cell, "ambiguous_comparison": ambiguous}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
