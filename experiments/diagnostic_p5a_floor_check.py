"""Final-week Phase 5, P5a: confirm the N=4000 ratio uptick (P3/P4b/P4c) is a
MIN_WEIGHT_LOG_VARIANCE=-12 floor artifact, not a real property of the ledger.

Diagnostic-only override: widen MIN_WEIGHT_LOG_VARIANCE to -20 (monkeypatched on
bpcn.utils.safe_math, restored afterward) and rerun the P4b downstream-noise-ledger
N sweep (tracking, 3 seeds, all N). Expected: the N=4000 ratio returns to ~1.0, and
the full-range log-log slope (including N=4000) returns to ~-1.0.

Run: python -m experiments.diagnostic_p5a_floor_check
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.stats import linregress

import bpcn.utils.safe_math as safe_math
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments.diagnostic_p3_precision_ledger import _N_VALUES, _SEEDS, _MEAN_LR, _train_ledger
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)
OUTPUT_PATH = Path("runs/diagnostics/p5a_floor_check/results.json")
_WIDENED_FLOOR = -20.0


def run() -> Mapping[str, Any]:
    original_floor = safe_math.MIN_WEIGHT_LOG_VARIANCE
    _LOG.info("Overriding MIN_WEIGHT_LOG_VARIANCE: %.1f -> %.1f (diagnostic only)", original_floor, _WIDENED_FLOOR)
    safe_math.MIN_WEIGHT_LOG_VARIANCE = _WIDENED_FLOOR
    try:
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
                        log_variance_min=float(network.layers[0].log_variance.min()),
                    )
                rows.append(row)
                _LOG.info(
                    "N=%-5d seed=%d status=%-13s ratio=%s log_var_min=%s",
                    n, seed, status,
                    f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a",
                    f"{row.get('log_variance_min'):.3g}" if "log_variance_min" in row else "n/a",
                )

        converged = [r for r in rows if r["status"] == "COMPLETE"]
        fit = linregress(np.log([r["n"] for r in converged]), np.log([r["weight_variance"] for r in converged]))
        _LOG.info("P5a full-range (widened-floor) slope=%.4f (SE=%.4f, R^2=%.4f); target ~-1.0",
                   fit.slope, fit.stderr, fit.rvalue ** 2)
        n4000 = [r["weight_variance_ratio"] for r in converged if r["n"] == 4000]
        _LOG.info("P5a N=4000 ratios under widened floor: %s (expected ~1.0)", n4000)

        return {
            "widened_floor": _WIDENED_FLOOR, "original_floor": original_floor,
            "rows": rows,
            "slope_full_range": {"slope": float(fit.slope), "stderr": float(fit.stderr), "r_squared": float(fit.rvalue ** 2)},
            "n4000_ratios": n4000,
        }
    finally:
        safe_math.MIN_WEIGHT_LOG_VARIANCE = original_floor
        _LOG.info("Restored MIN_WEIGHT_LOG_VARIANCE to %.1f", original_floor)


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
