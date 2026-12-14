"""KR4 step 5(c): DBPCN A0 N-sweep (20-step, no penalty, tracking, 3 seeds)"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.stats import linregress

import experiments.diagnostic_n_scaling as ns
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)
OUTPUT_PATH = Path("runs/benchmark/a0_n_sweep/results.json")
_SEEDS = (0, 1, 2)


def run_n_sweep() -> Mapping[str, Any]:
    base = lg._Protocol()
    results = []
    for n in ns.N_VALUES:
        for seed in _SEEDS:
            protocol = replace(
                base, training_samples=n, batch_size=n // 4,
                data_seed=base.data_seed + seed, network_seed=base.network_seed + seed,
                training_seed=base.training_seed + seed,
            )
            config = lg._build_bpcn_config(ns._SPEC, protocol)  # A0: no lr override, default 0.05
            target_variance = lg._resolve_target_variance(ns._SPEC, protocol)
            data = lg._make_dataset(ns._SPEC, protocol)
            batches = lg._batches(data, target_variance, protocol)
            prior_scale = 1.0 / n  # tracking mode
            infer = make_estep(0.0, closed_form=False)  # A0: no soft penalty, 20-step gradient E-step
            network, status, epochs = ns.train(infer, config, ns._SPEC, batches, protocol, prior_scale)
            row = {"n": n, "seed": seed, "status": status, "epochs": epochs}
            if status != "NON_FINITE":
                covariance = lg._noise_covariance(ns._SPEC, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                measured = ns._measure(network, config, protocol, batches, infer, exact, data, prior_scale)
                row.update(measured)
            results.append(row)
            _LOG.info(
                "N=%4d seed=%d status=%-13s epochs=%4d weight_var=%s ratio=%s",
                n, seed, status, epochs,
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a",
            )

    finite = [r for r in results if r["status"] == "COMPLETE"]
    _LOG.info("A0 N-sweep: %d/%d runs COMPLETE", len(finite), len(results))
    fit = None
    if len({r["n"] for r in finite}) >= 2:
        log_n = np.log([r["n"] for r in finite])
        log_wv = np.log([r["weight_variance"] for r in finite])
        result = linregress(log_n, log_wv)
        fit = {"slope": float(result.slope), "se": float(result.stderr), "r2": float(result.rvalue ** 2)}
        _LOG.info("A0 N-slope (weight_variance): %.4f +- %.4f (R^2=%.4f)", fit["slope"], fit["se"], fit["r2"])
    return {"results": results, "fit": fit, "n_converged": len(finite), "n_total": len(results)}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run_n_sweep()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
