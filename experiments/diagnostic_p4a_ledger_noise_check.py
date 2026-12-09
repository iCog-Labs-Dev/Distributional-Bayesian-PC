from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np

import experiments.linear_gaussian as lg
from bpcn.models.moments import moment_forward
from experiments.diagnostic_estep_soft_penalty import REFERENCE_VARIANCE, make_estep
from experiments.diagnostic_p3_precision_ledger import _train_ledger
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
OUTPUT_PATH = Path("runs/diagnostics/p4a_ledger_noise_check/results.json")


def _train_one_cell(case, output_variance, target_mode, protocol, v0):
    spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
    base_config = lg._build_bpcn_config(spec, protocol)
    config = replace(base_config, update=replace(
        base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
    ))
    data = lg._make_dataset(spec, protocol)
    target_variance = lg._resolve_target_variance(spec, protocol)
    batches = lg._batches(data, target_variance, protocol)
    network, status, epochs = _train_ledger(config, spec, batches, protocol, reset_each_epoch=True, v0=v0)
    covariance = lg._noise_covariance(spec, data.true_weight, protocol)
    exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
    metrics = None if status == "NON_FINITE" else lg._cell_metrics(network, spec, exact, data, protocol)
    e_step_fn = make_estep(_BETA, closed_form=True, v0=v0)
    key = __import__("jax").random.PRNGKey(protocol.training_seed)
    batch0 = batches[0]
    latents = e_step_fn(network, batch0.inputs, batch0.targets, config, key)
    v_z_mean = float(np.asarray(latents.variances[0]).mean())
    predictive = moment_forward(network.layers[0], batch0.inputs, jnp.zeros_like(batch0.inputs))
    v_p_mean = float(np.asarray(predictive.variance).mean())
    hidden_residual = lg._hidden_residual_variance(spec.stage, protocol)
    ledger_noise = hidden_residual + v_z_mean
    exact_noise = hidden_residual + output_variance
    return {
        "cell_id": spec.cell_id, "status": status, "epochs": epochs,
        "weight_variance_ratio": metrics.weight_variance_ratio if metrics else None,
        "relative_variance_error": metrics.relative_variance_error if metrics else None,
        "v_z_mean": v_z_mean, "v_p_mean": v_p_mean,
        "hidden_residual_variance": hidden_residual, "output_residual_variance": output_variance,
        "ledger_noise": ledger_noise, "exact_noise": exact_noise,
        "ledger_noise_over_exact_noise": ledger_noise / exact_noise,
    }


def run() -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=4000)

    _LOG.info("=== P4a item 1: v_z at convergence, b0.01 vs b0.1 (v0=%.4g) ===", REFERENCE_VARIANCE)
    one_b01 = _train_one_cell("independent", 0.01, "matched", protocol, REFERENCE_VARIANCE)
    one_b1 = _train_one_cell("independent", 0.1, "matched", protocol, REFERENCE_VARIANCE)
    for row in (one_b01, one_b1):
        _LOG.info(
            "%-45s v_z=%.5g v_p=%.5g ledger_noise=%.5g exact_noise=%.5g ledger/exact=%.4f ratio=%s",
            row["cell_id"], row["v_z_mean"], row["v_p_mean"], row["ledger_noise"], row["exact_noise"],
            row["ledger_noise_over_exact_noise"],
            f"{row['weight_variance_ratio']:.4g}" if row["weight_variance_ratio"] else "n/a",
        )

    _LOG.info("=== P4a item 2: rerun the 4 b0.01 cells with v0=0.005 ===")
    v0_test = 0.005
    rows_v0 = []
    for case in ("independent", "duplicate_agree"):
        for target_mode in ("matched", "production"):
            row = _train_one_cell(case, 0.01, target_mode, protocol, v0_test)
            rows_v0.append(row)
            _LOG.info(
                "%-45s v0=%.4g v_z=%.5g ledger_noise=%.5g exact_noise=%.5g ledger/exact=%.4f ratio=%s",
                row["cell_id"], v0_test, row["v_z_mean"], row["ledger_noise"], row["exact_noise"],
                row["ledger_noise_over_exact_noise"],
                f"{row['weight_variance_ratio']:.4g}" if row["weight_variance_ratio"] else "n/a",
            )

    mean_ratio_v0 = float(np.mean([r["weight_variance_ratio"] for r in rows_v0 if r["weight_variance_ratio"]]))
    _LOG.info("P4a item 2 mean weight_variance_ratio at v0=0.005: %.4f (predicted ~0.75)", mean_ratio_v0)

    return {
        "reference_variance_default": REFERENCE_VARIANCE,
        "v_z_check": {"b0.01": one_b01, "b0.1": one_b1},
        "v0_rerun": {"v0": v0_test, "rows": rows_v0, "mean_weight_variance_ratio": mean_ratio_v0},
    }


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
