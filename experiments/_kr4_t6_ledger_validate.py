"""Validate the generalized EMA ledger against P4b's known-good result
(weight_variance_ratio = 0.9953920881284126) on the same hidden-layer cell.
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

import experiments.linear_gaussian as lg
from experiments._kr4_t6_ledger import EMA_RATE, init_mean_a2, make_ledger_batch_step

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_P4B_REFERENCE_RATIO = 0.9953920881284126
_TOLERANCE = 0.05


def run() -> dict:
    protocol = replace(lg._Protocol(), max_epochs=4000)
    spec = lg.CellSpec("B_hidden", "independent", 0.01, "matched")
    data = lg._make_dataset(spec, protocol)
    target_variance = lg._resolve_target_variance(spec, protocol)
    batches = lg._batches(data, target_variance, protocol)

    base_config = lg._build_bpcn_config(spec, protocol)
    config = replace(base_config, update=replace(base_config.update, hidden_log_variance_learning_rate=0.0))
    network, frozen_index = lg._build_network(config, spec, protocol)
    reference_mean = np.asarray(network.layers[frozen_index].mean)
    reference_log_variance = np.asarray(network.layers[frozen_index].log_variance)

    v0 = (lg._hidden_residual_variance(spec.stage, protocol),)
    batch_step = make_ledger_batch_step(config, protocol.training_samples, v0)
    mean_a2 = init_mean_a2(network)

    key = jax.random.PRNGKey(protocol.training_seed)
    stable, status, epoch = 0, "NOT_CONVERGED", 0
    for epoch_index in range(protocol.max_epochs):
        prev_mean = np.asarray(network.layers[0].mean, dtype=np.float64).copy()
        prev_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64).copy()
        for batch_index, batch in enumerate(batches):
            key, batch_key = jax.random.split(key)
            kappa = 1.0 if (epoch_index == 0 and batch_index == 0) else EMA_RATE
            network, mean_a2, downstream, active_frac = batch_step(
                network, mean_a2, kappa, batch.inputs, batch.target_mean, batch.target_variance, batch_key,
            )
        lg._assert_frozen_layer_unchanged(network, frozen_index, reference_mean, reference_log_variance)
        cur_mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        cur_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64)
        epoch = epoch_index + 1
        mean_delta = float(np.abs(cur_mean - prev_mean).max())
        logvar_delta = float(np.abs(cur_logvar - prev_logvar).max())
        if not (math.isfinite(mean_delta) and math.isfinite(logvar_delta)):
            status = "NON_FINITE"
            break
        if max(mean_delta, logvar_delta) < protocol.convergence_tolerance:
            stable += 1
            if stable >= protocol.convergence_patience:
                status = "COMPLETE"
                break
        else:
            stable = 0

    noise_covariance = lg._noise_covariance(spec, data.true_weight, protocol)
    exact = lg._exact_posterior(data.train_inputs, data.train_targets, noise_covariance, protocol.prior_std)
    metrics = lg._cell_metrics(network, spec, exact, data, protocol)
    ratio = metrics.weight_variance_ratio
    within_tolerance = abs(ratio - _P4B_REFERENCE_RATIO) <= _TOLERANCE * _P4B_REFERENCE_RATIO
    result = {
        "status": status, "epochs": epoch, "weight_variance_ratio": ratio,
        "p4b_reference_ratio": _P4B_REFERENCE_RATIO, "within_5pct_tolerance": within_tolerance,
        "relative_mean_error": metrics.relative_mean_error,
        "relative_variance_error": metrics.relative_variance_error,
        "coverage_95": metrics.coverage_95,
        "final_downstream_noise": [float(np.asarray(d).mean()) for d in downstream],
        "final_active_frac": [float(np.asarray(a).mean()) for a in active_frac],
    }
    _LOG.info("ledger validation: status=%s epochs=%d ratio=%.6f (P4b=%.6f, within 5%%=%s)",
              status, epoch, ratio, _P4B_REFERENCE_RATIO, within_tolerance)
    return result


def main() -> None:
    result = run()
    print(result, flush=True)


if __name__ == "__main__":
    main()
