"""Test whether seed-0 mean convergence depends on C's changing variance.

Train C to capture its final log-variance, then retrain from scratch with that variance frozen
and only the mean-only M-step and Newton E-step active.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from bpcn.data.types import Targets
from bpcn.training.m_step import m_step
import experiments.diagnostic_kr4_t4_depth as t4


def run_c_capture_final_logvar(protocol: t4.DepthProtocol, data: t4.DepthData):
    result = t4.train_cell_c(protocol, data)
    config, network = t4._build_network(protocol, data)
    # Re-run identically to recover the final network state (train_cell_c only returns a summary).
    frozen1_mean, frozen1_logvar = np.asarray(network.layers[1].mean), np.asarray(network.layers[1].log_variance)
    frozen2_mean, frozen2_logvar = np.asarray(network.layers[2].mean), np.asarray(network.layers[2].log_variance)
    batches = t4._batches(data, protocol, protocol.b)
    batch_step = t4._make_t4_batch_step_c(config, protocol, v0=(protocol.h1, protocol.h2))
    key = jax.random.PRNGKey(protocol.training_seed)
    alpha2 = protocol.prior_std ** 2
    Lambda = jnp.full_like(network.layers[0].log_variance, 1.0 / alpha2)
    for epoch_index in range(result["epochs"]):
        Lambda = jnp.full_like(Lambda, 1.0 / alpha2)
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, latents, Lambda = batch_step(network, Lambda, batch.inputs, batch.target_mean,
                                                    batch.target_variance, batch_key)
            network = network._replace(layers=(
                network.layers[0],
                network.layers[1]._replace(mean=jnp.asarray(frozen1_mean), log_variance=jnp.asarray(frozen1_logvar)),
                network.layers[2]._replace(mean=jnp.asarray(frozen2_mean), log_variance=jnp.asarray(frozen2_logvar)),
            ))
    return result, np.asarray(network.layers[0].log_variance)


def run_mean_only_frozen_variance(protocol: t4.DepthProtocol, data: t4.DepthData, frozen_logvar: np.ndarray,
                                    max_epochs: int):
    config, network = t4._build_network(protocol, data)
    network = network._replace(layers=(
        network.layers[0]._replace(log_variance=jnp.asarray(frozen_logvar)),
        network.layers[1], network.layers[2],
    ))
    frozen1_mean, frozen1_logvar = np.asarray(network.layers[1].mean), np.asarray(network.layers[1].log_variance)
    frozen2_mean, frozen2_logvar = np.asarray(network.layers[2].mean), np.asarray(network.layers[2].log_variance)
    batches = t4._batches(data, protocol, protocol.b)
    estep = t4._make_closed_form_estep_newton(config, v0=(protocol.h1, protocol.h2))
    update_steps = config.update.steps
    prior_scale = 1.0 / float(protocol.training_samples)
    from dataclasses import replace
    mean_only_update = replace(config.update, hidden_log_variance_learning_rate=0.0,
                                output_log_variance_learning_rate=0.0)

    @jax.jit
    def batch_step(network, inputs, target_mean, target_variance, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=None)
        e_key, m_key = jax.random.split(key)
        latents = estep(network, inputs, targets, e_key)
        keys = jax.random.split(m_key, update_steps)
        updated = network
        for i in range(update_steps):
            result = m_step(updated, latents, inputs, targets, mean_only_update,
                             data_scale=data_scale, prior_scale=prior_scale, key=keys[i])
            updated = result.network
        # re-freeze layer0's log-variance -- mean_only_update already zeroes its own lr, but
        # m_step's hidden loop uses one shared (mean_lr, logvar_lr) pair for every hidden layer,
        # so this is a belt-and-suspenders re-impose, matching the existing frozen-layer pattern.
        updated = updated._replace(layers=(
            updated.layers[0]._replace(log_variance=jnp.asarray(frozen_logvar)),
            updated.layers[1], updated.layers[2],
        ))
        return updated, latents

    key = jax.random.PRNGKey(protocol.training_seed + 999)
    stable, status, epoch = 0, "NOT_CONVERGED", 0
    for epoch_index in range(max_epochs):
        prev_mean = np.asarray(network.layers[0].mean, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, latents = batch_step(network, batch.inputs, batch.target_mean, batch.target_variance, batch_key)
            network = network._replace(layers=(
                network.layers[0],
                network.layers[1]._replace(mean=jnp.asarray(frozen1_mean), log_variance=jnp.asarray(frozen1_logvar)),
                network.layers[2]._replace(mean=jnp.asarray(frozen2_mean), log_variance=jnp.asarray(frozen2_logvar)),
            ))
        cur_mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        epoch = epoch_index + 1
        mean_delta = float(np.abs(cur_mean - prev_mean).max())
        if not math.isfinite(mean_delta):
            status = "NON_FINITE"
            break
        if mean_delta < protocol.convergence_tolerance:
            stable += 1
            if stable >= protocol.convergence_patience:
                status = "COMPLETE"
                break
        else:
            stable = 0

    exact = t4.exact_posterior_depth(data.train_inputs, data.train_targets, data.W2, data.W3,
                                      protocol.h1, protocol.h2, protocol.b, protocol.prior_std)
    mean = np.asarray(network.layers[0].mean, dtype=np.float64)
    relative_mean_error = float(np.linalg.norm(mean - exact["mean"]) / max(np.linalg.norm(exact["mean"]), 1e-300))
    return {"status": status, "epochs": epoch, "relative_mean_error": relative_mean_error}


def main():
    protocol = t4.DepthProtocol()  # seed 0 defaults (data_seed=0, network_seed=1000, training_seed=2000)
    data = t4.make_dataset(protocol)
    c_result, final_logvar = run_c_capture_final_logvar(protocol, data)
    print(f"C (ledger) seed=0: status={c_result['status']} epochs={c_result['epochs']} "
          f"relative_mean_error={c_result['relative_mean_error']:.6g}", flush=True)
    frozen_result = run_mean_only_frozen_variance(protocol, data, final_logvar, max_epochs=protocol.max_epochs)
    print(f"Mean-only, variance frozen at C's converged value: status={frozen_result['status']} "
          f"epochs={frozen_result['epochs']} relative_mean_error={frozen_result['relative_mean_error']:.6g}",
          flush=True)


if __name__ == "__main__":
    main()
