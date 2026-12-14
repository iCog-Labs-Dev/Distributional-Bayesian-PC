"""Scratch diagnostic: why is T4's weight mean not converging? Three interventions on the
reference cell (seeds 1 and 2): (i) higher hidden mean LR, (ii) more epochs, (iii) closed-form
mean update (WLS normal equations using the same noise/target the precision ledger already uses,
bypassing M-step gradient descent for the mean entirely). Tracks relative_mean_error vs epoch.
"""
from __future__ import annotations

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from bpcn.training.m_step import m_step
from bpcn.utils.safe_math import clamp_weight_log_variance
from bpcn.data.types import Targets
import experiments.diagnostic_kr4_t4_depth as t4


def _rel_mean_err(mean, exact_mean):
    return float(np.linalg.norm(mean - exact_mean) / max(np.linalg.norm(exact_mean), 1e-300))


def run_variant_i_or_ii(protocol: t4.DepthProtocol, data: t4.DepthData, trace_every: int = 200):
    """Plain ledger-fixed training (same as main script) but traces relative_mean_error."""
    config, network = t4._build_network(protocol, data)
    frozen1_mean, frozen1_logvar = np.asarray(network.layers[1].mean), np.asarray(network.layers[1].log_variance)
    frozen2_mean, frozen2_logvar = np.asarray(network.layers[2].mean), np.asarray(network.layers[2].log_variance)
    batches = t4._batches(data, protocol, protocol.b)
    batch_step = t4._make_t4_batch_step(config, protocol, v0=(protocol.h1, protocol.h2))
    key = jax.random.PRNGKey(protocol.training_seed)
    alpha2 = protocol.prior_std ** 2
    Lambda = jnp.full_like(network.layers[0].log_variance, 1.0 / alpha2)
    exact = t4.exact_posterior_depth(data.train_inputs, data.train_targets, data.W2, data.W3,
                                      protocol.h1, protocol.h2, protocol.b, protocol.prior_std)
    trace = []
    for epoch_index in range(protocol.max_epochs):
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
        if (epoch_index + 1) % trace_every == 0 or epoch_index == protocol.max_epochs - 1:
            mean = np.asarray(network.layers[0].mean, dtype=np.float64)
            err = _rel_mean_err(mean, exact["mean"])
            trace.append((epoch_index + 1, err))
    return trace


def run_variant_iii_closed_form_mean(protocol: t4.DepthProtocol, data: t4.DepthData, trace_every: int = 50,
                                      max_epochs: int = 200):
    """Closed-form WLS mean update: Rhs += einsum('bi,bj->ij', m_z1/noise, x), mean = Rhs/Lambda.
    Mirrors the existing precision ledger exactly (same mean-field/per-scalar independence,
    same noise definition) but solves the mean in closed form instead of M-step gradient descent."""
    config, network = t4._build_network(protocol, data)
    frozen1_mean, frozen1_logvar = np.asarray(network.layers[1].mean), np.asarray(network.layers[1].log_variance)
    frozen2_mean, frozen2_logvar = np.asarray(network.layers[2].mean), np.asarray(network.layers[2].log_variance)
    batches = t4._batches(data, protocol, protocol.b)
    estep = t4._make_estep(config, v0=(protocol.h1, protocol.h2))
    key = jax.random.PRNGKey(protocol.training_seed)
    alpha2 = protocol.prior_std ** 2
    exact = t4.exact_posterior_depth(data.train_inputs, data.train_targets, data.W2, data.W3,
                                      protocol.h1, protocol.h2, protocol.b, protocol.prior_std)

    @jax.jit
    def batch_step(network, Lambda, Rhs, inputs, target_mean, target_variance, key):
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=None)
        latents = estep(network, inputs, targets, key)
        m_z1 = latents.means[0]
        layer0 = network.layers[0]
        downstream = t4._downstream_noise_from_z1(network, m_z1)
        noise = layer0.residual_variance + downstream
        Lambda_new = Lambda + jnp.einsum("bi,bj->ij", 1.0 / noise, inputs ** 2)
        Rhs_new = Rhs + jnp.einsum("bi,bj->ij", m_z1 / noise, inputs)
        new_mean = Rhs_new / Lambda_new
        new_layer0 = layer0._replace(mean=new_mean, log_variance=clamp_weight_log_variance(-jnp.log(Lambda_new)))
        updated = network._replace(layers=(new_layer0,) + network.layers[1:])
        return updated, Lambda_new, Rhs_new

    trace = []
    for epoch_index in range(max_epochs):
        Lambda = jnp.full_like(network.layers[0].log_variance, 1.0 / alpha2)
        Rhs = jnp.zeros_like(network.layers[0].mean)
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, Lambda, Rhs = batch_step(network, Lambda, Rhs, batch.inputs, batch.target_mean,
                                               batch.target_variance, batch_key)
            network = network._replace(layers=(
                network.layers[0],
                network.layers[1]._replace(mean=jnp.asarray(frozen1_mean), log_variance=jnp.asarray(frozen1_logvar)),
                network.layers[2]._replace(mean=jnp.asarray(frozen2_mean), log_variance=jnp.asarray(frozen2_logvar)),
            ))
        if (epoch_index + 1) % trace_every == 0 or epoch_index == max_epochs - 1:
            mean = np.asarray(network.layers[0].mean, dtype=np.float64)
            err = _rel_mean_err(mean, exact["mean"])
            trace.append((epoch_index + 1, err))
    return trace


def main():
    for seed in (1, 2):
        base_protocol = replace(t4.DepthProtocol(), data_seed=seed, network_seed=1000 + seed,
                                 training_seed=2000 + seed)
        data = t4.make_dataset(base_protocol)

        print(f"\n=== seed={seed}: baseline (lr={base_protocol.weight_mean_learning_rate}, 4000 epochs) ===")
        trace = run_variant_i_or_ii(replace(base_protocol, max_epochs=4000), data, trace_every=500)
        for ep, err in trace:
            print(f"  epoch={ep:5d} rel_mean_err={err:.6g}")

        print(f"\n=== seed={seed}: (i) higher mean LR = 0.1, 4000 epochs ===")
        trace = run_variant_i_or_ii(replace(base_protocol, max_epochs=4000, weight_mean_learning_rate=0.1),
                                     data, trace_every=500)
        for ep, err in trace:
            print(f"  epoch={ep:5d} rel_mean_err={err:.6g}")

        print(f"\n=== seed={seed}: (ii) more epochs, lr=0.01, 20000 epochs ===")
        trace = run_variant_i_or_ii(replace(base_protocol, max_epochs=20000), data, trace_every=2000)
        for ep, err in trace:
            print(f"  epoch={ep:5d} rel_mean_err={err:.6g}")

        print(f"\n=== seed={seed}: (iii) closed-form WLS mean update, 200 epochs ===")
        trace = run_variant_iii_closed_form_mean(base_protocol, data, trace_every=20, max_epochs=200)
        for ep, err in trace:
            print(f"  epoch={ep:5d} rel_mean_err={err:.6g}")


if __name__ == "__main__":
    main()
