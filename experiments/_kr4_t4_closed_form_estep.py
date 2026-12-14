"""Scratch Newton E-step for DBPCN B on T4.

Solves the penalized latent free-energy objective with damped, per-sample Newton steps.
Damping and log-variance clamping avoid the instability of plain Newton updates.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from bpcn.inference.shared_energy import latent_free_energy
from bpcn.inference.state import LatentState
from bpcn.models.activations import activation_moments
from bpcn.models.moments import moment_forward
from bpcn.utils.safe_math import clamp_latent_log_variance


def make_closed_form_estep_newton(config, v0: tuple, beta: float = 2.0, newton_iters: int = 150,
                                   ridge: float = 1e-4, damping: float = 0.3):
    cfg = config.inference

    def infer(network, inputs, targets, key):
        network = jax.lax.stop_gradient(network)
        n_layers = network.hidden_layer_count
        d = inputs.shape[-1]
        batch = inputs.shape[0]

        means, logvars = [], []
        feature_mean, feature_variance = inputs, jnp.zeros_like(inputs)
        for layer_index in range(n_layers):
            predictive = moment_forward(network.layers[layer_index], feature_mean, feature_variance)
            means.append(predictive.mean)
            logvars.append(jnp.log(jnp.maximum(predictive.variance, cfg.initial_variance)))
            feature_mean, feature_variance = activation_moments(
                network.hidden_activations[layer_index], means[-1], jnp.exp(logvars[-1])
            )

        shapes = [(d,)] * (2 * n_layers)
        sizes = [d] * (2 * n_layers)
        offsets = np.cumsum([0] + sizes)

        def pack_sample(ms_i, lvs_i):
            return jnp.concatenate(list(ms_i) + list(lvs_i))

        def unpack_sample(flat):
            parts = [flat[offsets[i]:offsets[i + 1]] for i in range(2 * n_layers)]
            return parts[:n_layers], parts[n_layers:]

        def per_sample_objective(flat, x_i, y_i, vy_i, key_i):
            ms_i, lvs_i = unpack_sample(flat)
            ms = [m[None, :] for m in ms_i]
            vs = [jnp.exp(lv)[None, :] for lv in lvs_i]
            state = LatentState(means=tuple(ms), variances=tuple(vs))
            x = x_i[None, :]
            from bpcn.data.types import Targets
            tgt = Targets(mean=y_i[None, :], variance=vy_i[None, :], class_indices=None)
            base = latent_free_energy(network, x, state, targets=tgt, key=key_i,
                                       mc_samples=config.update.training_mc_samples,
                                       output_loss_weight=config.update.output_loss_weight)
            penalty = 0.0
            for lv_i, v0_l in zip(lvs_i, v0):
                log_ratio = lv_i - jnp.log(v0_l)
                penalty = penalty + beta * jnp.sum(jnp.exp(log_ratio) - log_ratio - 1.0)
            return base + penalty

        flat0 = jax.vmap(pack_sample)(means, logvars)
        keys = jax.random.split(key, batch)

        grad_fn = jax.vmap(jax.grad(per_sample_objective), in_axes=(0, 0, 0, 0, 0))
        hess_fn = jax.vmap(jax.hessian(per_sample_objective), in_axes=(0, 0, 0, 0, 0))

        n_mean = n_layers * d

        def newton_body(flat, _):
            g = grad_fn(flat, inputs, targets.mean, targets.variance, keys)
            H = hess_fn(flat, inputs, targets.mean, targets.variance, keys)
            H = H + ridge * jnp.eye(H.shape[-1])[None, :, :]
            delta = jnp.linalg.solve(H, -g[..., None])[..., 0]
            flat = flat + damping * delta
            mean_part, logvar_part = flat[:, :n_mean], jnp.clip(flat[:, n_mean:], -20.0, 20.0)
            return jnp.concatenate([mean_part, logvar_part], axis=1), None

        flat, _ = jax.lax.scan(newton_body, flat0, None, length=newton_iters)
        ms_final, lvs_final = [], []
        for i in range(n_layers):
            ms_final.append(flat[:, offsets[i]:offsets[i + 1]])
            lvs_final.append(clamp_latent_log_variance(flat[:, offsets[n_layers + i]:offsets[n_layers + i + 1]]))
        return jax.lax.stop_gradient(
            LatentState(means=tuple(ms_final), variances=tuple(jnp.exp(lv) for lv in lvs_final))
        )

    return infer
