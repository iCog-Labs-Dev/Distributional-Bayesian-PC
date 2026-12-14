"""T6 MNIST downstream-noise ledger and beta=2 E-step for ReLU MLPs."""
from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from bpcn.configs.base import BPCNConfig
from bpcn.data.types import Targets
from bpcn.inference.shared_energy import latent_free_energy, presynaptic_moments
from bpcn.inference.state import LatentState
from bpcn.models.activations import activation_moments
from bpcn.models.moments import moment_forward
from bpcn.models.network import Network
from bpcn.training.m_step import m_step
from bpcn.utils.safe_math import clamp_latent_log_variance, clamp_weight_log_variance

import experiments.diagnostic_kr4_t4_depth as t4

EMA_RATE = 0.02


def make_estep_residual_probe(config: BPCNConfig, v0: tuple[float, ...], beta: float = t4._BETA):
    """Run the beta=2 E-step on one batch and return the final relative latent gradient norm.

    This diagnostic is not used in training. It re-runs the E-step from the final network and
    compares the gradient norm after cfg.steps iterations with the initial norm.
    """
    cfg = config.inference

    def residual(network: Network, inputs, targets, key):
        network = jax.lax.stop_gradient(network)
        means, logvars = [], []
        feature_mean, feature_variance = inputs, jnp.zeros_like(inputs)
        for layer_index in range(network.hidden_layer_count):
            predictive = moment_forward(network.layers[layer_index], feature_mean, feature_variance)
            means.append(predictive.mean)
            logvars.append(jnp.log(jnp.maximum(predictive.variance, cfg.initial_variance)))
            feature_mean, feature_variance = activation_moments(
                network.hidden_activations[layer_index], means[-1], jnp.exp(logvars[-1])
            )

        def objective(means, logvars):
            state = LatentState(means=tuple(means), variances=tuple(jnp.exp(lv) for lv in logvars))
            base = latent_free_energy(
                network, inputs, state, targets=targets, key=key,
                mc_samples=config.update.training_mc_samples,
                output_loss_weight=config.update.output_loss_weight,
            )
            penalty = 0.0
            for lv, v0_l in zip(logvars, v0):
                log_ratio = lv - jnp.log(v0_l)
                penalty = penalty + beta * (jnp.exp(log_ratio) - log_ratio - 1.0).sum(axis=-1).mean()
            return base + penalty

        grad_fn = jax.grad(objective, argnums=(0, 1))

        def grad_norm(means, logvars):
            dmeans, dlogvars = grad_fn(means, logvars)
            return jnp.sqrt(sum(jnp.sum(dm ** 2) for dm in dmeans) + sum(jnp.sum(dlv ** 2) for dlv in dlogvars))

        def body(carry, _):
            means, logvars = carry
            dmeans, dlogvars = grad_fn(means, logvars)
            new_means = [m - cfg.mean_learning_rate * dm for m, dm in zip(means, dmeans)]
            new_logvars = [clamp_latent_log_variance(lv - cfg.log_variance_learning_rate * dlv)
                            for lv, dlv in zip(logvars, dlogvars)]
            return (new_means, new_logvars), None

        g0 = grad_norm(means, logvars)
        (means, logvars), _ = jax.lax.scan(body, (means, logvars), None, length=cfg.steps)
        g_last = grad_norm(means, logvars)
        return g_last / jnp.maximum(g0, 1e-30)

    return jax.jit(residual)


def init_mean_a2(network: Network) -> list[jax.Array]:
    return [jnp.zeros((network.layers[l].mean.shape[1],)) for l in range(network.hidden_layer_count)]


def make_ledger_batch_step(config: BPCNConfig, n_total: int, v0: tuple[float, ...]):
    """config.update.hidden_log_variance_learning_rate must be 0.0 -- the ledger below replaces
    that update entirely; the output layer's own rate is untouched."""
    if config.update.hidden_log_variance_learning_rate != 0.0:
        raise ValueError("make_ledger_batch_step requires hidden_log_variance_learning_rate=0.0")
    estep = t4._make_estep(config, v0=v0)
    prior_scale = 1.0 / float(n_total)

    def batch_step(network: Network, mean_a2, kappa, inputs, target_mean, target_variance, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=None)
        e_key, m_key = jax.random.split(key)
        latents = estep(network, inputs, targets, e_key)
        num_hidden = network.hidden_layer_count

        new_a2 = []
        for l in range(num_hidden):
            pre_mean, pre_variance = presynaptic_moments(network, inputs, latents, l)
            new_a2.append(jnp.mean(pre_mean ** 2 + pre_variance, axis=0))
        mean_a2 = [(1.0 - kappa) * a + kappa * nb for a, nb in zip(mean_a2, new_a2)]
        active_frac = [jnp.mean((latents.means[l] > 0).astype(jnp.float32)) for l in range(num_hidden)]

        result = m_step(network, latents, inputs, targets, config.update,
                         data_scale=data_scale, prior_scale=prior_scale, key=m_key)
        network = result.network

        # residual_variance is stored per-output-unit (shape = that layer's own output width,
        # e.g. 512 for a hidden layer vs. 10 for the output layer) but is always a uniform
        # broadcast of one scalar hyperparameter -- reduce via .mean() before combining D across
        # layers of different widths.
        downstream_noise = [None] * (num_hidden + 1)
        downstream_noise[num_hidden] = jnp.mean(network.layers[num_hidden].residual_variance)
        for l in range(num_hidden - 1, -1, -1):
            downstream_weight_mean = network.layers[l + 1].mean
            gain = jnp.mean(jnp.sum(downstream_weight_mean ** 2, axis=1))
            gate = active_frac[l + 1] if l + 1 < num_hidden else 1.0
            downstream_noise[l] = jnp.mean(network.layers[l].residual_variance) + gain * gate * downstream_noise[l + 1]

        new_layers = list(network.layers)
        for l in range(num_hidden):
            tau2 = network.layers[l].prior_std ** 2
            lambda_l = 1.0 / tau2 + float(n_total) * mean_a2[l][None, :] / downstream_noise[l]
            target_log_variance = clamp_weight_log_variance(-jnp.log(lambda_l))
            target_log_variance = jnp.broadcast_to(target_log_variance, network.layers[l].log_variance.shape)
            new_layers[l] = network.layers[l]._replace(log_variance=target_log_variance)
        network = network._replace(layers=tuple(new_layers))

        return network, mean_a2, tuple(downstream_noise[:num_hidden]), tuple(active_frac)

    return jax.jit(batch_step)
