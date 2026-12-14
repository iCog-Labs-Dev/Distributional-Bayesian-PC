"""P1d: is the output term's pull on the hidden latents suppressed by batch averaging?
"""

from __future__ import annotations

import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import experiments.mnist as mnist
from bpcn.data.types import Targets
from bpcn.inference.e_step import infer_target_free
from bpcn.inference.shared_energy import (
    hidden_predictive_moments,
    output_energy,
)
from bpcn.losses.distributional_kl import gaussian_kl
from experiments.diagnostic_mnist_activation_confound import _load_checkpoint_unchecked

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_CHECKPOINT = Path("runs/diagnostics/mnist_stage8_bs128/baseline")


def _top_layer_transition_kl_per_example(network, inputs, latents, top_index):
    """Per-example (not batch-reduced) transition KL for the TOP hidden layer only --
    same gaussian_kl call bpcn/inference/shared_energy.py's hidden_transition_energy
    uses internally (line 74-79), but summed over units only, not meaned over batch,
    so each example's own contribution is isolated."""
    predictive = hidden_predictive_moments(network, inputs, latents, top_index)
    terms = gaussian_kl(
        latents.means[top_index], latents.variances[top_index],
        predictive.mean, predictive.variance,
    )
    return terms.value.sum(axis=-1)  # (B,) -- per-example, summed over units


def _per_example_output_energy(network, latents, targets, key, mc_samples):
    """output_energy, but called on a batch sliced down to one example at a time so we
    get a genuinely per-example value without relying on .mean()'s averaging."""
    # output_energy's categorical "mean" branch is per_example_nll(...).mean() --
    # for a single-example input this .mean() is a no-op (mean of one element).
    return output_energy(network, latents, targets, key, mc_samples)


def main() -> None:
    checkpoint = _load_checkpoint_unchecked(_CHECKPOINT)
    network, config = checkpoint.network, checkpoint.config
    train_split, _ = mnist.load_full_mnist(0)
    top_index = network.hidden_layer_count - 1
    key = jax.random.PRNGKey(0)

    _LOG.info("=== P1d.2: per-example |d(transition_KL)/d(m_L)| and |d(F_out)/d(m_L)|, B=1 vs B=64 ===")
    for batch_size in (1, 64):
        inputs = jnp.asarray(train_split.inputs[:batch_size])
        class_indices = jnp.asarray(train_split.class_indices[:batch_size])
        targets = Targets(
            mean=jnp.zeros((batch_size, config.model.output_dim)),
            variance=jnp.ones((batch_size, config.model.output_dim)),
            class_indices=class_indices,
        )
        free_result = infer_target_free(network, inputs, config.inference, key=key)
        free_latents = free_result.latents

        def transition_loss(top_mean):
            candidate = free_latents._replace(
                means=free_latents.means[:-1] + (top_mean,)
            )
            return _top_layer_transition_kl_per_example(network, inputs, candidate, top_index).sum()

        def output_loss(top_mean):
            candidate = free_latents._replace(
                means=free_latents.means[:-1] + (top_mean,)
            )
            return _per_example_output_energy(network, candidate, targets, key, config.update.training_mc_samples)

        grad_transition = jax.grad(transition_loss)(free_latents.top_mean)
        grad_output = jax.grad(output_loss)(free_latents.top_mean)

        mean_abs_grad_transition = float(jnp.abs(grad_transition).mean())
        mean_abs_grad_output = float(jnp.abs(grad_output).mean())
        _LOG.info(
            "B=%3d: mean|d(transition_KL)/d(m_L)| per example=%.6e | mean|d(F_out)/d(m_L)| per example=%.6e "
            "| ratio output/transition=%.4e",
            batch_size, mean_abs_grad_transition, mean_abs_grad_output,
            mean_abs_grad_output / mean_abs_grad_transition if mean_abs_grad_transition > 0 else float("nan"),
        )

    _LOG.info("=== P1d.4: kappa = v_z / v_p per hidden layer, MNIST baseline (2048 examples) ===")
    inputs = jnp.asarray(train_split.inputs[:2048])
    free_result = infer_target_free(network, inputs, config.inference, key=jax.random.PRNGKey(0))
    for layer_index in range(network.hidden_layer_count):
        predictive = hidden_predictive_moments(network, inputs, free_result.latents, layer_index)
        v_z = float(jnp.mean(free_result.latents.variances[layer_index]))
        v_p = float(jnp.mean(predictive.variance))
        _LOG.info("layer=%d v_z=%.6g v_p=%.6g kappa=v_z/v_p=%.6g", layer_index, v_z, v_p, v_z / v_p)


if __name__ == "__main__":
    main()
