from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import experiments.mnist as mnist
from bpcn.data.types import Targets
from bpcn.inference.e_step import infer_latents, infer_target_free
from bpcn.inference.state import LatentState
from bpcn.inference.shared_energy import output_energy
from experiments.diagnostic_mnist_activation_confound import _load_checkpoint_unchecked

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_CHECKPOINT = Path("runs/diagnostics/mnist_stage8_bs128/baseline")
_EXAMPLE_COUNT = 2048
_STEPS = 20


def main() -> None:
    checkpoint = _load_checkpoint_unchecked(_CHECKPOINT)
    network, config = checkpoint.network, checkpoint.config
    train_split, _ = mnist.load_full_mnist(0)
    inputs = jnp.asarray(train_split.inputs[:_EXAMPLE_COUNT])
    true_class_indices = jnp.asarray(train_split.class_indices[:_EXAMPLE_COUNT])
    key = jax.random.PRNGKey(0)

    stepped_inference = replace(config.inference, steps=_STEPS)
    stepped_config = replace(config, inference=stepped_inference)

    free_result = infer_target_free(network, inputs, stepped_inference, key=key)
    targets_true = Targets(
        mean=jnp.zeros((_EXAMPLE_COUNT, config.model.output_dim)),
        variance=jnp.ones((_EXAMPLE_COUNT, config.model.output_dim)),
        class_indices=true_class_indices,
    )
    clamped_true = infer_latents(network, inputs, targets_true, stepped_config, key)

    _LOG.info("=== P1a.1: unrounded |delta_m| / |delta_v| per hidden layer, steps=%d ===", _STEPS)
    for layer_index in range(network.hidden_layer_count):
        dm = np.asarray(
            clamped_true.latents.means[layer_index] - free_result.latents.means[layer_index],
            dtype=np.float64,
        )
        dv = np.asarray(
            clamped_true.latents.variances[layer_index] - free_result.latents.variances[layer_index],
            dtype=np.float64,
        )
        _LOG.info(
            "layer=%d |dm| max=%.6e mean=%.6e | |dv| max=%.6e mean=%.6e",
            layer_index,
            np.abs(dm).max(), np.abs(dm).mean(),
            np.abs(dv).max(), np.abs(dv).mean(),
        )

    _LOG.info("=== P1a.2: positive control -- true / shuffled / shifted labels ===")
    rng = np.random.default_rng(0)
    shuffled_indices = jnp.asarray(rng.permutation(np.asarray(true_class_indices)))
    shifted_indices = jnp.asarray((np.asarray(true_class_indices) + 1) % 10)

    results = {}
    for label_name, class_indices in (
        ("true", true_class_indices),
        ("shuffled", shuffled_indices),
        ("shifted+1", shifted_indices),
    ):
        targets = Targets(
            mean=jnp.zeros((_EXAMPLE_COUNT, config.model.output_dim)),
            variance=jnp.ones((_EXAMPLE_COUNT, config.model.output_dim)),
            class_indices=class_indices,
        )
        clamped = infer_latents(network, inputs, targets, stepped_config, key)
        top_mean = np.asarray(clamped.latents.top_mean, dtype=np.float64)
        top_variance = np.asarray(clamped.latents.top_variance, dtype=np.float64)
        results[label_name] = (top_mean, top_variance)
        _LOG.info(
            "labels=%-10s top_mean[0,:5]=%s top_variance[0,:5]=%s",
            label_name, top_mean[0, :5], top_variance[0, :5],
        )

    true_mean, true_var = results["true"]
    for other in ("shuffled", "shifted+1"):
        other_mean, other_var = results[other]
        mean_diff = np.abs(true_mean - other_mean)
        var_diff = np.abs(true_var - other_var)
        _LOG.info(
            "true vs %-10s: |d(top_mean)| max=%.6e mean=%.6e | |d(top_variance)| max=%.6e mean=%.6e "
            "IDENTICAL=%s",
            other, mean_diff.max(), mean_diff.mean(), var_diff.max(), var_diff.mean(),
            bool(np.array_equal(true_mean, other_mean) and np.array_equal(true_var, other_var)),
        )

    _LOG.info("=== P1a.3: ||d(output_energy)/d(top_mean)|| at the free latent ===")
    free_latents = free_result.latents

    def loss_fn(top_mean):
        candidate = LatentState(
            means=free_latents.means[:-1] + (top_mean,),
            variances=free_latents.variances,
        )
        return output_energy(network, candidate, targets_true, key, config.update.training_mc_samples)

    grad = jax.grad(loss_fn)(free_latents.top_mean)
    grad_norm = float(jnp.sqrt(jnp.sum(grad.astype(jnp.float64) ** 2)))
    grad_mean_abs = float(jnp.abs(grad).mean())
    _LOG.info(
        "d(F_out)/d(m_L) at free latent: ||grad||=%.6e mean|grad|=%.6e shape=%s",
        grad_norm, grad_mean_abs, grad.shape,
    )
    if grad_norm == 0.0:
        _LOG.warning("GRADIENT IS EXACTLY ZERO -- the output term produces no pull on the top hidden layer at all.")
    else:
        _LOG.info("Gradient is nonzero: the output term IS acting on the top hidden layer's E-step objective.")


if __name__ == "__main__":
    main()
