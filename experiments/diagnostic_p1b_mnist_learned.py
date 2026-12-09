"""P1b: did the MNIST baseline's hidden layers actually learn, or is this a
random-feature model with a trained readout?

1. Re-initialise with the checkpoint's seed/config; report ||W_ckpt - W_init|| /
   ||W_init|| per hidden layer (weight means).
2. Random-feature control: freeze all hidden layers at initialisation, train only the
   output layer for 10 epochs at batch 128, report MEAN accuracy, compare to the real
   baseline's 0.9322.

"""

from __future__ import annotations

import logging
from pathlib import Path

import jax
import numpy as np

import experiments.mnist as mnist
from bpcn import initialize_network, make_batch_step
from experiments.diagnostic_mnist_activation_confound import _load_checkpoint_unchecked

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_CHECKPOINT = Path("runs/diagnostics/mnist_stage8_bs128/baseline")
_FROZEN_EPOCHS = 10


def _relative_weight_change():
    checkpoint = _load_checkpoint_unchecked(_CHECKPOINT)
    network_ckpt, config = checkpoint.network, checkpoint.config

    root_key = jax.random.PRNGKey(0)  # settings.seed=0 for the baseline arm
    initialization_key, _, _ = jax.random.split(root_key, 3)
    network_init = initialize_network(initialization_key, config.model)

    _LOG.info("=== P1b.1: relative weight-mean change per hidden layer ===")
    for layer_index in range(network_ckpt.hidden_layer_count):
        w_ckpt = np.asarray(network_ckpt.layers[layer_index].mean, dtype=np.float64)
        w_init = np.asarray(network_init.layers[layer_index].mean, dtype=np.float64)
        norm_diff = np.linalg.norm(w_ckpt - w_init)
        norm_init = np.linalg.norm(w_init)
        _LOG.info(
            "layer=%d ||W_ckpt-W_init||=%.6g ||W_init||=%.6g relative_change=%.6g",
            layer_index, norm_diff, norm_init, norm_diff / norm_init,
        )
    return network_init, config


def _train_frozen_hidden(network_init, config, epochs: int):
    settings = mnist.MNISTExperimentConfig(
        variant=mnist.MNISTVariant.CATEGORICAL_MEAN,
        mlp_layers=((512, "relu"), (512, "relu"), (512, "relu")),
        batch_size=128,
        epochs=epochs,
        evaluate_every=epochs,
        seed=0,
    )
    train_split, test_split = mnist.load_full_mnist(settings.seed)
    root_key = jax.random.PRNGKey(settings.seed)
    _, training_key, evaluation_key = jax.random.split(root_key, 3)

    inner_batch_step = make_batch_step(config, len(train_split.inputs))

    def frozen_batch_step(network, batch, key):
        result = inner_batch_step(network, batch, key)
        refrozen_network = network._replace(
            layers=network.layers[:-1] + (result.network.layers[-1],)
        )
        return result._replace(network=refrozen_network)

    network = network_init
    for epoch in range(1, epochs + 1):
        network, summary = mnist.train_epoch(
            network, train_split, settings, frozen_batch_step, epoch, training_key
        )
        _LOG.info(
            "frozen-hidden epoch=%d/%d energy=%.5f finite=%s",
            epoch, epochs, summary.total_energy, summary.all_finite,
        )
        for layer_index in range(network.hidden_layer_count):
            unchanged = bool(
                np.array_equal(
                    np.asarray(network.layers[layer_index].mean),
                    np.asarray(network_init.layers[layer_index].mean),
                )
            )
            if not unchanged:
                _LOG.warning("hidden layer %d did NOT stay frozen -- bug in the wrapper", layer_index)

    final_evaluation = mnist.evaluate_network(
        network, test_split, config, jax.random.fold_in(evaluation_key, epochs)
    )
    _LOG.info(
        "frozen-hidden-feature control: MEAN accuracy=%.4f MEAN nll=%.4f (real baseline: 0.9322)",
        final_evaluation.mean_accuracy, -final_evaluation.mean_log_likelihood,
    )
    return final_evaluation


def main() -> None:
    network_init, config = _relative_weight_change()
    _LOG.info("=== P1b.2: random-feature control (hidden layers frozen at init, %d epochs) ===", _FROZEN_EPOCHS)
    _train_frozen_hidden(network_init, config, _FROZEN_EPOCHS)


if __name__ == "__main__":
    main()
