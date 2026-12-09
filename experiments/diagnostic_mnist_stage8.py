from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import jax

from bpcn import InferenceConfig, UpdateConfig, initialize_network, make_batch_step
from bpcn.checkpoints import Checkpoint, _config_from_dict, _MANIFEST_NAME, _WEIGHTS_NAME, save_checkpoint
from bpcn.models.layer import Layer
from bpcn.models.network import Network
import experiments.mnist as mnist
from experiments._artifacts import atomic_write_json

_LOG = logging.getLogger(__name__)
_CHECKPOINT_EVERY = 5  

_MLP_LAYERS = ((512, "relu"), (512, "relu"), (512, "relu"))
_EPOCHS = 50
_SEED = 0
_BATCH_SIZE = 128
_BASE_RUN_DIR = Path("runs/diagnostics/mnist_stage8_bs128")

_ARM_OVERRIDES = {
    "baseline": dict(hidden_weight_kl_scale=1.0, hidden_log_variance_learning_rate=5e-2),
    "intervention": dict(hidden_weight_kl_scale=0.1, hidden_log_variance_learning_rate=5e-1),
}


def _settings_for_arm(arm_name: str, epochs: int = _EPOCHS) -> mnist.MNISTExperimentConfig:
    update = replace(UpdateConfig(), **_ARM_OVERRIDES[arm_name])
    inference = InferenceConfig()  # defaults: initial_mean_perturbation_std=0.1
    return mnist.MNISTExperimentConfig(
        variant=mnist.MNISTVariant.CATEGORICAL_MEAN,
        mlp_layers=_MLP_LAYERS,
        batch_size=_BATCH_SIZE,
        epochs=epochs,
        evaluate_every=5,
        seed=_SEED,
        run_dir=_BASE_RUN_DIR / arm_name,
        inference=inference,
        update=update,
    )


def _resume_dir_for(run_dir: Path) -> Path:
    return run_dir.parent / f"{run_dir.name}_resume"


def _load_resume_checkpoint(resume_dir: Path):
    """Same unchecked-load pattern as diagnostic_mnist_activation_confound.py (the
    strict prior_std equality check spuriously fails on any checkpoint that has been
    through a jax.jit boundary -- see that module's docstring). Returns
    (network, epoch_reached) or None if no valid resume checkpoint exists."""
    manifest_path = resume_dir / _MANIFEST_NAME
    weights_path = resume_dir / _WEIGHTS_NAME
    if not (manifest_path.is_file() and weights_path.is_file()):
        return None
    import numpy as np

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    config = _config_from_dict(manifest["config"])
    model = config.model
    layer_count = len(model.layer_dims) - 1
    with np.load(weights_path, allow_pickle=False) as archive:
        layers = []
        for index in range(layer_count):
            prefix = f"layer_{index}"
            layers.append(
                Layer(
                    mean=jax.numpy.asarray(archive[f"{prefix}_mean"]),
                    log_variance=jax.numpy.asarray(archive[f"{prefix}_log_variance"]),
                    residual_variance=jax.numpy.asarray(archive[f"{prefix}_residual_variance"]),
                    prior_std=float(np.asarray(archive[f"{prefix}_prior_std"]).item()),
                )
            )
    network = Network(
        layers=tuple(layers),
        hidden_activations=model.activations,
        output_likelihood=model.output_likelihood,
        output_estimator=model.output_estimator,
    )
    return network, int(manifest["metadata"]["epoch_reached"])


def run_arm(arm_name: str, epochs: int = _EPOCHS) -> Path:
    settings = _settings_for_arm(arm_name, epochs=epochs)
    bpcn_config = mnist.resolve_bpcn_config(settings)
    resume_dir = _resume_dir_for(settings.run_dir)
    _LOG.info(
        "=== arm=%s hidden_weight_kl_scale=%.4g hidden_log_variance_learning_rate=%.4g "
        "prior_scheme=%s run_dir=%s resume_dir=%s ===",
        arm_name,
        settings.update.hidden_weight_kl_scale,
        settings.update.hidden_log_variance_learning_rate,
        bpcn_config.model.prior_scheme,
        settings.run_dir,
        resume_dir,
    )

    resumed = _load_resume_checkpoint(resume_dir)
    root_key = jax.random.PRNGKey(settings.seed)
    initialization_key, training_key, evaluation_key = jax.random.split(root_key, 3)
    if resumed is not None:
        network, start_epoch = resumed
        _LOG.info("arm=%s RESUMING from checkpoint at epoch %d", arm_name, start_epoch)
    else:
        mnist.ensure_new_run_directory(settings.run_dir)
        _LOG.info("arm=%s loading full MNIST (fresh start)", arm_name)
        network = initialize_network(initialization_key, bpcn_config.model)
        start_epoch = 0

    train_split, test_split = mnist.load_full_mnist(settings.seed)
    batch_step = make_batch_step(bpcn_config, len(train_split.inputs))

    final_evaluation = None
    for epoch in range(start_epoch + 1, settings.epochs + 1):
        network, summary = mnist.train_epoch(
            network, train_split, settings, batch_step, epoch, training_key
        )
        if epoch % settings.evaluate_every == 0 or epoch == settings.epochs:
            final_evaluation = mnist.evaluate_network(
                network, test_split, bpcn_config, jax.random.fold_in(evaluation_key, epoch)
            )
            _LOG.info(
                "arm=%s epoch=%d/%d energy=%.5f MC[acc=%.4f nll=%.4f] MEAN[acc=%.4f nll=%.4f]",
                arm_name, epoch, settings.epochs, summary.total_energy,
                final_evaluation.mc_accuracy, -final_evaluation.mc_log_likelihood,
                final_evaluation.mean_accuracy, -final_evaluation.mean_log_likelihood,
            )
        else:
            _LOG.info(
                "arm=%s epoch=%d/%d energy=%.5f delta=%.5f finite=%s",
                arm_name, epoch, settings.epochs, summary.total_energy,
                summary.energy_delta, summary.all_finite,
            )

        if epoch % _CHECKPOINT_EVERY == 0 and epoch != settings.epochs:
            save_checkpoint(resume_dir, network, bpcn_config, metadata={"epoch_reached": epoch})
            _LOG.info("arm=%s checkpointed at epoch %d -> %s", arm_name, epoch, resume_dir)

    if final_evaluation is None:
        final_evaluation = mnist.evaluate_network(
            network, test_split, bpcn_config, jax.random.fold_in(evaluation_key, settings.epochs)
        )

    final_metrics = dict(final_evaluation._asdict())
    metadata = {
        "experiment": "mnist",
        "experiment_schema_version": mnist._EXPERIMENT_SCHEMA_VERSION,
        "variant": settings.variant.value,
        "dataset": {
            "name": "mnist", "classes": mnist._FULL_MNIST_CLASSES,
            "train_size": len(train_split.inputs), "test_size": len(test_split.inputs),
            "input_dim": mnist._INPUT_DIM, "output_dim": mnist._OUTPUT_DIM,
        },
        "architecture": {"mlp_layers": settings.mlp_layers},
        "training": {
            "batch_size": settings.batch_size, "epochs": settings.epochs,
            "evaluate_every": settings.evaluate_every, "seed": settings.seed,
            "evaluation_mc_samples": settings.evaluation_mc_samples,
            "gaussian_target_variance": settings.gaussian_target_variance,
            "gaussian_target_scale": settings.gaussian_target_scale,
        },
        "final_evaluation": final_metrics,
    }
    settings.run_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(settings.run_dir, network, bpcn_config, metadata=metadata)
    atomic_write_json(
        settings.run_dir / "history.json",
        {"schema_version": mnist._EXPERIMENT_SCHEMA_VERSION, "experiment": "mnist",
         "variant": settings.variant.value, "final_evaluation": final_metrics},
    )
    _LOG.info(
        "arm=%s saved to %s final_mean_accuracy=%.4f",
        arm_name, settings.run_dir, final_evaluation.mean_accuracy,
    )
    return settings.run_dir


def main() -> None:
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    requested = sys.argv[1:] or ["baseline", "intervention"]
    for arm_name in requested:
        run_arm(arm_name)


if __name__ == "__main__":
    main()
