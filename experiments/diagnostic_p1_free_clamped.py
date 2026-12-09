"""P1: free/clamped contrast (critique Sec 8.1).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments.diagnostic_estep_variance_ablation import train
from experiments.diagnostic_mnist_activation_confound import _load_checkpoint_unchecked
from bpcn.data.types import Targets
from bpcn.inference.e_step import infer_latents, infer_target_free
from experiments._artifacts import atomic_write_json
import experiments.mnist as mnist

_LOG = logging.getLogger(__name__)
_SCHEMA_VERSION = 1

_BETA = 2.0
_BASE_HIDDEN_VARIANCE = 0.01
_NOISE_MATCHED_HIDDEN_VARIANCE = 6.0
_ITERATION_COUNTS = (20, 50, 100, 200, 400, 800, 1600)
_STABILITY_TOLERANCE = 0.01  # 1%

_MNIST_CHECKPOINT = Path("runs/diagnostics/mnist_stage8_bs128/baseline")
_MNIST_EXAMPLE_COUNT = 2048

OUTPUT_PATH = Path("runs/diagnostics/p1_free_clamped/results.json")


# ---------------------------------------------------------------------------
# Linear-Gaussian side: reference cell + the three ambiguous-benchmark conditions
# ---------------------------------------------------------------------------

_LG_CONDITIONS = (
    ("reference_cell", "plain", False, None),
    ("clean", "ambiguous_benchmark", False, _BASE_HIDDEN_VARIANCE),
    ("noise_matched_clean", "ambiguous_benchmark", False, _NOISE_MATCHED_HIDDEN_VARIANCE),
    ("ambiguous", "ambiguous_benchmark", True, _BASE_HIDDEN_VARIANCE),
)


def _train_lg_condition(protocol, dataset_kind, ambiguous, hidden_variance):
    spec = amb._SPEC
    config = lg._build_bpcn_config(spec, protocol)
    target_variance = lg._resolve_target_variance(spec, protocol)
    if dataset_kind == "plain":
        dataset = lg._make_dataset(spec, protocol)
    else:
        dataset = amb._make_dataset(protocol, 0, ambiguous, hidden_variance)
    batches = lg._batches(dataset, target_variance, protocol)
    infer = make_estep(_BETA)
    network, status, epochs = train(infer, config, spec, batches, protocol)
    return network, status, epochs, batches, config


def _natural_params(mean, variance):
    eta1 = mean / variance
    eta2 = -1.0 / (2.0 * variance)
    return eta1, eta2


def _free_clamped_delta(network, config, batch, steps, key):
    """Common-random-number free/clamped contrast at a given E-step iteration count,
    on the linear-Gaussian hidden layer."""
    stepped_config = replace(config, inference=replace(config.inference, steps=steps))
    infer = make_estep(_BETA)
    free = infer(network, batch.inputs, None, stepped_config, key)
    clamped = infer(network, batch.inputs, batch.targets, stepped_config, key)
    eta1_free, eta2_free = _natural_params(free.means[0], free.variances[0])
    eta1_clamped, eta2_clamped = _natural_params(clamped.means[0], clamped.variances[0])
    delta_eta1 = np.asarray(eta1_clamped - eta1_free, dtype=np.float64)
    delta_eta2 = np.asarray(eta2_clamped - eta2_free, dtype=np.float64)
    return float(np.abs(delta_eta1).mean()), float(np.abs(delta_eta2).mean())


_ABSOLUTE_FLOOR = 1e-8  # below this, treat the quantity as "effectively zero", not "unconverged"


def _converged_iteration_count(values_by_steps: Mapping[int, float]) -> int:
    ordered = sorted(values_by_steps)
    for i in range(len(ordered) - 1):
        current, nxt = values_by_steps[ordered[i]], values_by_steps[ordered[i + 1]]
        if abs(current) < _ABSOLUTE_FLOOR:
            if abs(nxt) < _ABSOLUTE_FLOOR:
                return ordered[i]
            continue
        relative_change = abs(nxt - current) / abs(current)
        if relative_change <= _STABILITY_TOLERANCE:
            return ordered[i]
    return ordered[-1]  # never stabilized within the tested range; report the largest tested


def run_lg_conditions(protocol) -> list[Mapping[str, Any]]:
    rows = []
    for name, dataset_kind, ambiguous, hidden_variance in _LG_CONDITIONS:
        network, status, epochs, batches, config = _train_lg_condition(
            protocol, dataset_kind, ambiguous, hidden_variance
        )
        batch = batches[0]
        key = jax.random.PRNGKey(protocol.training_seed)

        by_steps_eta1, by_steps_eta2 = {}, {}
        for steps in _ITERATION_COUNTS:
            mean_abs_d1, mean_abs_d2 = _free_clamped_delta(network, config, batch, steps, key)
            by_steps_eta1[steps] = mean_abs_d1
            by_steps_eta2[steps] = mean_abs_d2

        t_conv_eta1 = _converged_iteration_count(by_steps_eta1)
        t_conv_eta2 = _converged_iteration_count(by_steps_eta2)
        t_conv = max(t_conv_eta1, t_conv_eta2)  # the binding (slower) constraint

        row = {
            "condition": name,
            "status": status,
            "epochs": epochs,
            "mean_abs_delta_eta1_by_steps": by_steps_eta1,
            "mean_abs_delta_eta2_by_steps": by_steps_eta2,
            "t_converged_eta1": t_conv_eta1,
            "t_converged_eta2": t_conv_eta2,
            "t_converged": t_conv,
        }
        rows.append(row)
        _LOG.info(
            "LG %-20s status=%-13s |d_eta1|=%s |d_eta2|=%s T_conv(eta1/eta2/max)=%d/%d/%d",
            name, status,
            {k: round(v, 6) for k, v in by_steps_eta1.items()},
            {k: round(v, 6) for k, v in by_steps_eta2.items()},
            t_conv_eta1, t_conv_eta2, t_conv,
        )
    return rows


# ---------------------------------------------------------------------------
# MNIST side: baseline checkpoint, per hidden layer, 2048 training examples
# ---------------------------------------------------------------------------


def run_mnist(checkpoint_dir: Path, example_count: int) -> list[Mapping[str, Any]]:
    checkpoint = _load_checkpoint_unchecked(checkpoint_dir)
    network, config = checkpoint.network, checkpoint.config

    train_split, _test_split = mnist.load_full_mnist(0)  # seed 0, matching diagnostic_mnist_stage8's training seed
    inputs = jnp.asarray(train_split.inputs[:example_count])
    class_indices = jnp.asarray(train_split.class_indices[:example_count])
    targets = Targets(
        mean=jnp.zeros((example_count, config.model.output_dim)),
        variance=jnp.ones((example_count, config.model.output_dim)),
        class_indices=class_indices,
    )
    key = jax.random.PRNGKey(0)

    rows = []
    for layer_index in range(network.hidden_layer_count):
        by_steps_eta1, by_steps_eta2 = {}, {}
        for steps in _ITERATION_COUNTS:
            stepped_inference = replace(config.inference, steps=steps)
            free_result = infer_target_free(network, inputs, stepped_inference, key=key)
            clamped_result = infer_latents(
                network, inputs, targets,
                replace(config, inference=stepped_inference), key,
            )
            eta1_free, eta2_free = _natural_params(
                free_result.latents.means[layer_index], free_result.latents.variances[layer_index]
            )
            eta1_clamped, eta2_clamped = _natural_params(
                clamped_result.latents.means[layer_index], clamped_result.latents.variances[layer_index]
            )
            delta_eta1 = np.asarray(eta1_clamped - eta1_free, dtype=np.float64)
            delta_eta2 = np.asarray(eta2_clamped - eta2_free, dtype=np.float64)
            by_steps_eta1[steps] = float(np.abs(delta_eta1).mean())
            by_steps_eta2[steps] = float(np.abs(delta_eta2).mean())

        t_conv_eta1 = _converged_iteration_count(by_steps_eta1)
        t_conv_eta2 = _converged_iteration_count(by_steps_eta2)
        t_conv = max(t_conv_eta1, t_conv_eta2)
        row = {
            "layer_index": layer_index,
            "mean_abs_delta_eta1_by_steps": by_steps_eta1,
            "mean_abs_delta_eta2_by_steps": by_steps_eta2,
            "t_converged_eta1": t_conv_eta1,
            "t_converged_eta2": t_conv_eta2,
            "t_converged": t_conv,
        }
        rows.append(row)
        _LOG.info(
            "MNIST layer=%d |d_eta1|=%s |d_eta2|=%s T_conv(eta1/eta2/max)=%d/%d/%d",
            layer_index,
            {k: round(v, 6) for k, v in by_steps_eta1.items()},
            {k: round(v, 6) for k, v in by_steps_eta2.items()},
            t_conv_eta1, t_conv_eta2, t_conv,
        )
    return rows


def run() -> Mapping[str, Any]:
    protocol = lg._Protocol()

    _LOG.info("=== P1: linear-Gaussian reference cell + ambiguous-benchmark conditions ===")
    lg_rows = run_lg_conditions(protocol)

    _LOG.info("=== P1: MNIST baseline checkpoint, per hidden layer ===")
    mnist_rows = run_mnist(_MNIST_CHECKPOINT, _MNIST_EXAMPLE_COUNT)

    overall_t_converged = max(
        [row["t_converged"] for row in lg_rows] + [row["t_converged"] for row in mnist_rows]
    )
    _LOG.info("OVERALL T_z_converged (max across all conditions/layers) = %d", overall_t_converged)

    return {
        "schema_version": _SCHEMA_VERSION,
        "experiment": "diagnostic_p1_free_clamped",
        "beta": _BETA,
        "iteration_counts_tested": _ITERATION_COUNTS,
        "stability_tolerance": _STABILITY_TOLERANCE,
        "linear_gaussian": lg_rows,
        "mnist_baseline": mnist_rows,
        "t_z_converged": overall_t_converged,
    }


def save_result(result: Mapping[str, Any], path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
