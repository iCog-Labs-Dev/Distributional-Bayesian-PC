"""Final-week plan, E0: verify H6's mean/covariance decomposition before changing
anything.

H6: the hidden M-step's data-side log-variance gradient (gradients.py:94-102),
    g_data_ij = data_scale * sigma2_ij * sum_b a_bi * H_bj
  where a_bi = 0.5 * variance_residual_bi / predictive_variance_bi^2 and
  H_bj = input_second_moment_bj, decomposes as

    sum_b a_bi H_bj = B * a_bar_i * H_bar_j  +  sum_b (a_bi-a_bar_i)(H_bj-H_bar_j)
                      (mean part)               (covariance part)

H6 predicts the covariance part is ~0 in clean/noise_matched_clean and clearly positive
in ambiguous. This is the explicit gate for E1: if the covariance part does not separate
ambiguous from noise_matched_clean, E1 has no basis and this script says so and stops
(the orchestrating report, not this script, enforces "stop" by not proceeding to E1).

a_bi and H_bj are read directly off a real compute_layer_gradients call (exposed fields:
.variance_residual, .predictive.variance, .input_second_moment) -- not reimplemented --
at the SAME converged beta=2 state diagnostic_ambiguous_regression_v2.py trains (B_hidden
stage, three conditions: clean, noise_matched_clean at hidden_variance=6, ambiguous),
reusing its exact training path. Measurement only; no objective change.

Run: python -m experiments.diagnostic_mstep_gradient_decomposition
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

import experiments.diagnostic_ambiguous_regression_v2 as amb
from bpcn.training.gradients import compute_layer_gradients
from experiments._artifacts import atomic_write_json

_LOG = logging.getLogger(__name__)
_SCHEMA_VERSION = 1
_NOISE_MATCHED_HIDDEN_VARIANCE = 6.0  # task-specified, per Phase 3a's calibration
_SEED_TRIALS = amb._SEED_TRIALS

OUTPUT_PATH = Path("runs/diagnostics/mstep_gradient_decomposition/results.json")


def _accumulate_a_and_h(network, config, protocol, batches, e_step_fn):
    """Per-example a_bi and H_bj, concatenated over the full training set, read
    directly off compute_layer_gradients -- no reimplementation of its math."""
    layer = network.layers[0]
    a_rows = []
    h_rows = []
    for batch in batches:
        key = jax.random.PRNGKey(protocol.training_seed)
        latents = e_step_fn(network, batch.inputs, batch.targets, config, key)
        m_z, v_z = latents.means[0], latents.variances[0]
        gradients = compute_layer_gradients(
            layer,
            batch.inputs,
            jnp.zeros_like(batch.inputs),
            m_z,
            v_z,
            data_scale=1.0,
            prior_scale=1.0,
            weight_kl_scale=1.0,
            mean_kl_scale=None,
        )
        inverse_variance_squared = (1.0 / gradients.predictive.variance) ** 2
        a_bi = 0.5 * gradients.variance_residual * inverse_variance_squared
        h_bj = gradients.input_second_moment
        a_rows.append(np.asarray(a_bi, dtype=np.float64))
        h_rows.append(np.asarray(h_bj, dtype=np.float64))
    a_full = np.concatenate(a_rows, axis=0)  # (B, output_dim)
    h_full = np.concatenate(h_rows, axis=0)  # (B, input_dim)
    return a_full, h_full


def _decompose(a_full: np.ndarray, h_full: np.ndarray) -> Mapping[str, Any]:
    b_count = a_full.shape[0]
    a_bar = a_full.mean(axis=0)  # (output_dim,)
    h_bar = h_full.mean(axis=0)  # (input_dim,)

    total_sum = a_full.T @ h_full  # (output_dim, input_dim), = sum_b a_bi h_bj
    mean_part = b_count * np.outer(a_bar, h_bar)
    covariance_part = total_sum - mean_part

    return {
        "b_count": int(b_count),
        "mean_part_mean": float(mean_part.mean()),
        "mean_part_mean_abs": float(np.abs(mean_part).mean()),
        "mean_part_positive_fraction": float((mean_part > 0).mean()),
        "covariance_part_mean": float(covariance_part.mean()),
        "covariance_part_mean_abs": float(np.abs(covariance_part).mean()),
        "covariance_part_positive_fraction": float((covariance_part > 0).mean()),
        "total_sum_mean": float(total_sum.mean()),
        "covariance_over_total_ratio": float(
            covariance_part.mean() / total_sum.mean() if total_sum.mean() != 0 else float("nan")
        ),
    }


def _run_condition_decomposition(protocol, seed_offset, ambiguous, hidden_variance):
    dataset = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    network, status, epochs, batches, config = amb._train_one(dataset, protocol)
    e_step_fn = amb.dsp.make_soft_penalty_estep(amb._BETA)
    a_full, h_full = _accumulate_a_and_h(network, config, protocol, batches, e_step_fn)
    decomposition = _decompose(a_full, h_full)
    decomposition["status"] = status
    decomposition["epochs"] = epochs
    return decomposition


def run() -> Mapping[str, Any]:
    protocol = amb.dtl._PROTOCOL

    conditions = (
        ("clean", False, amb._BASE_HIDDEN_VARIANCE),
        ("noise_matched_clean", False, _NOISE_MATCHED_HIDDEN_VARIANCE),
        ("ambiguous", True, amb._BASE_HIDDEN_VARIANCE),
    )

    trials = []
    for seed_offset in _SEED_TRIALS:
        trial = {"seed_offset": seed_offset, "conditions": {}}
        for name, ambiguous, hidden_variance in conditions:
            decomposition = _run_condition_decomposition(protocol, seed_offset, ambiguous, hidden_variance)
            trial["conditions"][name] = decomposition
            _LOG.info(
                "seed=%d %-20s status=%-13s mean_part=%.6g(abs=%.6g,+frac=%.2f) "
                "cov_part=%.6g(abs=%.6g,+frac=%.2f) cov/total=%.4f",
                seed_offset,
                name,
                decomposition["status"],
                decomposition["mean_part_mean"],
                decomposition["mean_part_mean_abs"],
                decomposition["mean_part_positive_fraction"],
                decomposition["covariance_part_mean"],
                decomposition["covariance_part_mean_abs"],
                decomposition["covariance_part_positive_fraction"],
                decomposition["covariance_over_total_ratio"],
            )
        trials.append(trial)

    cov_abs_clean = np.mean([t["conditions"]["clean"]["covariance_part_mean_abs"] for t in trials])
    cov_abs_matched = np.mean([t["conditions"]["noise_matched_clean"]["covariance_part_mean_abs"] for t in trials])
    cov_abs_ambiguous = np.mean([t["conditions"]["ambiguous"]["covariance_part_mean_abs"] for t in trials])

    separates = cov_abs_ambiguous > 2.0 * max(cov_abs_clean, cov_abs_matched)
    verdict = "H6_SUPPORTED_COVARIANCE_SEPARATES" if separates else "H6_NOT_SUPPORTED_NO_SEPARATION"

    _LOG.info(
        "VERDICT: %s | mean |covariance_part|: clean=%.6g noise_matched_clean=%.6g ambiguous=%.6g",
        verdict, cov_abs_clean, cov_abs_matched, cov_abs_ambiguous,
    )

    return {
        "schema_version": _SCHEMA_VERSION,
        "experiment": "diagnostic_mstep_gradient_decomposition",
        "beta": amb._BETA,
        "noise_matched_hidden_variance": _NOISE_MATCHED_HIDDEN_VARIANCE,
        "seed_trials": _SEED_TRIALS,
        "trials": trials,
        "summary": {
            "mean_abs_covariance_part_clean": float(cov_abs_clean),
            "mean_abs_covariance_part_noise_matched_clean": float(cov_abs_matched),
            "mean_abs_covariance_part_ambiguous": float(cov_abs_ambiguous),
            "verdict": verdict,
        },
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
