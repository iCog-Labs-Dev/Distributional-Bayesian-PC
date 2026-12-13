from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats as sp_stats

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.diagnostic_estep_soft_penalty as dsp
from bpcn.losses.distributional_kl import gaussian_kl
from bpcn.models.moments import moment_forward
from bpcn.training.gradients import compute_layer_gradients
from experiments._artifacts import atomic_write_json

_LOG = logging.getLogger(__name__)
_SCHEMA_VERSION = 1
_NOISE_MATCHED_HIDDEN_VARIANCE = 6.0
_ITERATION_COUNTS = (20, 100, 400)
_SIGMA2_SWEEP = tuple(np.geomspace(1e-5, 1.0, 25))  # broad sweep around alpha^2=1.0, v0=0.01

OUTPUT_PATH = Path("runs/diagnostics/e0b/results.json")

_CONDITIONS = (
    ("clean", False, amb._BASE_HIDDEN_VARIANCE),
    ("noise_matched_clean", False, _NOISE_MATCHED_HIDDEN_VARIANCE),
    ("ambiguous", True, amb._BASE_HIDDEN_VARIANCE),
)




def _full_set_e_and_residual(network, config, protocol, batches, e_step_fn):
    """e (inferred mean_error) and (y - m_p) (raw, inference-free target residual),
    concatenated over the full training set."""
    e_rows = []
    raw_residual_rows = []
    for batch in batches:
        key = jax.random.PRNGKey(protocol.training_seed)
        latents = e_step_fn(network, batch.inputs, batch.targets, config, key)
        m_z, v_z = latents.means[0], latents.variances[0]
        predictive = moment_forward(network.layers[0], batch.inputs, jnp.zeros_like(batch.inputs))
        terms = gaussian_kl(m_z, v_z, predictive.mean, predictive.variance)
        e_rows.append(np.asarray(terms.mean_error, dtype=np.float64))
        raw_residual_rows.append(np.asarray(batch.targets.mean - predictive.mean, dtype=np.float64))
    e_full = np.concatenate(e_rows, axis=0)
    raw_full = np.concatenate(raw_residual_rows, axis=0)
    return e_full, raw_full


def _latent_reach_for_condition(name, ambiguous, hidden_variance, protocol):
    dataset = amb._make_dataset(protocol, 0, ambiguous, hidden_variance)
    network, status, epochs, batches, config = amb._train_one(dataset, protocol)

    e_step_20 = dsp.make_soft_penalty_estep_scan(amb._BETA, steps=20)
    e_full, raw_full = _full_set_e_and_residual(network, config, protocol, batches, e_step_20)

    mean_e2 = float((e_full**2).mean())
    mean_raw2 = float((raw_full**2).mean())
    ratio = mean_e2 / mean_raw2 if mean_raw2 > 0 else float("nan")
    slope_fit = sp_stats.linregress(raw_full.ravel(), e_full.ravel())

    learned_weight = np.asarray(network.layers[0].mean, dtype=np.float64)
    true_weight = dataset.true_weight
    learned_norm = float(np.linalg.norm(learned_weight))
    true_norm = float(np.linalg.norm(true_weight))

    iteration_sweep = []
    for steps in _ITERATION_COUNTS:
        e_step_fn = dsp.make_soft_penalty_estep_scan(amb._BETA, steps=steps)
        e_iter, _ = _full_set_e_and_residual(network, config, protocol, batches, e_step_fn)
        iteration_sweep.append({"steps": steps, "mean_e2": float((e_iter**2).mean())})

    e2_by_steps = [row["mean_e2"] for row in iteration_sweep]
    still_growing = e2_by_steps[-1] > e2_by_steps[0] * 1.05  # >5% growth from 20->400
    still_shrinking = e2_by_steps[-1] < e2_by_steps[0] * 0.95

    row = {
        "condition": name,
        "status": status,
        "epochs": epochs,
        "mean_e2": mean_e2,
        "mean_raw_residual_sq": mean_raw2,
        "e2_to_raw_ratio": ratio,
        "slope_e_on_raw_residual": float(slope_fit.slope),
        "slope_se": float(slope_fit.stderr),
        "slope_r2": float(slope_fit.rvalue ** 2),
        "learned_weight_norm": learned_norm,
        "true_weight_norm": true_norm,
        "weight_norm_ratio": learned_norm / true_norm if true_norm > 0 else float("nan"),
        "iteration_sweep": iteration_sweep,
        "e2_still_growing_20_to_400": bool(still_growing),
        "e2_still_shrinking_20_to_400": bool(still_shrinking),
    }
    _LOG.info(
        "latent_reach %-20s status=%-13s e2=%.5g raw2=%.5g ratio=%.4f slope=%.4f(se=%.4f,r2=%.3f) "
        "|W_learned|=%.4f |W_true|=%.4f iter_e2=%s",
        name, status, mean_e2, mean_raw2, ratio, row["slope_e_on_raw_residual"], row["slope_se"],
        row["slope_r2"], learned_norm, true_norm, [r["mean_e2"] for r in iteration_sweep],
    )
    return row, network, config, batches


def run_part1(protocol) -> list[Mapping[str, Any]]:
    rows = []
    trained = {}
    for name, ambiguous, hidden_variance in _CONDITIONS:
        row, network, config, batches = _latent_reach_for_condition(name, ambiguous, hidden_variance, protocol)
        rows.append(row)
        trained[name] = (network, config, batches)
    return rows, trained



def _centered_crossing_for_condition(name, network, config, protocol, batches):

    layer = network.layers[0]
    e_step_fn = dsp.make_soft_penalty_estep_scan(amb._BETA, steps=20)
    data_scale = 1.0 / float(batches[0].inputs.shape[0])
    prior_scale = 1.0 / float(protocol.training_samples)

    crossings = []
    g_values = []
    for sigma2 in _SIGMA2_SWEEP:
        candidate_log_variance = jnp.full_like(layer.log_variance, float(np.log(sigma2)))
        candidate_layer = layer._replace(log_variance=candidate_log_variance)
        candidate_network = network._replace(
            layers=(candidate_layer,) + network.layers[1:]
        )

        g_data_total = 0.0
        g_prior_total = 0.0
        count = 0
        for batch in batches:
            key = jax.random.PRNGKey(protocol.training_seed)
            latents = e_step_fn(candidate_network, batch.inputs, batch.targets, config, key)
            m_z, v_z = latents.means[0], latents.variances[0]
            gradients = compute_layer_gradients(
                candidate_layer, batch.inputs, jnp.zeros_like(batch.inputs), m_z, v_z,
                data_scale=1.0, prior_scale=1.0, weight_kl_scale=1.0, mean_kl_scale=None,
            )
            inverse_variance_squared = (1.0 / gradients.predictive.variance) ** 2
            a_bi = 0.5 * gradients.variance_residual * inverse_variance_squared
            h_bj = gradients.input_second_moment
            a_bar = np.asarray(a_bi, dtype=np.float64).mean(axis=0)
            h_bar = np.asarray(h_bj, dtype=np.float64).mean(axis=0)
            total_sum = np.asarray(a_bi, dtype=np.float64).T @ np.asarray(h_bj, dtype=np.float64)
            b_count = a_bi.shape[0]
            covariance_part = total_sum - b_count * np.outer(a_bar, h_bar)
            g_data_total += data_scale * sigma2 * covariance_part.mean()
            g_prior_total += float(
                -prior_scale * 0.5 * config.update.hidden_weight_kl_scale
                * (sigma2 / (protocol.prior_std ** 2) - 1.0)
            )
            count += 1
        g_data = g_data_total / count
        g_prior = g_prior_total / count
        g_total = g_data + g_prior
        g_values.append({"sigma2": float(sigma2), "g_centered": g_data, "g_prior": g_prior, "g_total": g_total})

    for i in range(1, len(g_values)):
        previous, current = g_values[i - 1], g_values[i]
        if previous["g_total"] == 0.0:
            crossings.append(previous["sigma2"])
        elif np.sign(previous["g_total"]) != np.sign(current["g_total"]):
            # linear-interpolate in log(sigma2) for the zero crossing
            log_a, log_b = np.log(previous["sigma2"]), np.log(current["sigma2"])
            frac = previous["g_total"] / (previous["g_total"] - current["g_total"])
            crossings.append(float(np.exp(log_a + frac * (log_b - log_a))))

    return {
        "condition": name,
        "sweep": g_values,
        "crossings": crossings,
        "n_crossings": len(crossings),
    }


def run_part2(protocol, trained) -> list[Mapping[str, Any]]:
    rows = []
    for name, ambiguous, hidden_variance in _CONDITIONS:
        network, config, batches = trained[name]
        row = _centered_crossing_for_condition(name, network, config, protocol, batches)
        rows.append(row)
        _LOG.info(
            "static_crossing %-20s n_crossings=%d crossings=%s",
            name, row["n_crossings"], [f"{c:.5g}" for c in row["crossings"]],
        )
    return rows


def run() -> Mapping[str, Any]:
    protocol = amb.dtl._PROTOCOL

    _LOG.info("=== E0b part 1: latent reach ===")
    part1_rows, trained = run_part1(protocol)

    _LOG.info("=== E0b part 2: static crossing under the centred rule ===")
    part2_rows = run_part2(protocol, trained)

    by_condition = {row["condition"]: row for row in part2_rows}
    ambiguous_crossings = by_condition["ambiguous"]["crossings"]
    matched_crossings = by_condition["noise_matched_clean"]["crossings"]

    gate_result: Mapping[str, Any]
    if not ambiguous_crossings or not matched_crossings:
        gate_result = {
            "gate_passed": False,
            "reason": "at least one condition has zero sign crossings in the sweep range -- cannot form the ratio",
            "ambiguous_crossings": ambiguous_crossings,
            "noise_matched_clean_crossings": matched_crossings,
        }
    else:
        ambiguous_crossing = ambiguous_crossings[0]
        matched_crossing = matched_crossings[0]
        ratio = ambiguous_crossing / matched_crossing if matched_crossing != 0 else float("inf")
        gate_passed = ratio > 3.0
        true_weight_sq_mean = float(
            (amb._make_dataset(protocol, 0, True, amb._BASE_HIDDEN_VARIANCE).true_weight ** 2).mean()
        )
        current_sigma2_ambiguous = float(
            np.asarray(trained["ambiguous"][0].layers[0].weight_variance(), dtype=np.float64).mean()
        )
        gate_result = {
            "gate_passed": gate_passed,
            "ambiguous_crossing": ambiguous_crossing,
            "noise_matched_clean_crossing": matched_crossing,
            "ratio": ratio,
            "mean_true_weight_sq_ambiguous": true_weight_sq_mean,
            "ambiguous_crossing_vs_mean_true_weight_sq": ambiguous_crossing / true_weight_sq_mean,
            "ambiguous_crossing_above_current_converged_sigma2": ambiguous_crossing > current_sigma2_ambiguous,
            "current_converged_sigma2_ambiguous": current_sigma2_ambiguous,
        }

    _LOG.info("E0b GATE: %s", gate_result)

    return {
        "schema_version": _SCHEMA_VERSION,
        "experiment": "diagnostic_e0b",
        "beta": amb._BETA,
        "noise_matched_hidden_variance": _NOISE_MATCHED_HIDDEN_VARIANCE,
        "part1_latent_reach": part1_rows,
        "part2_static_crossing": part2_rows,
        "gate": gate_result,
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
