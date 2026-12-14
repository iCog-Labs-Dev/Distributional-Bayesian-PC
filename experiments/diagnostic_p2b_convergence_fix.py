from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from bpcn.training.gradients import compute_layer_gradients
from bpcn.utils.safe_math import clamp_weight_log_variance
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_SPEC = dtl._SPEC
OUTPUT_PATH = Path("runs/diagnostics/p2b_convergence_fix/results.json")


def _make_batch_step(e_step_fn, config, update_steps: int, prior_scale: float):
    from bpcn.data.types import Targets
    from bpcn.training.m_step import m_step

    @jax.jit
    def batch_step(network, inputs, target_mean, target_variance, class_indices, key):
        data_scale = 1.0 / float(inputs.shape[0])
        e_key, m_key = jax.random.split(key)
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=class_indices)
        latents = e_step_fn(network, inputs, targets, config, e_key)
        keys = jax.random.split(m_key, update_steps)
        updated_network = network
        for index in range(update_steps):
            result = m_step(updated_network, latents, inputs, targets, config.update,
                             data_scale=data_scale, prior_scale=prior_scale, key=keys[index])
            updated_network = result.network
        return updated_network
    return batch_step


def _train_with_history(infer, config, spec, batches, protocol, prior_scale):
    network, frozen_index = lg._build_network(config, spec, protocol)
    frozen = network.layers[frozen_index]
    frozen_mean = np.asarray(frozen.mean).copy()
    frozen_logvar = np.asarray(frozen.log_variance).copy()
    learned = lg._learned_index(spec.stage)
    step = _make_batch_step(infer, config, config.update.steps, prior_scale)
    key = jax.random.PRNGKey(protocol.training_seed)
    stable = 0
    deltas = []
    for epoch in range(1, protocol.max_epochs + 1):
        old_mean = np.asarray(network.layers[learned].mean, dtype=np.float64).copy()
        old_logvar = np.asarray(network.layers[learned].log_variance, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network = step(network, batch.inputs, batch.targets.mean, batch.targets.variance,
                            batch.targets.class_indices, batch_key)
        layer = network.layers[learned]
        mean = np.asarray(layer.mean, dtype=np.float64)
        logvar = np.asarray(layer.log_variance, dtype=np.float64)
        if not (np.isfinite(mean).all() and np.isfinite(logvar).all()):
            return network, "NON_FINITE", epoch, deltas
        delta = max(np.abs(mean - old_mean).max(), np.abs(logvar - old_logvar).max())
        deltas.append(float(delta))
        stable = stable + 1 if delta < protocol.convergence_tolerance else 0
        if stable >= protocol.convergence_patience:
            break
    lg._assert_frozen_layer_unchanged(network, frozen_index, frozen_mean, frozen_logvar)
    status = "COMPLETE" if stable >= protocol.convergence_patience else "NOT_CONVERGED"
    return network, status, epoch, deltas


def _measure(network, config, protocol, data, prior_scale):
    covariance = lg._noise_covariance(_SPEC, data.true_weight, protocol)
    exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
    weight_variance = float(network.layers[0].weight_variance().mean())
    exact_variance = float(exact.diagonal_covariance.mean())
    metrics = lg._cell_metrics(network, _SPEC, exact, data, protocol)
    return {
        "weight_variance": weight_variance,
        "exact_xy_variance": exact_variance,
        "ratio": weight_variance / exact_variance,
        "relative_mean_error": metrics.relative_mean_error,
    }


def _row_radii_at_closed_form_latent(network, batch, protocol, config, mean_lr, logvar_lr):
    layer = network.layers[0]
    d = layer.input_dim
    infer_closed = make_estep(_BETA, closed_form=True)
    state = infer_closed(network, batch.inputs, batch.targets, config, jax.random.PRNGKey(0))
    target_mean, target_variance = state.means[0], state.variances[0]

    def update(params, row):
        candidate = layer._replace(
            mean=layer.mean.at[row].set(params[:d]),
            log_variance=layer.log_variance.at[row].set(params[d:]),
        )
        gradients = compute_layer_gradients(
            candidate, batch.inputs, jnp.zeros_like(batch.inputs),
            target_mean, target_variance,
            data_scale=1.0 / batch.inputs.shape[0], prior_scale=1.0 / protocol.training_samples,
            weight_kl_scale=config.update.hidden_weight_kl_scale, mean_kl_scale=config.update.hidden_mean_kl_scale,
        )
        mean = candidate.mean + mean_lr * gradients.mean_gradient
        logvar = clamp_weight_log_variance(candidate.log_variance + logvar_lr * gradients.log_variance_gradient)
        return jnp.concatenate((mean[row], logvar[row]))

    radii = []
    for row in range(layer.output_dim):
        params = jnp.concatenate((layer.mean[row], layer.log_variance[row]))
        jacobian = jax.jacfwd(lambda p: update(p, row))(params)
        eigenvalues = np.linalg.eigvals(np.asarray(jacobian, dtype=np.float64))
        radii.append(float(np.abs(eigenvalues).max()))
    return np.asarray(radii)


def _run_setting(label: str, protocol, config) -> Mapping[str, Any]:
    target_variance = lg._resolve_target_variance(_SPEC, protocol)
    data = lg._make_dataset(_SPEC, protocol)
    batches = lg._batches(data, target_variance, protocol)
    prior_scale = 1.0 / protocol.training_samples
    infer = make_estep(_BETA, closed_form=True)
    network, status, epochs, deltas = _train_with_history(infer, config, _SPEC, batches, protocol, prior_scale)
    row = {"label": label, "status": status, "epochs": epochs, "last_20_deltas": deltas[-20:]}
    if status != "NON_FINITE":
        row.update(_measure(network, config, protocol, data, prior_scale))
    _LOG.info(
        "%-45s status=%-13s epochs=%4d weight_var=%s ratio=%s mean_err=%s",
        label, status, epochs,
        f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
        f"{row.get('ratio'):.4g}" if "ratio" in row else "n/a",
        f"{row.get('relative_mean_error'):.4g}" if "relative_mean_error" in row else "n/a",
    )
    _LOG.info("  last 20 deltas: %s", [round(d, 4) for d in row["last_20_deltas"]])
    return row, network, config


def run() -> Mapping[str, Any]:
    base_protocol = lg._Protocol()
    base_config = lg._build_bpcn_config(_SPEC, base_protocol)

    rows = []
    networks = {}

    # (a) full batch
    protocol_a = replace(base_protocol, batch_size=base_protocol.training_samples)
    row_a, net_a, cfg_a = _run_setting("a_full_batch", protocol_a, base_config)
    rows.append(row_a)
    networks["a_full_batch"] = (net_a, cfg_a, protocol_a)

    # (b) reduced hidden_mean_learning_rate, minibatch
    for lr in (0.02, 0.01, 0.005):
        config_b = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=lr))
        row_b, net_b, cfg_b = _run_setting(f"b_lr_{lr}", base_protocol, config_b)
        rows.append(row_b)
        networks[f"b_lr_{lr}"] = (net_b, cfg_b, base_protocol)

    # (c) fewer M-step iterations, minibatch
    for steps in (4, 1):
        config_c = replace(base_config, update=replace(base_config.update, steps=steps))
        row_c, net_c, cfg_c = _run_setting(f"c_steps_{steps}", base_protocol, config_c)
        rows.append(row_c)
        networks[f"c_steps_{steps}"] = (net_c, cfg_c, base_protocol)

    # (d) full batch + reduced learning rate
    config_d = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=0.01))
    row_d, net_d, cfg_d = _run_setting("d_full_batch_lr_0.01", protocol_a, config_d)
    rows.append(row_d)
    networks["d_full_batch_lr_0.01"] = (net_d, cfg_d, protocol_a)

    converged = [r for r in rows if r["status"] == "COMPLETE"]
    full_batch_converged = row_a["status"] == "COMPLETE"
    any_minibatch_converged = any(r["status"] == "COMPLETE" for r in rows if r["label"] != "a_full_batch" and not r["label"].startswith("d_"))

    verdict = None
    if full_batch_converged and not any_minibatch_converged:
        verdict = "MINIBATCH_LIMIT_CYCLE_NOT_MECHANISM_B"
    elif not converged:
        verdict = "NOTHING_CONVERGED_CHECKING_SPECTRAL_RADIUS"
    else:
        verdict = "MIXED_RESULT_SEE_TABLE"
    _LOG.info("VERDICT: %s", verdict)

    spectral_radius_result = None
    if not converged:
        _LOG.info("=== nothing converged: computing joint mean/log-variance Jacobian spectral radius ===")
        net_a_state, cfg_a_state, proto_a_state = networks["a_full_batch"]
        data = lg._make_dataset(_SPEC, proto_a_state)
        target_variance = lg._resolve_target_variance(_SPEC, proto_a_state)
        batches = lg._batches(data, target_variance, proto_a_state)
        radii = _row_radii_at_closed_form_latent(
            net_a_state, batches[0], proto_a_state, cfg_a_state,
            cfg_a_state.update.hidden_mean_learning_rate, cfg_a_state.update.hidden_log_variance_learning_rate,
        )
        spectral_radius_result = {
            "radii": radii.tolist(),
            "max_radius": float(radii.max()),
            "fraction_above_1": float((radii > 1).mean()),
        }
        _LOG.info("Joint Jacobian spectral radii: max=%.4f fraction>1=%.2f", radii.max(), (radii > 1).mean())

    first_converged_followup = None
    if converged:
        best = converged[0]
        _LOG.info("=== first converged setting: %s -- would run the N-sweep/12-cell/ambiguous followups here ===", best["label"])
        first_converged_followup = {"label": best["label"]}

    return {
        "beta": _BETA,
        "settings": rows,
        "verdict": verdict,
        "spectral_radius_result": spectral_radius_result,
        "first_converged_setting": first_converged_followup,
    }


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
