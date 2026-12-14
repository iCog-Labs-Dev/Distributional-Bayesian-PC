"""KR4 T4 depth diagnostic: learn W1, with frozen random W2 and W3 above it.

After marginalising z1 and z2,
y = A W1 x + noise,  A = W3 @ W2,
Sigma_noise = h1*(A A^T) + h2*(W3 W3^T) + b*I.

The W1 posterior is coupled across output rows. Using column-major vec(W1),
Lambda_post = I/tau^2 + kron(X^T X, A^T Sigma_noise^-1 A)
w_post = Lambda_post^-1 @ vec(A^T Sigma_noise^-1 Y^T X)
Sigma_post = Lambda_post^-1

"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import linregress

from bpcn.configs.base import BPCNConfig, InferenceConfig, ModelConfig, UpdateConfig
from bpcn.data.types import Batch, Targets
from bpcn.inference.shared_energy import latent_free_energy
from bpcn.inference.state import LatentState
from bpcn.models.activations import activation_moments
from bpcn.models.moments import moment_forward
from bpcn.models.network import initialize_network
from bpcn.training.m_step import m_step
from bpcn.utils.safe_math import clamp_latent_log_variance, clamp_weight_log_variance
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

OUTPUT_PATH = Path("runs/benchmark/t4_depth/results.json")


@dataclass(frozen=True)
class DepthProtocol:
    dimension: int = 8
    training_samples: int = 256
    test_samples: int = 2000
    batch_size: int = 64
    prior_std: float = 1.0
    h1: float = 0.01   # layer 1's own injected noise (= Stage B's hidden_residual_variance)
    h2: float = 0.01   # layer 2's own injected noise (not specified by the task; matched to h1/b)
    b: float = 0.01    # final observation noise (= Stage B's output_residual_variance, matched case)
    max_epochs: int = 4000
    convergence_tolerance: float = 1e-6
    convergence_patience: int = 5
    data_seed: int = 0
    network_seed: int = 1000
    training_seed: int = 2000
    inference_steps: int = 20
    inference_mean_learning_rate: float = 0.1
    inference_log_variance_learning_rate: float = 0.05
    initial_latent_variance: float = 1e-2
    weight_mean_learning_rate: float = 0.01
    weight_log_variance_learning_rate: float = 0.05
    update_steps: int = 16


@dataclass(frozen=True)
class DepthData:
    train_inputs: np.ndarray
    train_targets: np.ndarray
    test_inputs: np.ndarray
    test_targets: np.ndarray
    W1_true: np.ndarray
    W2: np.ndarray
    W3: np.ndarray


def make_dataset(protocol: DepthProtocol) -> DepthData:
    rng = np.random.default_rng(protocol.data_seed)
    d = protocol.dimension
    W1_true = rng.standard_normal((d, d)) * protocol.prior_std
    W2 = rng.standard_normal((d, d))
    W3 = rng.standard_normal((d, d))

    def emit(x):
        n = len(x)
        z1 = x @ W1_true.T + math.sqrt(protocol.h1) * rng.standard_normal((n, d))
        z2 = z1 @ W2.T + math.sqrt(protocol.h2) * rng.standard_normal((n, d))
        y = z2 @ W3.T + math.sqrt(protocol.b) * rng.standard_normal((n, d))
        return y

    train_inputs = rng.standard_normal((protocol.training_samples, d))
    train_targets = emit(train_inputs)
    test_inputs = rng.standard_normal((protocol.test_samples, d))
    test_targets = emit(test_inputs)
    return DepthData(train_inputs.astype(np.float64), train_targets.astype(np.float64),
                      test_inputs.astype(np.float64), test_targets.astype(np.float64),
                      W1_true.astype(np.float64), W2.astype(np.float64), W3.astype(np.float64))


def exact_posterior_depth(X: np.ndarray, Y: np.ndarray, W2: np.ndarray, W3: np.ndarray,
                           h1: float, h2: float, b: float, prior_std: float) -> Mapping[str, np.ndarray]:
    """Exact GLS posterior over vec(W1) (column-major); see module docstring."""
    d = W2.shape[0]
    A = W3 @ W2
    sigma_noise = h1 * (A @ A.T) + h2 * (W3 @ W3.T) + b * np.eye(d)
    sigma_inv = np.linalg.inv(sigma_noise)
    C = A.T @ sigma_inv @ A
    G = X.T @ X
    tau2 = prior_std ** 2
    lambda_post = (1.0 / tau2) * np.eye(d * d) + np.kron(G, C)
    rhs = (A.T @ sigma_inv @ (Y.T @ X)).reshape(-1, order="F")
    sigma_post = np.linalg.inv(lambda_post)
    w_post = sigma_post @ rhs
    mean = w_post.reshape(d, d, order="F")
    diagonal_covariance = np.diag(sigma_post).reshape(d, d, order="F")
    return {"mean": mean, "diagonal_covariance": diagonal_covariance, "sigma_noise": sigma_noise,
            "precision": lambda_post, "covariance": sigma_post}


def _build_network(protocol: DepthProtocol, data: DepthData):
    d = protocol.dimension
    model = ModelConfig(
        input_dim=d, hidden_dims=(d, d), output_dim=d, activations=("identity", "identity"),
        initial_weight_log_variance=math.log(protocol.prior_std ** 2),
        hidden_prior_std=protocol.prior_std, output_prior_std=protocol.prior_std,
        hidden_residual_variance=protocol.h1,  # layer[0]'s own residual; layer[1] overridden below
        output_residual_variance=protocol.b,
        prior_scheme="constant", output_likelihood="gaussian", output_estimator="mean",
    )
    inference = InferenceConfig(
        steps=protocol.inference_steps, mean_learning_rate=protocol.inference_mean_learning_rate,
        log_variance_learning_rate=protocol.inference_log_variance_learning_rate,
        initial_variance=protocol.initial_latent_variance, initial_mean_perturbation_std=0.0,
    )
    update = UpdateConfig(
        steps=protocol.update_steps, hidden_mean_learning_rate=protocol.weight_mean_learning_rate,
        hidden_log_variance_learning_rate=protocol.weight_log_variance_learning_rate,
        output_mean_learning_rate=0.0, output_log_variance_learning_rate=0.0,
        hidden_weight_kl_scale=1.0, output_weight_kl_scale=1.0,
        hidden_mean_kl_scale=1.0, output_mean_kl_scale=1.0,
        training_mc_samples=1, output_loss_weight=1.0,
    )
    config = BPCNConfig(model=model, inference=inference, update=update)
    network = initialize_network(jax.random.PRNGKey(protocol.network_seed), config.model)

    frozen_logvar = math.log(1e-6)
    layer1 = network.layers[1]._replace(
        mean=jnp.asarray(data.W2, jnp.float32),
        log_variance=jnp.full_like(network.layers[1].log_variance, frozen_logvar),
        residual_variance=jnp.full_like(network.layers[1].residual_variance, protocol.h2),
    )
    layer2 = network.layers[2]._replace(
        mean=jnp.asarray(data.W3, jnp.float32), log_variance=jnp.full_like(network.layers[2].log_variance, frozen_logvar),
    )
    network = network._replace(layers=(network.layers[0], layer1, layer2))
    return config, network


def _batches(data: DepthData, protocol: DepthProtocol, target_variance: float) -> tuple[Batch, ...]:
    order = np.random.default_rng(protocol.training_seed).permutation(protocol.training_samples)
    batches = []
    for start in range(0, protocol.training_samples, protocol.batch_size):
        idx = order[start:start + protocol.batch_size]
        inputs = jnp.asarray(data.train_inputs[idx], jnp.float32)
        mean = jnp.asarray(data.train_targets[idx], jnp.float32)
        variance = jnp.full_like(mean, target_variance)
        batches.append(Batch(inputs=inputs, class_indices=None, target_mean=mean, target_variance=variance))
    return tuple(batches)


_BETA = 2.0  


def _make_estep(config: BPCNConfig, v0: tuple[float, ...], beta: float = _BETA):
    cfg = config.inference

    def infer(network, inputs, targets, key):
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

        def body(carry, _):
            means, logvars = carry
            dmeans, dlogvars = grad_fn(means, logvars)
            new_means = [m - cfg.mean_learning_rate * dm for m, dm in zip(means, dmeans)]
            new_logvars = [clamp_latent_log_variance(lv - cfg.log_variance_learning_rate * dlv)
                            for lv, dlv in zip(logvars, dlogvars)]
            return (new_means, new_logvars), None

        (means, logvars), _ = jax.lax.scan(body, (means, logvars), None, length=cfg.steps)
        return jax.lax.stop_gradient(LatentState(means=tuple(means), variances=tuple(jnp.exp(lv) for lv in logvars)))

    return infer


_NEWTON_ITERS = 150
_NEWTON_RIDGE = 1e-4
_NEWTON_DAMPING = 0.3


def _make_closed_form_estep_newton(config: BPCNConfig, v0: tuple[float, ...], beta: float = _BETA,
                                     newton_iters: int = _NEWTON_ITERS, ridge: float = _NEWTON_RIDGE,
                                     damping: float = _NEWTON_DAMPING):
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

        offsets = np.cumsum([0] + [d] * (2 * n_layers))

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
            tgt = Targets(mean=y_i[None, :], variance=vy_i[None, :], class_indices=None)
            base = latent_free_energy(network, x_i[None, :], state, targets=tgt, key=key_i,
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


def _make_t4_batch_step_b(config: BPCNConfig, protocol: DepthProtocol, v0: tuple[float, ...]):
    estep = _make_closed_form_estep_newton(config, v0)
    update_steps = config.update.steps
    prior_scale = 1.0 / float(protocol.training_samples)

    def batch_step(network, inputs, target_mean, target_variance, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=None)
        e_key, m_key = jax.random.split(key)
        latents = estep(network, inputs, targets, e_key)
        keys = jax.random.split(m_key, update_steps)
        updated = network
        for i in range(update_steps):
            result = m_step(updated, latents, inputs, targets, config.update,
                             data_scale=data_scale, prior_scale=prior_scale, key=keys[i])
            updated = result.network
        return updated, latents

    return jax.jit(batch_step)


def train_cell_b(protocol: DepthProtocol, data: DepthData) -> Mapping[str, Any]:
    """DBPCN B's version of train_cell: closed-form E-step, plain M-step, no ledger."""
    config, network = _build_network(protocol, data)
    frozen1_mean, frozen1_logvar = np.asarray(network.layers[1].mean), np.asarray(network.layers[1].log_variance)
    frozen2_mean, frozen2_logvar = np.asarray(network.layers[2].mean), np.asarray(network.layers[2].log_variance)
    batches = _batches(data, protocol, protocol.b)
    batch_step = _make_t4_batch_step_b(config, protocol, v0=(protocol.h1, protocol.h2))
    key = jax.random.PRNGKey(protocol.training_seed)
    stable = 0
    status, epoch = "NOT_CONVERGED", 0
    latents = None
    for epoch_index in range(protocol.max_epochs):
        prev_mean = np.asarray(network.layers[0].mean, dtype=np.float64).copy()
        prev_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, latents = batch_step(network, batch.inputs, batch.target_mean, batch.target_variance, batch_key)
            network = network._replace(layers=(
                network.layers[0],
                network.layers[1]._replace(mean=jnp.asarray(frozen1_mean), log_variance=jnp.asarray(frozen1_logvar)),
                network.layers[2]._replace(mean=jnp.asarray(frozen2_mean), log_variance=jnp.asarray(frozen2_logvar)),
            ))
        cur_mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        cur_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64)
        epoch = epoch_index + 1
        mean_delta = float(np.abs(cur_mean - prev_mean).max())
        logvar_delta = float(np.abs(cur_logvar - prev_logvar).max())
        if not (math.isfinite(mean_delta) and math.isfinite(logvar_delta)):
            status = "NON_FINITE"
            break
        if max(mean_delta, logvar_delta) < protocol.convergence_tolerance:
            stable += 1
            if stable >= protocol.convergence_patience:
                status = "COMPLETE"
                break
        else:
            stable = 0

    assert np.allclose(np.asarray(network.layers[1].mean), frozen1_mean), "frozen layer 1 changed"
    assert np.allclose(np.asarray(network.layers[2].mean), frozen2_mean), "frozen layer 2 changed"

    result = {"status": status, "epochs": epoch}
    if status != "NON_FINITE":
        exact = exact_posterior_depth(data.train_inputs, data.train_targets, data.W2, data.W3,
                                        protocol.h1, protocol.h2, protocol.b, protocol.prior_std)
        mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        weight_variance = np.asarray(network.layers[0].weight_variance(), dtype=np.float64)
        relative_mean_error = float(np.linalg.norm(mean - exact["mean"]) / max(np.linalg.norm(exact["mean"]), 1e-300))
        relative_variance_error = float(np.mean(np.abs(weight_variance - exact["diagonal_covariance"])) /
                                         max(np.mean(np.abs(exact["diagonal_covariance"])), 1e-300))
        covered = np.abs(mean - exact["mean"]) <= 1.96 * np.sqrt(weight_variance)
        result.update(
            weight_variance_ratio=float(weight_variance.mean() / exact["diagonal_covariance"].mean()),
            relative_mean_error=relative_mean_error, relative_variance_error=relative_variance_error,
            coverage_95=float(covered.mean()), mean_weight_variance=float(weight_variance.mean()),
            mean_exact_diagonal_covariance=float(exact["diagonal_covariance"].mean()),
        )
    return result


def run_reference_cell_b(seeds=(0, 1, 2), max_epochs: int = 4000) -> Mapping[str, Any]:
    rows = []
    for seed in seeds:
        protocol = replace(DepthProtocol(), max_epochs=max_epochs,
                            data_seed=seed, network_seed=1000 + seed, training_seed=2000 + seed)
        data = make_dataset(protocol)
        row = {"seed": seed, **train_cell_b(protocol, data)}
        rows.append(row)
        _LOG.info("[B] seed=%d status=%s epochs=%d ratio=%s mean_err=%s coverage=%s",
                   seed, row["status"], row["epochs"], row.get("weight_variance_ratio"),
                   row.get("relative_mean_error"), row.get("coverage_95"))
    return {"rows": rows}


def _make_t4_batch_step_c(config: BPCNConfig, protocol: DepthProtocol, v0: tuple[float, ...]):
    estep = _make_closed_form_estep_newton(config, v0)
    update_steps = config.update.steps
    prior_scale = 1.0 / float(protocol.training_samples)
    mean_only_update = replace(config.update, hidden_log_variance_learning_rate=0.0,
                                output_log_variance_learning_rate=0.0)

    def batch_step(network, Lambda, inputs, target_mean, target_variance, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=None)
        e_key, m_key = jax.random.split(key)
        latents = estep(network, inputs, targets, e_key)
        m_z1 = latents.means[0]
        keys = jax.random.split(m_key, update_steps)
        updated = network
        for i in range(update_steps):
            result = m_step(updated, latents, inputs, targets, mean_only_update,
                             data_scale=data_scale, prior_scale=prior_scale, key=keys[i])
            updated = result.network

        layer0 = updated.layers[0]
        downstream = _downstream_noise_from_z1(updated, m_z1)
        input_second_moment = inputs ** 2
        noise = layer0.residual_variance + downstream
        increment = jnp.einsum("bi,bj->ij", 1.0 / noise, input_second_moment)
        Lambda_new = Lambda + increment
        new_layer0 = layer0._replace(log_variance=clamp_weight_log_variance(-jnp.log(Lambda_new)))
        updated = updated._replace(layers=(new_layer0,) + updated.layers[1:])
        return updated, latents, Lambda_new

    return jax.jit(batch_step)


def train_cell_c(protocol: DepthProtocol, data: DepthData) -> Mapping[str, Any]:
    config, network = _build_network(protocol, data)
    frozen1_mean, frozen1_logvar = np.asarray(network.layers[1].mean), np.asarray(network.layers[1].log_variance)
    frozen2_mean, frozen2_logvar = np.asarray(network.layers[2].mean), np.asarray(network.layers[2].log_variance)
    batches = _batches(data, protocol, protocol.b)
    batch_step = _make_t4_batch_step_c(config, protocol, v0=(protocol.h1, protocol.h2))
    key = jax.random.PRNGKey(protocol.training_seed)
    alpha2 = protocol.prior_std ** 2
    Lambda = jnp.full_like(network.layers[0].log_variance, 1.0 / alpha2)
    stable = 0
    status, epoch = "NOT_CONVERGED", 0
    for epoch_index in range(protocol.max_epochs):
        Lambda = jnp.full_like(Lambda, 1.0 / alpha2)
        prev_mean = np.asarray(network.layers[0].mean, dtype=np.float64).copy()
        prev_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, latents, Lambda = batch_step(network, Lambda, batch.inputs, batch.target_mean,
                                                    batch.target_variance, batch_key)
            network = network._replace(layers=(
                network.layers[0],
                network.layers[1]._replace(mean=jnp.asarray(frozen1_mean), log_variance=jnp.asarray(frozen1_logvar)),
                network.layers[2]._replace(mean=jnp.asarray(frozen2_mean), log_variance=jnp.asarray(frozen2_logvar)),
            ))
        cur_mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        cur_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64)
        epoch = epoch_index + 1
        mean_delta = float(np.abs(cur_mean - prev_mean).max())
        logvar_delta = float(np.abs(cur_logvar - prev_logvar).max())
        if not (math.isfinite(mean_delta) and math.isfinite(logvar_delta)):
            status = "NON_FINITE"
            break
        if max(mean_delta, logvar_delta) < protocol.convergence_tolerance:
            stable += 1
            if stable >= protocol.convergence_patience:
                status = "COMPLETE"
                break
        else:
            stable = 0

    assert np.allclose(np.asarray(network.layers[1].mean), frozen1_mean), "frozen layer 1 changed"
    assert np.allclose(np.asarray(network.layers[2].mean), frozen2_mean), "frozen layer 2 changed"

    result = {"status": status, "epochs": epoch}
    if status != "NON_FINITE":
        exact = exact_posterior_depth(data.train_inputs, data.train_targets, data.W2, data.W3,
                                        protocol.h1, protocol.h2, protocol.b, protocol.prior_std)
        mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        weight_variance = np.asarray(network.layers[0].weight_variance(), dtype=np.float64)
        relative_mean_error = float(np.linalg.norm(mean - exact["mean"]) / max(np.linalg.norm(exact["mean"]), 1e-300))
        relative_variance_error = float(np.mean(np.abs(weight_variance - exact["diagonal_covariance"])) /
                                         max(np.mean(np.abs(exact["diagonal_covariance"])), 1e-300))
        covered = np.abs(mean - exact["mean"]) <= 1.96 * np.sqrt(weight_variance)
        result.update(
            weight_variance_ratio=float(weight_variance.mean() / exact["diagonal_covariance"].mean()),
            relative_mean_error=relative_mean_error, relative_variance_error=relative_variance_error,
            coverage_95=float(covered.mean()), mean_weight_variance=float(weight_variance.mean()),
            mean_exact_diagonal_covariance=float(exact["diagonal_covariance"].mean()),
        )
    return result


def run_reference_cell_c(seeds=(0, 1, 2), max_epochs: int = 4000) -> Mapping[str, Any]:
    rows = []
    for seed in seeds:
        protocol = replace(DepthProtocol(), max_epochs=max_epochs,
                            data_seed=seed, network_seed=1000 + seed, training_seed=2000 + seed)
        data = make_dataset(protocol)
        row = {"seed": seed, **train_cell_c(protocol, data)}
        rows.append(row)
        _LOG.info("[C] seed=%d status=%s epochs=%d ratio=%s mean_err=%s coverage=%s",
                   seed, row["status"], row["epochs"], row.get("weight_variance_ratio"),
                   row.get("relative_mean_error"), row.get("coverage_95"))
    return {"rows": rows}


def _downstream_noise_from_z1(network, m_z1):
    predictive1 = moment_forward(network.layers[1], m_z1, jnp.zeros_like(m_z1))
    return moment_forward(network.layers[2], predictive1.mean, predictive1.variance).variance


def _make_t4_batch_step(config: BPCNConfig, protocol: DepthProtocol, v0: tuple[float, ...]):
    estep = _make_estep(config, v0)
    update_steps = config.update.steps
    prior_scale = 1.0 / float(protocol.training_samples)
    mean_only_update = replace(config.update, hidden_log_variance_learning_rate=0.0,
                                output_log_variance_learning_rate=0.0)
    def batch_step(network, Lambda, inputs, target_mean, target_variance, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=None)
        e_key, m_key = jax.random.split(key)
        latents = estep(network, inputs, targets, e_key)
        m_z1, v_z1 = latents.means[0], latents.variances[0]
        keys = jax.random.split(m_key, update_steps)
        updated = network
        for i in range(update_steps):
            result = m_step(updated, latents, inputs, targets, mean_only_update,
                             data_scale=data_scale, prior_scale=prior_scale, key=keys[i])
            updated = result.network

        layer0 = updated.layers[0]
        downstream = _downstream_noise_from_z1(updated, m_z1)
        input_second_moment = inputs ** 2
        noise = layer0.residual_variance + downstream
        increment = jnp.einsum("bi,bj->ij", 1.0 / noise, input_second_moment)
        Lambda_new = Lambda + increment
        new_layer0 = layer0._replace(log_variance=clamp_weight_log_variance(-jnp.log(Lambda_new)))
        updated = updated._replace(layers=(new_layer0,) + updated.layers[1:])
        return updated, latents, Lambda_new

    return jax.jit(batch_step)


def train_cell(protocol: DepthProtocol, data: DepthData) -> Mapping[str, Any]:
    config, network = _build_network(protocol, data)
    frozen1_mean, frozen1_logvar = np.asarray(network.layers[1].mean), np.asarray(network.layers[1].log_variance)
    frozen2_mean, frozen2_logvar = np.asarray(network.layers[2].mean), np.asarray(network.layers[2].log_variance)
    batches = _batches(data, protocol, protocol.b)
    batch_step = _make_t4_batch_step(config, protocol, v0=(protocol.h1, protocol.h2))
    key = jax.random.PRNGKey(protocol.training_seed)
    alpha2 = protocol.prior_std ** 2
    Lambda = jnp.full_like(network.layers[0].log_variance, 1.0 / alpha2)
    stable = 0
    status, epoch = "NOT_CONVERGED", 0
    latents = None
    for epoch_index in range(protocol.max_epochs):
        Lambda = jnp.full_like(Lambda, 1.0 / alpha2)  # reset each epoch -- avoids double-counting
        prev_mean = np.asarray(network.layers[0].mean, dtype=np.float64).copy()
        prev_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, latents, Lambda = batch_step(network, Lambda, batch.inputs, batch.target_mean, batch.target_variance, batch_key)
            
            network = network._replace(layers=(
                network.layers[0],
                network.layers[1]._replace(mean=jnp.asarray(frozen1_mean), log_variance=jnp.asarray(frozen1_logvar)),
                network.layers[2]._replace(mean=jnp.asarray(frozen2_mean), log_variance=jnp.asarray(frozen2_logvar)),
            ))
        cur_mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        cur_logvar = np.asarray(network.layers[0].log_variance, dtype=np.float64)
        epoch = epoch_index + 1
        mean_delta = float(np.abs(cur_mean - prev_mean).max())
        logvar_delta = float(np.abs(cur_logvar - prev_logvar).max())
        if not (math.isfinite(mean_delta) and math.isfinite(logvar_delta)):
            status = "NON_FINITE"
            break
        if max(mean_delta, logvar_delta) < protocol.convergence_tolerance:
            stable += 1
            if stable >= protocol.convergence_patience:
                status = "COMPLETE"
                break
        else:
            stable = 0

    assert np.allclose(np.asarray(network.layers[1].mean), frozen1_mean), "frozen layer 1 changed"
    assert np.allclose(np.asarray(network.layers[2].mean), frozen2_mean), "frozen layer 2 changed"

    result = {"status": status, "epochs": epoch}
    if status != "NON_FINITE":
        exact = exact_posterior_depth(data.train_inputs, data.train_targets, data.W2, data.W3,
                                        protocol.h1, protocol.h2, protocol.b, protocol.prior_std)
        mean = np.asarray(network.layers[0].mean, dtype=np.float64)
        weight_variance = np.asarray(network.layers[0].weight_variance(), dtype=np.float64)
        relative_mean_error = float(np.linalg.norm(mean - exact["mean"]) / max(np.linalg.norm(exact["mean"]), 1e-300))
        relative_variance_error = float(np.mean(np.abs(weight_variance - exact["diagonal_covariance"])) /
                                         max(np.mean(np.abs(exact["diagonal_covariance"])), 1e-300))
        covered = np.abs(mean - exact["mean"]) <= 1.96 * np.sqrt(weight_variance)
        result.update(
            weight_variance_ratio=float(weight_variance.mean() / exact["diagonal_covariance"].mean()),
            relative_mean_error=relative_mean_error, relative_variance_error=relative_variance_error,
            coverage_95=float(covered.mean()), mean_weight_variance=float(weight_variance.mean()),
            mean_exact_diagonal_covariance=float(exact["diagonal_covariance"].mean()),
        )
        if latents is not None:
            batch0 = batches[0]
            predictive0 = moment_forward(network.layers[0], batch0.inputs, jnp.zeros_like(batch0.inputs))
            feature1_mean, feature1_variance = latents.means[0], latents.variances[0]
            predictive1 = moment_forward(network.layers[1], feature1_mean, feature1_variance)
            v_z1 = float(jnp.mean(latents.variances[0]))
            v_p1 = float(jnp.mean(predictive0.variance))
            v_z2 = float(jnp.mean(latents.variances[1]))
            v_p2 = float(jnp.mean(predictive1.variance))
            result.update(v_z1=v_z1, v_p1=v_p1, kappa1=v_z1 / v_p1, v_z2=v_z2, v_p2=v_p2, kappa2=v_z2 / v_p2)
    return result


def run_reference_cell(seeds=(0, 1, 2), max_epochs: int = 4000) -> Mapping[str, Any]:
    rows = []
    for seed in seeds:
        protocol = replace(DepthProtocol(), max_epochs=max_epochs,
                            data_seed=seed, network_seed=1000 + seed, training_seed=2000 + seed)
        data = make_dataset(protocol)
        row = {"seed": seed, **train_cell(protocol, data)}
        rows.append(row)
        _LOG.info("seed=%d status=%s epochs=%d ratio=%s coverage=%s kappa1=%s kappa2=%s",
                   seed, row["status"], row["epochs"], row.get("weight_variance_ratio"),
                   row.get("coverage_95"), row.get("kappa1"), row.get("kappa2"))
    return {"rows": rows}


def run_n_sweep(n_values=(124, 252, 500, 1000, 2000, 4000), seeds=(0, 1, 2)) -> Mapping[str, Any]:
    rows = []
    for n in n_values:
        for seed in seeds:
            protocol = replace(DepthProtocol(), training_samples=n, batch_size=n // 4,
                                data_seed=seed, network_seed=1000 + seed, training_seed=2000 + seed)
            data = make_dataset(protocol)
            row = {"n": n, "seed": seed, **train_cell(protocol, data)}
            rows.append(row)
            _LOG.info("N=%d seed=%d status=%s epochs=%d ratio=%s", n, seed, row["status"], row["epochs"],
                       row.get("weight_variance_ratio"))
    converged = [r for r in rows if r["status"] == "COMPLETE"]
    fit = None
    if len({r["n"] for r in converged}) >= 2:
        result = linregress(np.log([r["n"] for r in converged]), np.log([r["mean_weight_variance"] for r in converged]))
        fit = {"slope": float(result.slope), "se": float(result.stderr), "r2": float(result.rvalue ** 2)}
        _LOG.info("T4 N-slope: %.4f +- %.4f (R^2=%.4f)", fit["slope"], fit["se"], fit["r2"])
    return {"rows": rows, "fit": fit}


def run() -> Mapping[str, Any]:
    _LOG.info("=== T4 depth: reference cell, 3 seeds ===")
    reference = run_reference_cell()
    _LOG.info("=== T4 depth: N sweep ===")
    n_sweep = run_n_sweep()
    return {"reference_cell": reference, "n_sweep": n_sweep}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
