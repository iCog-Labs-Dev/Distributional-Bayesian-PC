from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import linregress

import experiments.diagnostic_ambiguous_error_distribution as aed
import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from bpcn.data.types import Targets
from bpcn.models.moments import moment_forward
from bpcn.training.gradients import compute_layer_gradients
from bpcn.utils.safe_math import MIN_WEIGHT_LOG_VARIANCE, clamp_weight_log_variance
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
_N_VALUES = (124, 252, 500, 1000, 2000, 4000)
_SEEDS = (0, 1, 2)
OUTPUT_PATH = Path("runs/diagnostics/p4c_hybrid/results.json")


def _make_hybrid_batch_step(e_step_fn, config, protocol, learnable_residual: bool, residual_lr: float):
    update_steps = config.update.steps
    prior_scale = 1.0 / float(protocol.training_samples)
    mean_lr = config.update.hidden_mean_learning_rate
    logvar_lr = config.update.hidden_log_variance_learning_rate
    weight_kl_scale = config.update.hidden_weight_kl_scale
    mean_kl_scale = config.update.hidden_mean_kl_scale

    @jax.jit
    def batch_step(network, Lambda, delta_log, rho, inputs, target_mean, target_variance, class_indices, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=class_indices)
        layer = network.layers[0]

        delta = jnp.exp(delta_log)
        residual_variance = jnp.exp(rho) if learnable_residual else layer.residual_variance
        total_variance = 1.0 / Lambda + delta
        effective_layer = layer._replace(
            log_variance=clamp_weight_log_variance(jnp.log(total_variance)),
            residual_variance=residual_variance,
        )
        effective_network = network._replace(layers=(effective_layer,) + network.layers[1:])

        latents = e_step_fn(effective_network, inputs, targets, config, key)
        m_z, v_z = latents.means[0], latents.variances[0]

        mean = effective_layer.mean
        for _ in range(update_steps):
            grad = compute_layer_gradients(
                effective_layer._replace(mean=mean), inputs, jnp.zeros_like(inputs), m_z, v_z,
                data_scale=data_scale, prior_scale=prior_scale,
                weight_kl_scale=weight_kl_scale, mean_kl_scale=mean_kl_scale,
            )
            mean = mean + mean_lr * grad.mean_gradient
        final_layer = effective_layer._replace(mean=mean)

        matching = compute_layer_gradients(
            final_layer, inputs, jnp.zeros_like(inputs), m_z, v_z,
            data_scale=data_scale, prior_scale=prior_scale,
            weight_kl_scale=weight_kl_scale, mean_kl_scale=mean_kl_scale,
        )
        variance_residual = matching.variance_residual
        input_second_moment = matching.input_second_moment
        predictive_variance = matching.predictive.variance
        inverse_variance_sq = 1.0 / (predictive_variance ** 2)

        # Lambda ledger: P4b downstream noise (output layer's own predictive
        # variance at the E-step mean, zero input variance), using the *current*
        # (possibly learned) residual_variance.
        downstream = moment_forward(network.layers[-1], m_z, jnp.zeros_like(m_z)).variance
        noise = residual_variance + downstream
        increment = jnp.einsum("bi,bj->ij", 1.0 / noise, input_second_moment)
        Lambda_new = Lambda + increment

        excess = jnp.maximum(0.0, variance_residual)
        delta_data_gradient = data_scale * delta * jnp.einsum(
            "bi,bj->ij", 0.5 * excess * inverse_variance_sq, input_second_moment
        )
        delta_log_new = clamp_weight_log_variance(delta_log + logvar_lr * delta_data_gradient)

        if learnable_residual:
            g_rho = data_scale * residual_variance * jnp.sum(0.5 * variance_residual * inverse_variance_sq, axis=0)
            rho_candidate = rho + residual_lr * g_rho
            residual_variance_new = jnp.clip(jnp.exp(rho_candidate), 1e-4, 1e2)
            rho_new = jnp.log(residual_variance_new)
        else:
            residual_variance_new = residual_variance
            rho_new = rho

        total_variance_new = 1.0 / Lambda_new + jnp.exp(delta_log_new)
        new_layer = layer._replace(
            mean=mean,
            log_variance=clamp_weight_log_variance(jnp.log(total_variance_new)),
            residual_variance=residual_variance_new,
        )
        new_network = network._replace(layers=(new_layer,) + network.layers[1:])
        return new_network, Lambda_new, delta_log_new, rho_new

    return batch_step


def _train_hybrid(config, spec, batches, protocol, *, learnable_residual: bool = False, residual_lr: float = 5e-2, v0: float = None):
    e_step_fn = make_estep(_BETA, closed_form=True, **({} if v0 is None else {"v0": v0}))
    network, frozen_index = lg._build_network(config, spec, protocol)
    frozen_mean = np.asarray(network.layers[frozen_index].mean).copy()
    frozen_logvar = np.asarray(network.layers[frozen_index].log_variance).copy()
    learned = lg._learned_index(spec.stage)
    batch_step = _make_hybrid_batch_step(e_step_fn, config, protocol, learnable_residual, residual_lr)

    layer0 = network.layers[learned]
    alpha2_log = math.log(protocol.prior_std ** 2)
    Lambda = jnp.full_like(layer0.log_variance, math.exp(-alpha2_log))
    delta_log = jnp.full_like(layer0.log_variance, MIN_WEIGHT_LOG_VARIANCE)
    rho = jnp.log(layer0.residual_variance)

    key = jax.random.PRNGKey(protocol.training_seed)
    stable = 0
    for epoch in range(1, protocol.max_epochs + 1):
        reset_logvar = jnp.full_like(network.layers[learned].log_variance, alpha2_log)
        network = network._replace(
            layers=(network.layers[learned]._replace(log_variance=reset_logvar),) + network.layers[1:]
        )
        Lambda = jnp.full_like(Lambda, math.exp(-alpha2_log))
        old_mean = np.asarray(network.layers[learned].mean, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, Lambda, delta_log, rho = batch_step(
                network, Lambda, delta_log, rho,
                batch.inputs, batch.targets.mean, batch.targets.variance, batch.targets.class_indices, batch_key,
            )
        mean = np.asarray(network.layers[learned].mean, dtype=np.float64)
        logvar = np.asarray(network.layers[learned].log_variance, dtype=np.float64)
        if not (np.isfinite(mean).all() and np.isfinite(logvar).all()):
            return network, "NON_FINITE", epoch, delta_log, rho
        delta_change = float(np.abs(mean - old_mean).max())
        stable = stable + 1 if delta_change < protocol.convergence_tolerance else 0
        if stable >= protocol.convergence_patience:
            break
    lg._assert_frozen_layer_unchanged(network, frozen_index, frozen_mean, frozen_logvar)
    status = "COMPLETE" if stable >= protocol.convergence_patience else "NOT_CONVERGED"
    return network, status, epoch, delta_log, rho


def run_twelve_cell() -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=4000)
    cells = {}
    per_cell = []
    for case in lg._CASES:
        for output_variance in protocol.output_residual_variances:
            for target_mode in lg._TARGET_VARIANCE_MODES:
                spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                base_config = lg._build_bpcn_config(spec, protocol)
                config = replace(base_config, update=replace(
                    base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
                ))
                data = lg._make_dataset(spec, protocol)
                target_variance = lg._resolve_target_variance(spec, protocol)
                batches = lg._batches(data, target_variance, protocol)
                network, status, epochs, delta_log, rho = _train_hybrid(config, spec, batches, protocol)
                covariance = lg._noise_covariance(spec, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = None if status == "NON_FINITE" else lg._cell_metrics(network, spec, exact, data, protocol)
                mean_delta = float(np.asarray(jnp.exp(delta_log)).mean())
                result = lg.CellResult(
                    spec=spec, status=status, converged=status == "COMPLETE", epochs=epochs,
                    final_mean_delta=None, final_log_variance_delta=None,
                    target_variance=target_variance,
                    hidden_residual_variance=lg._hidden_residual_variance(spec.stage, protocol),
                    noise_diagonal_mean=float(np.diag(covariance).mean()),
                    noise_off_diagonal_max=float(np.abs(covariance - np.diag(np.diag(covariance))).max()),
                    metrics=metrics, stationarity=None, history_tail=(),
                )
                cells[spec.cell_id] = result
                per_cell.append({
                    "cell_id": spec.cell_id, "status": status, "epochs": epochs,
                    "relative_mean_error": metrics.relative_mean_error if metrics else None,
                    "relative_variance_error": metrics.relative_variance_error if metrics else None,
                    "coverage_95": metrics.coverage_95 if metrics else None,
                    "weight_variance_ratio": metrics.weight_variance_ratio if metrics else None,
                    "mean_delta": mean_delta,
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d ratio=%s mean_delta=%.3g",
                    spec.cell_id, status, epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                    mean_delta,
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    _LOG.info("P4c 12-cell classification: %s -- %s", classification["status"], classification["summary"])
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


def run_n_sweep() -> Mapping[str, Any]:
    base = lg._Protocol()
    rows = []
    for n in _N_VALUES:
        for seed in _SEEDS:
            protocol = replace(
                base, training_samples=n, batch_size=n // 4,
                data_seed=base.data_seed + seed,
                network_seed=base.network_seed + seed,
                training_seed=base.training_seed + seed,
            )
            base_config = lg._build_bpcn_config(dtl._SPEC, protocol)
            config = replace(base_config, update=replace(
                base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
            ))
            target_variance = lg._resolve_target_variance(dtl._SPEC, protocol)
            data = lg._make_dataset(dtl._SPEC, protocol)
            batches = lg._batches(data, target_variance, protocol)
            network, status, epochs, delta_log, rho = _train_hybrid(config, dtl._SPEC, batches, protocol)
            row = {"n": n, "seed": seed, "status": status, "epochs": epochs}
            if status != "NON_FINITE":
                covariance = lg._noise_covariance(dtl._SPEC, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = lg._cell_metrics(network, dtl._SPEC, exact, data, protocol)
                weight_variance = float(network.layers[0].weight_variance().mean())
                row.update(
                    weight_variance=weight_variance,
                    weight_variance_ratio=metrics.weight_variance_ratio,
                    mean_delta=float(np.asarray(jnp.exp(delta_log)).mean()),
                )
            rows.append(row)
            _LOG.info(
                "N=%-5d seed=%d status=%-13s epochs=%4d ratio=%s",
                n, seed, status, epochs,
                f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a",
            )

    converged = [r for r in rows if r["status"] == "COMPLETE"]
    slope_fit = None
    if len({r["n"] for r in converged}) >= 2:
        fit = linregress(np.log([r["n"] for r in converged]), np.log([r["weight_variance"] for r in converged]))
        slope_fit = {"slope": float(fit.slope), "stderr": float(fit.stderr), "r_squared": float(fit.rvalue ** 2)}
        _LOG.info("P4c N-sweep log-log slope=%.4f (SE=%.4f); target [-1.15,-0.85]", fit.slope, fit.stderr)
    return {"rows": rows, "slope_fit": slope_fit}


def _run_ambiguous_condition(protocol, seed_offset, ambiguous, hidden_variance, learnable_residual):
    base_config = lg._build_bpcn_config(amb._SPEC, protocol)
    config = replace(base_config, update=replace(
        base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
    ))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    batches = lg._batches(data, target_variance, protocol)
    network, status, epochs, delta_log, rho = _train_hybrid(
        config, amb._SPEC, batches, protocol, learnable_residual=learnable_residual,
    )
    row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
    if status != "NON_FINITE":
        row.update(amb._measure(network, config, protocol, batches))
        row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
        row["mean_delta"] = float(np.asarray(jnp.exp(delta_log)).mean())
        row["learned_residual_variance_mean"] = float(np.asarray(jnp.exp(rho)).mean())
    return row, network, config, batches


def run_ambiguous_benchmark(learnable_residual: bool, calibration_candidates=(0.01, 1.0, 3.0, 6.0, 9.0, 12.0, 16.0)) -> Mapping[str, Any]:
    # the no-learnable-residual excess-widening channel converges slowly for the
    # ambiguous (sign-flip) condition (observed ~2866 epochs in a smoke test,
    # against the default protocol's 2000) -- use a larger budget throughout.
    protocol = replace(lg._Protocol(), max_epochs=6000)
    ambiguous_row, _, _, _ = _run_ambiguous_condition(protocol, 0, True, 0.01, learnable_residual)
    target_e2 = ambiguous_row.get("e_mean_sq")
    _LOG.info("P4c ambiguous e_mean_sq (seed 0, target) = %s", target_e2)

    attempts = []
    for candidate in calibration_candidates:
        row, _, _, _ = _run_ambiguous_condition(protocol, 0, False, candidate, learnable_residual)
        attempts.append({"hidden_variance": candidate, **row})
        _LOG.info("  calib hv=%.4g -> status=%s e2=%s", candidate, row["status"],
                   f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a")
    valid = [a for a in attempts if a.get("status") == "COMPLETE" and "e_mean_sq" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq"] - target_e2)) if valid else None
    matched_variance = best["hidden_variance"] if best else 0.01
    achieved_ratio = (best["e_mean_sq"] / target_e2) if best else None
    within_tolerance = abs(achieved_ratio - 1.0) <= 0.10 if achieved_ratio else False
    _LOG.info("P4c chosen hidden_variance=%.4g e2_ratio_to_target=%s within_10pct=%s",
               matched_variance, f"{achieved_ratio:.4f}" if achieved_ratio else "n/a", within_tolerance)

    trials = []
    for seed in _SEEDS:
        trial = {"seed": seed, "conditions": {}}
        for name, ambiguous_flag, hidden_variance in (
            ("clean", False, 0.01),
            ("noise_matched_clean", False, matched_variance),
            ("ambiguous", True, 0.01),
        ):
            row, network, config, batches = _run_ambiguous_condition(protocol, seed, ambiguous_flag, hidden_variance, learnable_residual)
            trial["conditions"][name] = row
            _LOG.info(
                "seed=%d %-20s status=%-13s weight_var=%s e2=%s residual_var=%s",
                seed, name, row["status"],
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a",
                f"{row.get('learned_residual_variance_mean'):.5g}" if "learned_residual_variance_mean" in row else "n/a",
            )
        if all(trial["conditions"][c]["status"] == "COMPLETE" for c in ("ambiguous", "noise_matched_clean")):
            trial["ambiguous_over_noise_matched_ratio"] = (
                trial["conditions"]["ambiguous"]["weight_variance"]
                / trial["conditions"]["noise_matched_clean"]["weight_variance"]
            )
            trial["ambiguous_sigma2_over_mean_true_w2"] = (
                trial["conditions"]["ambiguous"]["weight_variance"]
                / trial["conditions"]["ambiguous"]["mean_true_weight_sq"]
            )
        trials.append(trial)

    ratios = [t["ambiguous_over_noise_matched_ratio"] for t in trials if "ambiguous_over_noise_matched_ratio" in t]
    sigma2_over_true = [t["ambiguous_sigma2_over_mean_true_w2"] for t in trials if "ambiguous_sigma2_over_mean_true_w2" in t]
    _LOG.info(
        "P4c ambiguous benchmark HEADLINE: mean ratio(amb/nmc)=%s amb_sigma2/mean(W_true^2)=%s",
        f"{np.mean(ratios):.4f}" if ratios else "n/a",
        f"{np.mean(sigma2_over_true):.4f}" if sigma2_over_true else "n/a",
    )
    return {
        "learnable_residual": learnable_residual,
        "calibration_target_e2": target_e2,
        "calibration_attempts": attempts,
        "chosen_hidden_variance": matched_variance,
        "achieved_e2_ratio_to_target": achieved_ratio,
        "within_10pct_tolerance": within_tolerance,
        "trials": trials,
        "summary": {
            "mean_ambiguous_over_noise_matched_ratio": float(np.mean(ratios)) if ratios else None,
            "mean_ambiguous_sigma2_over_mean_true_w2": float(np.mean(sigma2_over_true)) if sigma2_over_true else None,
        },
    }


def run() -> Mapping[str, Any]:
    _LOG.info("=== P4c(a): 12-cell grid, max_epochs=4000, learnable_residual=False ===")
    twelve_cell = run_twelve_cell()
    _LOG.info("=== P4c(c): N sweep, learnable_residual=False ===")
    n_sweep = run_n_sweep()
    _LOG.info("=== P4c(b): ambiguous benchmark, learnable_residual=False ===")
    ambiguous_no_residual = run_ambiguous_benchmark(learnable_residual=False)
    _LOG.info("=== P4c(b): ambiguous benchmark, learnable_residual=True ===")
    ambiguous_with_residual = run_ambiguous_benchmark(learnable_residual=True)
    return {
        "twelve_cell": twelve_cell,
        "n_sweep": n_sweep,
        "ambiguous_benchmark_no_learnable_residual": ambiguous_no_residual,
        "ambiguous_benchmark_learnable_residual": ambiguous_with_residual,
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
