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
from bpcn.utils.safe_math import clamp_weight_log_variance
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments.diagnostic_p4c_hybrid import _train_hybrid
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
_LAMBDA_D = 1e-3
_RESIDUAL_EMA_RATE = 0.1
_N_VALUES = (124, 252, 500, 1000, 2000, 4000)
_SEEDS = (0, 1, 2)
OUTPUT_PATH = Path("runs/diagnostics/p5d_additive_delta/results.json")


# ---------------------------------------------------------------------------
# Item 1: confirm the residual-contamination hypothesis
# ---------------------------------------------------------------------------

def run_item1_contamination_check() -> Mapping[str, Any]:
    protocol = lg._Protocol()
    results = {}
    for v0 in (0.01, 0.005):
        base_config = lg._build_bpcn_config(amb._SPEC, protocol)
        config = replace(base_config, update=replace(
            base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
        ))
        target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
        data = amb._make_dataset(protocol, 0, False, 0.01)
        batches = lg._batches(data, target_variance, protocol)
        network, status, epochs, delta_log, rho = _train_hybrid(
            config, amb._SPEC, batches, protocol, learnable_residual=True, v0=v0,
        )
        learned_residual = float(jnp.exp(rho).mean())
        results[f"v0={v0}"] = {"status": status, "epochs": epochs, "learned_residual_mean": learned_residual}
        _LOG.info("reference cell, v0=%.4g -> status=%s learned_residual=%.6g", v0, status, learned_residual)

    moved_with_v0 = abs(results["v0=0.01"]["learned_residual_mean"] - results["v0=0.005"]["learned_residual_mean"]) > 0.001
    _LOG.info("Residual moved with v0: %s (0.01->%.5g, 0.005->%.5g)", moved_with_v0,
              results["v0=0.01"]["learned_residual_mean"], results["v0=0.005"]["learned_residual_mean"])

    _LOG.info("=== learned residual per N (P5c-style gradient rho, N sweep) ===")
    per_n = []
    base = lg._Protocol()
    for n in _N_VALUES:
        protocol_n = replace(base, training_samples=n, batch_size=n // 4)
        base_config = lg._build_bpcn_config(dtl._SPEC, protocol_n)
        config = replace(base_config, update=replace(
            base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
        ))
        target_variance = lg._resolve_target_variance(dtl._SPEC, protocol_n)
        data = lg._make_dataset(dtl._SPEC, protocol_n)
        batches = lg._batches(data, target_variance, protocol_n)
        network, status, epochs, delta_log, rho = _train_hybrid(
            config, dtl._SPEC, batches, protocol_n, learnable_residual=True,
        )
        learned_residual = float(jnp.exp(rho).mean())
        per_n.append({"n": n, "status": status, "learned_residual_mean": learned_residual})
        _LOG.info("N=%-5d status=%-13s learned_residual=%.6g", n, status, learned_residual)

    return {"v0_check": results, "moved_with_v0": moved_with_v0, "residual_per_n": per_n}


# ---------------------------------------------------------------------------
# Items 2+3: method-of-moments residual + additive delta
# ---------------------------------------------------------------------------

def _make_mom_additive_batch_step(e_step_fn, config, protocol, eta_d: float, lambda_d: float,
                                   residual_mode: str = "moments", residual_lr: float = 5e-2):
    """residual_mode='moments' is item 2 (verification FAILED on clean data --
    see FINAL_WEEK.md P5d item 2: it tracks the mean's own convergence
    transient, not the steady-state residual, and collapses toward the floor).
    residual_mode='gradient' falls back to the P4c/P5c gradient-based update
    (known to be v0-contaminated per item 1, but at least functional) so item
    3 (additive delta) can still be evaluated on its own, isolated from
    item 2's separate failure.
    """
    if residual_mode not in ("moments", "gradient"):
        raise ValueError(f"residual_mode must be 'moments' or 'gradient', got {residual_mode!r}")
    update_steps = config.update.steps
    prior_scale = 1.0 / float(protocol.training_samples)
    mean_lr = config.update.hidden_mean_learning_rate
    weight_kl_scale = config.update.hidden_weight_kl_scale
    mean_kl_scale = config.update.hidden_mean_kl_scale

    @jax.jit
    def batch_step(network, Lambda, delta, residual_ema, inputs, target_mean, target_variance, class_indices, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=class_indices)
        layer = network.layers[0]

        total_variance = 1.0 / Lambda + delta
        effective_layer = layer._replace(
            log_variance=clamp_weight_log_variance(jnp.log(total_variance)),
            residual_variance=residual_ema,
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
        mean_error = matching.mean_error  # e_bi = m_z - m_p (gaussian_kl's target_mean IS m_z here)

        # Lambda ledger: P4b downstream noise, using the current residual EMA.
        downstream = moment_forward(network.layers[-1], m_z, jnp.zeros_like(m_z)).variance
        noise = residual_ema + downstream
        increment = jnp.einsum("bi,bj->ij", 1.0 / noise, input_second_moment)
        Lambda_new = Lambda + increment

        # Additive delta (item 3): fixed-size step from the covariance signal,
        # independent of delta's current value -- can start growing from 0.
        excess = jnp.maximum(0.0, variance_residual)
        a = 0.5 * excess / (predictive_variance ** 2)
        a_centered = a - a.mean(axis=0, keepdims=True)
        h_centered = input_second_moment - input_second_moment.mean(axis=0, keepdims=True)
        cov = jnp.einsum("bi,bj->ij", a_centered, h_centered)
        delta_new = jnp.maximum(
            0.0, delta + eta_d * data_scale * jnp.maximum(0.0, cov) - lambda_d * delta
        )

        if residual_mode == "moments":
            # Method-of-moments residual (item 2): no v_z anywhere, so the soft
            # penalty's v0 cannot leak into this estimate. VERIFICATION FAILED
            # on clean data (see FINAL_WEEK.md) -- kept here only for
            # completeness/reproducibility, not used in the full runs below.
            epistemic = predictive_variance - residual_ema[None, :]
            residual_estimate = jnp.maximum(
                1e-4, jnp.mean(mean_error ** 2, axis=0) - jnp.mean(epistemic, axis=0)
            )
            residual_ema_new = _RESIDUAL_EMA_RATE * residual_estimate + (1.0 - _RESIDUAL_EMA_RATE) * residual_ema
        else:
            # Fallback: P4c/P5c gradient-based update (v0-contaminated per item 1,
            # but functional) so item 3 can be isolated and tested on its own.
            g_rho = data_scale * residual_ema * jnp.sum(0.5 * variance_residual / (predictive_variance ** 2), axis=0)
            rho_candidate = jnp.log(residual_ema) + residual_lr * g_rho
            residual_ema_new = jnp.clip(jnp.exp(rho_candidate), 1e-4, 1e2)

        total_variance_new = 1.0 / Lambda_new + delta_new
        new_layer = layer._replace(
            mean=mean,
            log_variance=clamp_weight_log_variance(jnp.log(total_variance_new)),
            residual_variance=residual_ema_new,
        )
        new_network = network._replace(layers=(new_layer,) + network.layers[1:])
        return new_network, Lambda_new, delta_new, residual_ema_new

    return batch_step


def _train_mom_additive(config, spec, batches, protocol, eta_d: float, lambda_d: float = _LAMBDA_D,
                         residual_mode: str = "moments"):
    e_step_fn = make_estep(_BETA, closed_form=True)
    network, frozen_index = lg._build_network(config, spec, protocol)
    frozen_mean = np.asarray(network.layers[frozen_index].mean).copy()
    frozen_logvar = np.asarray(network.layers[frozen_index].log_variance).copy()
    learned = lg._learned_index(spec.stage)
    batch_step = _make_mom_additive_batch_step(e_step_fn, config, protocol, eta_d, lambda_d, residual_mode=residual_mode)

    layer0 = network.layers[learned]
    alpha2_log = math.log(protocol.prior_std ** 2)
    Lambda = jnp.full_like(layer0.log_variance, math.exp(-alpha2_log))
    delta = jnp.zeros_like(layer0.log_variance)
    residual_ema = layer0.residual_variance

    key = jax.random.PRNGKey(protocol.training_seed)
    stable = 0
    for epoch in range(1, protocol.max_epochs + 1):
        Lambda = jnp.full_like(Lambda, math.exp(-alpha2_log))
        old_mean = np.asarray(network.layers[learned].mean, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network, Lambda, delta, residual_ema = batch_step(
                network, Lambda, delta, residual_ema,
                batch.inputs, batch.targets.mean, batch.targets.variance, batch.targets.class_indices, batch_key,
            )
        mean = np.asarray(network.layers[learned].mean, dtype=np.float64)
        logvar = np.asarray(network.layers[learned].log_variance, dtype=np.float64)
        if not (np.isfinite(mean).all() and np.isfinite(logvar).all()):
            return network, "NON_FINITE", epoch, delta, residual_ema
        delta_change = float(np.abs(mean - old_mean).max())
        stable = stable + 1 if delta_change < protocol.convergence_tolerance else 0
        if stable >= protocol.convergence_patience:
            break
    lg._assert_frozen_layer_unchanged(network, frozen_index, frozen_mean, frozen_logvar)
    status = "COMPLETE" if stable >= protocol.convergence_patience else "NOT_CONVERGED"
    return network, status, epoch, delta, residual_ema


# ---------------------------------------------------------------------------
# eta_d sweep (reference cell + ambiguous seed 0)
# ---------------------------------------------------------------------------

def run_eta_d_sweep(candidates=(1e-3, 1e-2, 1e-1), residual_mode: str = "gradient") -> Mapping[str, Any]:
    protocol_ref = lg._Protocol()
    protocol_amb = replace(lg._Protocol(), max_epochs=6000)
    results = []
    for eta_d in candidates:
        # reference cell (clean): delta should stay ~0.
        base_config = lg._build_bpcn_config(amb._SPEC, protocol_ref)
        config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
        data = amb._make_dataset(protocol_ref, 0, False, 0.01)
        target_variance = lg._resolve_target_variance(amb._SPEC, protocol_ref)
        batches = lg._batches(data, target_variance, protocol_ref)
        network, status, epochs, delta, residual_ema = _train_mom_additive(config, amb._SPEC, batches, protocol_ref, eta_d, residual_mode=residual_mode)
        covariance = lg._noise_covariance(amb._SPEC, data.true_weight, protocol_ref)
        exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol_ref.prior_std)
        ref_ratio = float(network.layers[0].weight_variance().mean()) / float(exact.diagonal_covariance.mean())
        ref_delta = float(delta.mean())
        ref_residual = float(residual_ema.mean())

        # ambiguous, seed 0: delta should grow clearly.
        base_config2 = lg._build_bpcn_config(amb._SPEC, protocol_amb)
        config2 = replace(base_config2, update=replace(base_config2.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
        data2 = amb._make_dataset(protocol_amb, 0, True, 0.01)
        target_variance2 = lg._resolve_target_variance(amb._SPEC, protocol_amb)
        batches2 = lg._batches(data2, target_variance2, protocol_amb)
        network2, status2, epochs2, delta2, residual_ema2 = _train_mom_additive(config2, amb._SPEC, batches2, protocol_amb, eta_d, residual_mode=residual_mode)
        amb_delta = float(delta2.mean())
        amb_residual = float(residual_ema2.mean())
        amb_weight_var = float(network2.layers[0].weight_variance().mean())

        row = {
            "eta_d": eta_d,
            "reference_cell": {"status": status, "epochs": epochs, "ratio": ref_ratio, "delta_mean": ref_delta, "residual_mean": ref_residual},
            "ambiguous_seed0": {"status": status2, "epochs": epochs2, "delta_mean": amb_delta, "residual_mean": amb_residual, "weight_variance": amb_weight_var},
        }
        results.append(row)
        _LOG.info(
            "eta_d=%.4g | ref: status=%s ratio=%.4f delta=%.4g residual=%.4g | amb: status=%s delta=%.4g residual=%.4g weight_var=%.4g",
            eta_d, status, ref_ratio, ref_delta, ref_residual, status2, amb_delta, amb_residual, amb_weight_var,
        )
    return {"candidates": results}


# ---------------------------------------------------------------------------
# Full runs (a) 12-cell, (b) N-sweep, (c) ambiguous benchmark -- chosen eta_d
# ---------------------------------------------------------------------------

def run_twelve_cell(eta_d: float, residual_mode: str = "gradient") -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=6000)
    cells = {}
    per_cell = []
    for case in lg._CASES:
        for output_variance in protocol.output_residual_variances:
            for target_mode in lg._TARGET_VARIANCE_MODES:
                spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                base_config = lg._build_bpcn_config(spec, protocol)
                config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
                data = lg._make_dataset(spec, protocol)
                target_variance = lg._resolve_target_variance(spec, protocol)
                batches = lg._batches(data, target_variance, protocol)
                network, status, epochs, delta, residual_ema = _train_mom_additive(config, spec, batches, protocol, eta_d, residual_mode=residual_mode)
                covariance = lg._noise_covariance(spec, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = None if status == "NON_FINITE" else lg._cell_metrics(network, spec, exact, data, protocol)
                mean_delta = float(delta.mean())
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
                    "mean_delta": mean_delta, "mean_residual": float(residual_ema.mean()),
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d ratio=%s mean_delta=%.3g residual=%.4g",
                    spec.cell_id, status, epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                    mean_delta, float(residual_ema.mean()),
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    _LOG.info("P5d 12-cell classification: %s -- %s", classification["status"], classification["summary"])
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


def run_n_sweep(eta_d: float, residual_mode: str = "gradient") -> Mapping[str, Any]:
    base = replace(lg._Protocol(), max_epochs=6000)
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
            config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
            target_variance = lg._resolve_target_variance(dtl._SPEC, protocol)
            data = lg._make_dataset(dtl._SPEC, protocol)
            batches = lg._batches(data, target_variance, protocol)
            network, status, epochs, delta, residual_ema = _train_mom_additive(config, dtl._SPEC, batches, protocol, eta_d, residual_mode=residual_mode)
            row = {"n": n, "seed": seed, "status": status, "epochs": epochs}
            if status != "NON_FINITE":
                covariance = lg._noise_covariance(dtl._SPEC, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = lg._cell_metrics(network, dtl._SPEC, exact, data, protocol)
                weight_variance = float(network.layers[0].weight_variance().mean())
                row.update(
                    weight_variance=weight_variance,
                    weight_variance_ratio=metrics.weight_variance_ratio,
                    mean_delta=float(delta.mean()),
                    mean_residual=float(residual_ema.mean()),
                )
            rows.append(row)
            _LOG.info(
                "N=%-5d seed=%d status=%-13s epochs=%4d ratio=%s mean_delta=%s residual=%s",
                n, seed, status, epochs,
                f"{row.get('weight_variance_ratio'):.4g}" if "weight_variance_ratio" in row else "n/a",
                f"{row.get('mean_delta'):.3g}" if "mean_delta" in row else "n/a",
                f"{row.get('mean_residual'):.4g}" if "mean_residual" in row else "n/a",
            )

    converged = [r for r in rows if r["status"] == "COMPLETE"]
    slope_fit = None
    if len({r["n"] for r in converged}) >= 2:
        fit = linregress(np.log([r["n"] for r in converged]), np.log([r["weight_variance"] for r in converged]))
        slope_fit = {"slope": float(fit.slope), "stderr": float(fit.stderr), "r_squared": float(fit.rvalue ** 2)}
        _LOG.info("P5d N-sweep full-range log-log slope=%.4f (SE=%.4f); target [-1.15,-0.85]", fit.slope, fit.stderr)
    return {"rows": rows, "slope_fit": slope_fit}


def _run_ambiguous_condition(protocol, seed_offset, ambiguous, hidden_variance, eta_d, residual_mode: str = "gradient"):
    base_config = lg._build_bpcn_config(amb._SPEC, protocol)
    config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    batches = lg._batches(data, target_variance, protocol)
    network, status, epochs, delta, residual_ema = _train_mom_additive(config, amb._SPEC, batches, protocol, eta_d, residual_mode=residual_mode)
    row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
    if status != "NON_FINITE":
        row.update(amb._measure(network, config, protocol, batches))
        row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
        row["mean_delta"] = float(delta.mean())
        row["mean_residual"] = float(residual_ema.mean())
    return row, network, config, batches


def run_ambiguous_benchmark(eta_d: float, calibration_candidates=(0.01, 1.0, 3.0, 6.0, 9.0, 12.0, 16.0),
                             residual_mode: str = "gradient") -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=6000)
    ambiguous_row, _, _, _ = _run_ambiguous_condition(protocol, 0, True, 0.01, eta_d, residual_mode=residual_mode)
    target_e2 = ambiguous_row.get("e_mean_sq")
    _LOG.info("P5d ambiguous e_mean_sq (seed 0, target) = %s", target_e2)

    attempts = []
    for candidate in calibration_candidates:
        row, _, _, _ = _run_ambiguous_condition(protocol, 0, False, candidate, eta_d, residual_mode=residual_mode)
        attempts.append({"hidden_variance": candidate, **row})
        _LOG.info("  calib hv=%.4g -> status=%s e2=%s", candidate, row["status"],
                   f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a")
    valid = [a for a in attempts if a.get("status") == "COMPLETE" and "e_mean_sq" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq"] - target_e2)) if valid else None
    matched_variance = best["hidden_variance"] if best else 0.01
    achieved_ratio = (best["e_mean_sq"] / target_e2) if best else None
    within_tolerance = abs(achieved_ratio - 1.0) <= 0.10 if achieved_ratio else False
    _LOG.info("P5d chosen hidden_variance=%.4g e2_ratio_to_target=%s within_10pct=%s",
               matched_variance, f"{achieved_ratio:.4f}" if achieved_ratio else "n/a", within_tolerance)

    trials = []
    for seed in _SEEDS:
        trial = {"seed": seed, "conditions": {}}
        for name, ambiguous_flag, hidden_variance in (
            ("clean", False, 0.01),
            ("noise_matched_clean", False, matched_variance),
            ("ambiguous", True, 0.01),
        ):
            row, network, config, batches = _run_ambiguous_condition(protocol, seed, ambiguous_flag, hidden_variance, eta_d, residual_mode=residual_mode)
            if row["status"] == "COMPLETE":
                e_step_fn = make_estep(_BETA, closed_form=True)
                distribution = aed._per_unit_error_distribution(network, config, protocol, batches, e_step_fn)
                row["kurtosis_mean_over_units"] = distribution["kurtosis_mean_over_units"]
                layer = network.layers[0]
                squared_residuals = []
                energies = []
                for batch in batches:
                    key = jax.random.PRNGKey(protocol.training_seed)
                    latents = e_step_fn(network, batch.inputs, batch.targets, config, key)
                    m_z = latents.means[0]
                    predictive = moment_forward(layer, batch.inputs, jnp.zeros_like(batch.inputs))
                    mean_error = m_z - predictive.mean
                    energy = (batch.inputs ** 2).sum(axis=-1)
                    squared_residuals.append(np.asarray(mean_error) ** 2)
                    energies.append(np.asarray(energy))
                squared_residuals = np.concatenate(squared_residuals, axis=0)
                energies = np.concatenate(energies, axis=0)
                energies_b = np.repeat(energies[:, None], squared_residuals.shape[1], axis=1)
                row["correlation_squared_residual_vs_input_energy"] = float(
                    np.corrcoef(squared_residuals.reshape(-1), energies_b.reshape(-1))[0, 1]
                )
            trial["conditions"][name] = row
            _LOG.info(
                "seed=%d %-20s status=%-13s weight_var=%s residual=%s delta=%s corr=%s",
                seed, name, row["status"],
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('mean_residual'):.5g}" if "mean_residual" in row else "n/a",
                f"{row.get('mean_delta'):.5g}" if "mean_delta" in row else "n/a",
                f"{row.get('correlation_squared_residual_vs_input_energy'):.4f}" if "correlation_squared_residual_vs_input_energy" in row else "n/a",
            )
        if all(trial["conditions"][c]["status"] == "COMPLETE" for c in ("ambiguous", "noise_matched_clean")):
            trial["ambiguous_over_noise_matched_ratio"] = (
                trial["conditions"]["ambiguous"]["weight_variance"] / trial["conditions"]["noise_matched_clean"]["weight_variance"]
            )
            trial["ambiguous_sigma2_over_mean_true_w2"] = (
                trial["conditions"]["ambiguous"]["weight_variance"] / trial["conditions"]["ambiguous"]["mean_true_weight_sq"]
            )
        trials.append(trial)

    ratios = [t["ambiguous_over_noise_matched_ratio"] for t in trials if "ambiguous_over_noise_matched_ratio" in t]
    sigma2_over_true = [t["ambiguous_sigma2_over_mean_true_w2"] for t in trials if "ambiguous_sigma2_over_mean_true_w2" in t]
    _LOG.info(
        "P5d ambiguous benchmark HEADLINE: mean ratio(amb/nmc)=%s amb_sigma2/mean(W_true^2)=%s",
        f"{np.mean(ratios):.4f}" if ratios else "n/a",
        f"{np.mean(sigma2_over_true):.4f}" if sigma2_over_true else "n/a",
    )
    return {
        "eta_d": eta_d,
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
    _LOG.info("=== P5d item 1: residual contamination check ===")
    item1 = run_item1_contamination_check()
    _LOG.info("=== P5d eta_d sweep ===")
    sweep = run_eta_d_sweep()
    return {"item1_contamination_check": item1, "eta_d_sweep": sweep}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
