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
import experiments.diagnostic_soft_penalty_generalization as dsg
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from bpcn.data.types import Targets
from bpcn.models.moments import moment_forward
from bpcn.training.gradients import compute_layer_gradients
from bpcn.utils.safe_math import clamp_weight_log_variance
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
OUTPUT_PATH = Path("runs/diagnostics/p3_precision_ledger/results.json")


def _make_ledger_batch_step(e_step_fn, config, protocol, noise_variant: str = "latent"):
    update_steps = config.update.steps
    prior_scale = 1.0 / float(protocol.training_samples)
    mean_lr = config.update.hidden_mean_learning_rate
    logvar_lr = config.update.hidden_log_variance_learning_rate
    weight_kl_scale = config.update.hidden_weight_kl_scale
    mean_kl_scale = config.update.hidden_mean_kl_scale
    if noise_variant not in ("latent", "downstream"):
        raise ValueError(f"noise_variant must be 'latent' or 'downstream', got {noise_variant!r}")

    @jax.jit
    def batch_step(network, inputs, target_mean, target_variance, class_indices, key):
        data_scale = 1.0 / float(inputs.shape[0])
        targets = Targets(mean=target_mean, variance=target_variance, class_indices=class_indices)
        latents = e_step_fn(network, inputs, targets, config, key)
        m_z, v_z = latents.means[0], latents.variances[0]

        # Final-week P4b: "downstream" replaces v_z (pinned near v0, not the true
        # output noise -- see FINAL_WEEK.md's P4a) with the output layer's own
        # predictive variance at the E-step mean, zero input variance (so this does
        # not re-include v_z, avoiding circularity): output_residual_variance plus
        # the output layer's weight-uncertainty ("epistemic") term.
        if noise_variant == "downstream":
            downstream = moment_forward(network.layers[-1], m_z, jnp.zeros_like(m_z)).variance
        else:
            downstream = None

        layer = network.layers[0]
        for _ in range(update_steps):
            gradients = compute_layer_gradients(
                layer, inputs, jnp.zeros_like(inputs), m_z, v_z,
                data_scale=data_scale, prior_scale=prior_scale,
                weight_kl_scale=weight_kl_scale, mean_kl_scale=mean_kl_scale,
            )
            layer = layer._replace(mean=layer.mean + mean_lr * gradients.mean_gradient)

        ledger_gradients = compute_layer_gradients(
            layer, inputs, jnp.zeros_like(inputs), m_z, v_z,
            data_scale=data_scale, prior_scale=prior_scale,
            weight_kl_scale=weight_kl_scale, mean_kl_scale=mean_kl_scale,
            precision_ledger=True, precision_ledger_learning_rate=logvar_lr,
            precision_ledger_noise=downstream,
        )
        layer = layer._replace(
            log_variance=clamp_weight_log_variance(layer.log_variance + logvar_lr * ledger_gradients.log_variance_gradient)
        )
        return network._replace(layers=(layer,) + network.layers[1:])

    return batch_step


def _train_ledger(config, spec, batches, protocol, reset_each_epoch: bool, v0: float = None,
                   noise_variant: str = "latent", fixed_residual_variance=None):
    e_step_fn = make_estep(_BETA, closed_form=True, **({} if v0 is None else {"v0": v0}))
    network, frozen_index = lg._build_network(config, spec, protocol)
    if fixed_residual_variance is not None:
        learned_index = lg._learned_index(spec.stage)
        hidden = network.layers[learned_index]
        network = network._replace(layers=(
            hidden._replace(residual_variance=jnp.asarray(fixed_residual_variance)),
        ) + network.layers[1:])
    frozen_mean = np.asarray(network.layers[frozen_index].mean).copy()
    frozen_logvar = np.asarray(network.layers[frozen_index].log_variance).copy()
    learned = lg._learned_index(spec.stage)
    batch_step = _make_ledger_batch_step(e_step_fn, config, protocol, noise_variant=noise_variant)
    alpha2_log = math.log(protocol.prior_std ** 2)
    key = jax.random.PRNGKey(protocol.training_seed)
    stable = 0

    for epoch in range(1, protocol.max_epochs + 1):
        if reset_each_epoch:
            hidden = network.layers[learned]
            reset_logvar = jnp.full_like(hidden.log_variance, alpha2_log)
            network = network._replace(layers=(hidden._replace(log_variance=reset_logvar),) + network.layers[1:])
        old_mean = np.asarray(network.layers[learned].mean, dtype=np.float64).copy()
        old_logvar = np.asarray(network.layers[learned].log_variance, dtype=np.float64).copy()
        for batch in batches:
            key, batch_key = jax.random.split(key)
            network = batch_step(network, batch.inputs, batch.targets.mean, batch.targets.variance,
                                  batch.targets.class_indices, batch_key)
        mean = np.asarray(network.layers[learned].mean, dtype=np.float64)
        logvar = np.asarray(network.layers[learned].log_variance, dtype=np.float64)
        if not (np.isfinite(mean).all() and np.isfinite(logvar).all()):
            return network, "NON_FINITE", epoch
        # when resetting each epoch, log-variance is reset every epoch so its own delta
        # is meaningless as a convergence signal; use the mean delta alone in that case.
        if reset_each_epoch:
            delta = float(np.abs(mean - old_mean).max())
        else:
            delta = max(np.abs(mean - old_mean).max(), np.abs(logvar - old_logvar).max())
        stable = stable + 1 if delta < protocol.convergence_tolerance else 0
        if stable >= protocol.convergence_patience:
            break
    lg._assert_frozen_layer_unchanged(network, frozen_index, frozen_mean, frozen_logvar)
    status = "COMPLETE" if stable >= protocol.convergence_patience else "NOT_CONVERGED"
    return network, status, epoch


def run_reference_cell_test() -> Mapping[str, Any]:
    protocol = lg._Protocol()
    base_config = lg._build_bpcn_config(amb._SPEC, protocol)
    config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = lg._make_dataset(amb._SPEC, protocol)
    batches = lg._batches(data, target_variance, protocol)
    covariance = lg._noise_covariance(amb._SPEC, data.true_weight, protocol)
    exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
    exact_variance = float(exact.diagonal_covariance.mean())

    rows = {}
    for label, reset in (("no_reset", False), ("reset_each_epoch", True)):
        network, status, epochs = _train_ledger(config, amb._SPEC, batches, protocol, reset_each_epoch=reset)
        weight_variance = float(network.layers[0].weight_variance().mean())
        rows[label] = {
            "status": status, "epochs": epochs, "weight_variance": weight_variance,
            "exact_xy_variance": exact_variance, "ratio": weight_variance / exact_variance,
        }
        _LOG.info(
            "%-20s status=%-13s epochs=%5d weight_var=%.6g ratio=%.4g",
            label, status, epochs, weight_variance, rows[label]["ratio"],
        )
    return rows


_N_VALUES = (124, 252, 500, 1000, 2000, 4000)
_SEEDS = (0, 1, 2)


def run_n_sweep() -> Mapping[str, Any]:
    """Tracking-mode N sweep (prior_scale=1/N), 3 seeds, under the ledger M-step."""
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
            network, status, epochs = _train_ledger(config, dtl._SPEC, batches, protocol, reset_each_epoch=True)
            row = {"n": n, "seed": seed, "status": status, "epochs": epochs}
            if status != "NON_FINITE":
                covariance = lg._noise_covariance(dtl._SPEC, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = lg._cell_metrics(network, dtl._SPEC, exact, data, protocol)
                weight_variance = float(network.layers[0].weight_variance().mean())
                row.update(
                    weight_variance=weight_variance,
                    exact_xy_variance=float(exact.diagonal_covariance.mean()),
                    weight_variance_ratio=metrics.weight_variance_ratio,
                    relative_mean_error=metrics.relative_mean_error,
                    relative_variance_error=metrics.relative_variance_error,
                    coverage_95=metrics.coverage_95,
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
        _LOG.info("N-sweep log-log slope=%.4f (SE=%.4f, R^2=%.4f); target [-1.15,-0.85]",
                   fit.slope, fit.stderr, fit.rvalue ** 2)
    else:
        _LOG.info("N-sweep: fewer than 2 converged dataset sizes; slope not computable")
    ratio_ok = all(abs(np.log(r["weight_variance_ratio"])) <= np.log(3.0) for r in converged if r.get("weight_variance_ratio"))
    return {"rows": rows, "slope_fit": slope_fit, "n_converged": len(converged), "n_total": len(rows),
            "ratio_within_3x_at_every_n": ratio_ok}


def run_twelve_cell() -> Mapping[str, Any]:
    """12 Stage-B cells, max_epochs=4000, under the ledger M-step."""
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
                network, status, epochs = _train_ledger(config, spec, batches, protocol, reset_each_epoch=True)
                covariance = lg._noise_covariance(spec, data.true_weight, protocol)
                exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
                metrics = None if status == "NON_FINITE" else lg._cell_metrics(network, spec, exact, data, protocol)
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
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d ratio=%s",
                    spec.cell_id, status, epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    _LOG.info("12-cell (ledger M-step) classification: %s -- %s", classification["status"], classification["summary"])
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


def _run_ambiguous_condition(protocol, seed_offset, ambiguous, hidden_variance):
    base_config = lg._build_bpcn_config(amb._SPEC, protocol)
    config = replace(base_config, update=replace(
        base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True,
    ))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    batches = lg._batches(data, target_variance, protocol)
    network, status, epochs = _train_ledger(config, amb._SPEC, batches, protocol, reset_each_epoch=True)
    row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
    if status != "NON_FINITE":
        row.update(amb._measure(network, config, protocol, batches))
        row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
    return row, network, config, batches


def run_ambiguous_benchmark() -> Mapping[str, Any]:
    """Item-2-style ambiguous benchmark, under the ledger M-step. Reuses the
    hidden_variance=12 calibration already found (at this lr) in P2c item 2 --
    that calibration targeted ambiguous's gradient-descent e^2, not the ledger's,
    so it is re-checked here rather than assumed."""
    protocol = lg._Protocol()
    ambiguous_row, _, _, _ = _run_ambiguous_condition(protocol, 0, True, 0.01)
    target_e2 = ambiguous_row.get("e_mean_sq")
    _LOG.info("ledger ambiguous e_mean_sq (seed 0) = %s", target_e2)

    nmc_row, _, _, _ = _run_ambiguous_condition(protocol, 0, False, 12.0)
    _LOG.info("ledger noise_matched_clean (hidden_variance=12) e_mean_sq = %s", nmc_row.get("e_mean_sq"))

    trials = []
    for seed in _SEEDS:
        trial = {"seed": seed, "conditions": {}}
        for name, ambiguous_flag, hidden_variance in (
            ("clean", False, 0.01),
            ("noise_matched_clean", False, 12.0),
            ("ambiguous", True, 0.01),
        ):
            row, network, config, batches = _run_ambiguous_condition(protocol, seed, ambiguous_flag, hidden_variance)
            if row["status"] == "COMPLETE":
                e_step_fn = make_estep(_BETA, closed_form=True)
                distribution = aed._per_unit_error_distribution(network, config, protocol, batches, e_step_fn)
                row["kurtosis_mean_over_units"] = distribution["kurtosis_mean_over_units"]
            trial["conditions"][name] = row
            _LOG.info(
                "seed=%d %-20s status=%-13s weight_var=%s e2=%s",
                seed, name, row["status"],
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a",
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
        "ledger HEADLINE: mean ratio(amb/nmc)=%s amb_sigma2/mean(W_true^2)=%s",
        f"{np.mean(ratios):.4f}" if ratios else "n/a",
        f"{np.mean(sigma2_over_true):.4f}" if sigma2_over_true else "n/a",
    )
    return {
        "calibration_target_e2": target_e2,
        "noise_matched_clean_e2_at_hv12": nmc_row.get("e_mean_sq"),
        "trials": trials,
        "summary": {
            "mean_ambiguous_over_noise_matched_ratio": float(np.mean(ratios)) if ratios else None,
            "mean_ambiguous_sigma2_over_mean_true_w2": float(np.mean(sigma2_over_true)) if sigma2_over_true else None,
        },
    }


def run() -> Mapping[str, Any]:
    _LOG.info("=== P3: reference cell, no-reset vs reset-each-epoch ===")
    reference_rows = run_reference_cell_test()
    _LOG.info("=== P3: N sweep (tracking, ledger M-step, reset-each-epoch) ===")
    n_sweep = run_n_sweep()
    _LOG.info("=== P3: 12-cell grid, max_epochs=4000 (ledger M-step) ===")
    twelve_cell = run_twelve_cell()
    _LOG.info("=== P3: ambiguous benchmark (ledger M-step) ===")
    ambiguous_benchmark = run_ambiguous_benchmark()
    return {
        "mean_lr": _MEAN_LR,
        "reference_cell": reference_rows,
        "n_sweep": n_sweep,
        "twelve_cell": twelve_cell,
        "ambiguous_benchmark": ambiguous_benchmark,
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
