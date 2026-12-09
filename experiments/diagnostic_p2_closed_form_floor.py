from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import experiments.diagnostic_n_scaling as ns
import experiments.diagnostic_tau_stationarity as ts
import experiments.diagnostic_true_latent as dtl
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments.diagnostic_estep_variance_ablation import train
from bpcn.training.gradients import compute_layer_gradients
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
OUTPUT_PATH = Path("runs/diagnostics/p2_closed_form_floor/results.json")


# ---------------------------------------------------------------------------
# Part A: tau_stationarity re-equilibrated sweep, closed-form rerun
# ---------------------------------------------------------------------------


def run_part_a() -> dict:
    protocol = lg._Protocol()
    spec = dtl._SPEC
    config = lg._build_bpcn_config(spec, protocol)
    target_variance = lg._resolve_target_variance(spec, protocol)
    data = lg._make_dataset(spec, protocol)
    batches = lg._batches(data, target_variance, protocol)

    infer_normal = make_estep(_BETA)
    network, status, epochs = train(infer_normal, config, spec, batches, protocol)
    _LOG.info("Part A: reference cell trained (normal E-step): status=%s epochs=%d", status, epochs)

    batch = batches[0]
    key = jax.random.PRNGKey(protocol.training_seed)
    base_layer = network.layers[0]

    covariance = lg._noise_covariance(spec, data.true_weight, protocol)
    exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
    oracle_layer = base_layer._replace(mean=jnp.asarray(exact.mean, dtype=base_layer.mean.dtype))

    infer_closed = make_estep(_BETA, closed_form=True)
    sweeps = {}
    for label, layer in (("1b_closed_form_trained_means", base_layer), ("1e_closed_form_exact_means", oracle_layer)):
        variances, data_gradients, prior_gradients = [], [], []
        for sigma2 in ts.GRID:
            from bpcn.utils.safe_math import clamp_weight_log_variance
            candidate = layer._replace(
                log_variance=clamp_weight_log_variance(jnp.full_like(layer.log_variance, np.log(sigma2)))
            )
            candidate_network = network._replace(layers=(candidate,) + network.layers[1:])
            state = infer_closed(candidate_network, batch.inputs, batch.targets, config, key)
            gd, gp = ts.gradient_point(candidate, batch, state, config, protocol)
            variances.append(float(candidate.weight_variance().mean()))
            data_gradients.append(gd)
            prior_gradients.append(gp)
        total = np.asarray(data_gradients) + np.asarray(prior_gradients)
        crossings_total = ts.crossings(variances, total)
        crossings_data_only = ts.crossings(variances, data_gradients)
        _LOG.info(
            "Part A %-30s crossings(data+prior)=%s crossings(data only)=%s",
            label, crossings_total, crossings_data_only,
        )
        sweeps[label] = {
            "variances": variances, "data_gradients": data_gradients, "prior_gradients": prior_gradients,
            "crossings_total": crossings_total, "crossings_data_only": crossings_data_only,
        }

    trained_weight_variance = float(base_layer.weight_variance().mean())
    exact_variance = float(exact.diagonal_covariance.mean())
    _LOG.info(
        "Part A reference: trained weight variance=%.6g exact(x,y) variance=%.6g ratio=%.4g",
        trained_weight_variance, exact_variance, trained_weight_variance / exact_variance,
    )
    return {
        "trained_weight_variance": trained_weight_variance,
        "exact_xy_variance": exact_variance,
        "ratio": trained_weight_variance / exact_variance,
        "sweeps": sweeps,
    }


# ---------------------------------------------------------------------------
# Part B: n_scaling tracking-mode sweep, closed-form E-step throughout
# ---------------------------------------------------------------------------


def run_part_b() -> dict:
    base = lg._Protocol()
    results = []
    for n in ns.N_VALUES:
        for seed in ns.SEEDS:
            protocol = replace(
                base, training_samples=n, batch_size=n // 4,
                data_seed=base.data_seed + seed, network_seed=base.network_seed + seed,
                training_seed=base.training_seed + seed,
            )
            config = lg._build_bpcn_config(ns._SPEC, protocol)
            target_variance = lg._resolve_target_variance(ns._SPEC, protocol)
            data = lg._make_dataset(ns._SPEC, protocol)
            batches = lg._batches(data, target_variance, protocol)
            prior_scale = 1.0 / n  # tracking mode
            infer = make_estep(_BETA, closed_form=True)
            network, status, epochs = ns.train(infer, config, ns._SPEC, batches, protocol, prior_scale)
            _LOG.info("Part B N=%4d seed=%d status=%-13s epochs=%d", n, seed, status, epochs)
            if status == "NON_FINITE":
                continue
            covariance = lg._noise_covariance(ns._SPEC, data.true_weight, protocol)
            exact = lg._exact_posterior(data.train_inputs, data.train_targets, covariance, protocol.prior_std)
            measured = ns._measure(network, config, protocol, batches, infer, exact, data, prior_scale)
            results.append(dict(n=n, seed=seed, status=status, **measured))
            _LOG.info(
                "  weight_var=%.5g ratio=%.4g mean_err=%.4f var_err=%.4g kappa=%.4f e2=%.4g",
                measured["weight_variance"], measured["weight_variance_ratio"],
                measured["relative_mean_error"], measured["relative_variance_error"],
                measured["kappa"], measured["e_mean_sq"],
            )

    finite = [r for r in results if r["status"] == "COMPLETE"]
    from scipy.stats import linregress
    fits = {}
    for field in ("weight_variance", "exact_xy_diagonal_covariance_mean"):
        valid = [r for r in finite if np.isfinite(r[field]) and r[field] > 0]
        if len({r["n"] for r in valid}) >= 2:
            fit = linregress(np.log([r["n"] for r in valid]), np.log([r[field] for r in valid]))
            fits[field] = {"slope": float(fit.slope), "se": float(fit.stderr), "r2": float(fit.rvalue ** 2)}
            _LOG.info("Part B fit %s: slope=%.4f SE=%.4f R^2=%.4f", field, fit.slope, fit.stderr, fit.rvalue ** 2)

    return {"results": results, "fits": fits, "n_converged": len(finite), "n_total": len(ns.N_VALUES) * len(ns.SEEDS)}


def run() -> dict:
    _LOG.info("=== P2 Part A: tau_stationarity re-equilibrated sweep, closed_form_estep=True ===")
    part_a = run_part_a()
    _LOG.info("=== P2 Part B: n_scaling tracking-mode sweep, closed_form_estep=True ===")
    part_b = run_part_b()
    return {"beta": _BETA, "part_a_tau_stationarity": part_a, "part_b_n_scaling": part_b}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
