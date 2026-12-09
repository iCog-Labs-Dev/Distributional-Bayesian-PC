"""P1c: derive the linear-Gaussian hidden layer's exact clamped-E-step stationary
point (beta=2 soft penalty), verify it against a long scan run, and report the
contraction rate.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import experiments.diagnostic_p1_free_clamped as p1
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from bpcn.losses.distributional_kl import gaussian_kl
from bpcn.models.moments import moment_forward
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_REFERENCE_VARIANCE_V0 = 0.01
_ITERATION_COUNTS = (20, 50, 100, 200, 400, 800, 1600)
_LONG_RUN_STEPS = 20_000
OUTPUT_PATH = Path("runs/diagnostics/p1c_closed_form/results.json")


def _total_energy_per_unit(m, v, m_p, v_p, y, v_y, v0_out, output_loss_weight, beta, v0):
    transition = gaussian_kl(m, v, m_p, v_p).value
    predictive_var = v + v0_out
    output = output_loss_weight * gaussian_kl(y, v_y, m, predictive_var).value
    penalty = beta * (v / v0 - jnp.log(v / v0) - 1.0)
    return transition + output + penalty


def _m_star(v, m_p, v_p, y, v0_out, output_loss_weight):
    precision_transition = 1.0 / v_p
    precision_output = output_loss_weight / (v + v0_out)
    return (m_p * precision_transition + y * precision_output) / (precision_transition + precision_output)


def _dF_dv_handderived(v, m_p, v_p, y, v_y, v0_out, output_loss_weight, beta, v0):
    m = _m_star(v, m_p, v_p, y, v0_out, output_loss_weight)
    d_transition = 0.5 * (-1.0 / v + 1.0 / v_p)
    predictive_var = v + v0_out
    d_output = output_loss_weight * 0.5 * (1.0 / predictive_var - (v_y + (y - m) ** 2) / predictive_var ** 2)
    d_penalty = beta * (1.0 / v0 - 1.0 / v)
    return d_transition + d_output + d_penalty


def _verify_gradients(m_p, v_p, y, v_y, v0_out, output_loss_weight, beta, v0, v_test):
    """Cross-check the hand-derived m*(v) and dF/dv against jax.grad of the real,
    gaussian_kl-based F, at one scalar test point, before trusting either."""
    m_star_handderived = float(_m_star(v_test, m_p, v_p, y, v0_out, output_loss_weight))

    def f_of_m(m):
        return _total_energy_per_unit(m, v_test, m_p, v_p, y, v_y, v0_out, output_loss_weight, beta, v0)

    grad_m = jax.grad(f_of_m)
    hess_m = jax.grad(grad_m)
    m0 = 0.0
    m_star_autodiff = m0 - grad_m(m0) / hess_m(m0)  # exact in one Newton step since quadratic

    def f_of_v(v):
        m = _m_star(v, m_p, v_p, y, v0_out, output_loss_weight)
        return _total_energy_per_unit(m, v, m_p, v_p, y, v_y, v0_out, output_loss_weight, beta, v0)

    dFdv_autodiff = float(jax.grad(f_of_v)(v_test))
    dFdv_handderived = float(_dF_dv_handderived(v_test, m_p, v_p, y, v_y, v0_out, output_loss_weight, beta, v0))

    _LOG.info(
        "VERIFY at v_test=%.6g: m*(hand)=%.8g m*(autodiff)=%.8g | dF/dv(hand)=%.8g dF/dv(autodiff)=%.8g "
        "| abs diff m*=%.3e abs diff dF/dv=%.3e",
        v_test, m_star_handderived, float(m_star_autodiff), dFdv_handderived, dFdv_autodiff,
        abs(m_star_handderived - float(m_star_autodiff)), abs(dFdv_handderived - dFdv_autodiff),
    )
    # float32 precision floor scales with magnitude (~7 significant digits); use a
    # relative tolerance rather than a fixed absolute one.
    rel_tol = 1e-4
    m_ok = abs(m_star_handderived - float(m_star_autodiff)) <= rel_tol * max(abs(m_star_handderived), 1e-8)
    v_ok = abs(dFdv_handderived - dFdv_autodiff) <= rel_tol * max(abs(dFdv_handderived), 1e-8)
    assert m_ok, "m*(v) formula does not match autodiff"
    assert v_ok, "dF/dv formula does not match autodiff"
    _LOG.info("Gradient formulas verified against autodiff (within relative 1e-4).")


def _vectorized_bisection_root(func, lo, hi, iterations=200):
    lo = np.full_like(np.asarray(func(hi)), lo, dtype=np.float64) if np.isscalar(lo) else lo
    hi_arr = np.full_like(lo, hi, dtype=np.float64) if np.isscalar(hi) else hi
    f_lo = func(lo)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi_arr)
        f_mid = func(mid)
        go_right = np.sign(f_mid) == np.sign(f_lo)
        lo = np.where(go_right, mid, lo)
        f_lo = np.where(go_right, f_mid, f_lo)
        hi_arr = np.where(go_right, hi_arr, mid)
    return 0.5 * (lo + hi_arr)


def run() -> dict:
    protocol = lg._Protocol()
    network, status, epochs, batches, config = p1._train_lg_condition(protocol, "plain", False, None)
    _LOG.info("reference cell trained: status=%s epochs=%d", status, epochs)

    batch = batches[0]
    hidden_layer = network.layers[0]
    output_layer = network.layers[1]
    predictive = moment_forward(hidden_layer, batch.inputs, jnp.zeros_like(batch.inputs))
    m_p = np.asarray(predictive.mean, dtype=np.float64)
    v_p = np.asarray(predictive.variance, dtype=np.float64)
    y = np.asarray(batch.targets.mean, dtype=np.float64)
    v_y = np.asarray(batch.targets.variance, dtype=np.float64)
    v0_out = float(np.asarray(output_layer.residual_variance, dtype=np.float64).mean())
    output_loss_weight = float(config.update.output_loss_weight)
    v0 = _REFERENCE_VARIANCE_V0
    beta = _BETA

    _verify_gradients(
        float(m_p[0, 0]), float(v_p[0, 0]), float(y[0, 0]), float(v_y[0, 0]),
        v0_out, output_loss_weight, beta, v0, v_test=0.05,
    )

    def dFdv_vec(v):
        return _dF_dv_handderived(v, m_p, v_p, y, v_y, v0_out, output_loss_weight, beta, v0)

    v_star = _vectorized_bisection_root(dFdv_vec, 1e-6, 10.0)
    m_star = _m_star(v_star, m_p, v_p, y, v0_out, output_loss_weight)
    _LOG.info(
        "Closed-form stationary point: mean(m*)=%.6g mean(v*)=%.6g (over batch, all units)",
        m_star.mean(), v_star.mean(),
    )

    _LOG.info("=== verifying against a %d-iteration scan run ===", _LONG_RUN_STEPS)
    long_run_fn = make_estep(beta)
    key = jax.random.PRNGKey(protocol.training_seed)
    long_config = replace(config, inference=replace(config.inference, steps=_LONG_RUN_STEPS))
    long_state = long_run_fn(network, batch.inputs, batch.targets, long_config, key)
    m_long = np.asarray(long_state.means[0], dtype=np.float64)
    v_long = np.asarray(long_state.variances[0], dtype=np.float64)
    m_dist = float(np.abs(m_long - m_star).mean())
    v_dist = float(np.abs(v_long - v_star).mean())
    _LOG.info(
        "At %d iterations: mean|m_scan - m*|=%.6g mean|v_scan - v*|=%.6g "
        "(mean(m*)=%.6g, mean(v*)=%.6g -- relative: %.4g%% / %.4g%%)",
        _LONG_RUN_STEPS, m_dist, v_dist, m_star.mean(), v_star.mean(),
        100 * m_dist / abs(m_star.mean()), 100 * v_dist / abs(v_star.mean()),
    )

    _LOG.info("=== distance-to-fixed-point vs iteration count ===")
    distance_rows = []
    for steps in _ITERATION_COUNTS:
        stepped_config = replace(config, inference=replace(config.inference, steps=steps))
        infer = make_estep(beta)
        state = infer(network, batch.inputs, batch.targets, stepped_config, key)
        m_t = np.asarray(state.means[0], dtype=np.float64)
        v_t = np.asarray(state.variances[0], dtype=np.float64)
        dist_m = float(np.abs(m_t - m_star).mean())
        dist_v = float(np.abs(v_t - v_star).mean())
        distance_rows.append({"steps": steps, "mean_abs_dist_m": dist_m, "mean_abs_dist_v": dist_v})
        _LOG.info("steps=%5d dist_m=%.6g dist_v=%.6g", steps, dist_m, dist_v)

    log_steps = np.log(np.array([r["steps"] for r in distance_rows], dtype=np.float64))
    log_dist_v = np.log(np.array([max(r["mean_abs_dist_v"], 1e-300) for r in distance_rows], dtype=np.float64))
    slope = float(np.polyfit(log_steps, log_dist_v, 1)[0])
    ratios = [
        distance_rows[i + 1]["mean_abs_dist_v"] / distance_rows[i]["mean_abs_dist_v"]
        for i in range(len(distance_rows) - 1)
        if distance_rows[i]["mean_abs_dist_v"] > 0
    ]
    per_doubling_contraction = float(np.mean(ratios)) if ratios else float("nan")
    _LOG.info(
        "log-log slope of dist_v vs steps = %.4f | mean per-doubling contraction ratio = %.4f",
        slope, per_doubling_contraction,
    )

    return {
        "beta": beta,
        "v0": v0,
        "v0_out": v0_out,
        "output_loss_weight": output_loss_weight,
        "closed_form_m_star_mean": float(m_star.mean()),
        "closed_form_v_star_mean": float(v_star.mean()),
        "long_run_steps": _LONG_RUN_STEPS,
        "long_run_dist_m": m_dist,
        "long_run_dist_v": v_dist,
        "distance_vs_iterations": distance_rows,
        "loglog_slope_dist_v_vs_steps": slope,
        "mean_per_doubling_contraction_ratio": per_doubling_contraction,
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
