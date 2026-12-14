from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np

import experiments.linear_gaussian as lg
from bpcn.models.moments import moment_forward
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments.diagnostic_p4c_hybrid import _run_ambiguous_condition
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)
_BETA = 2.0
_CALIBRATED_HIDDEN_VARIANCE = 9.0
OUTPUT_PATH = Path("runs/diagnostics/p5b_homoscedastic_check/results.json")


def _correlation(network, config, protocol, batches) -> Mapping[str, Any]:
    e_step_fn = make_estep(_BETA, closed_form=True)
    layer = network.layers[0]
    squared_residuals = []
    energies = []
    for batch in batches:
        import jax
        key = jax.random.PRNGKey(protocol.training_seed)
        latents = e_step_fn(network, batch.inputs, batch.targets, config, key)
        m_z = latents.means[0]
        predictive = moment_forward(layer, batch.inputs, jnp.zeros_like(batch.inputs))
        mean_error = m_z - predictive.mean  # shape (batch, output_dim)
        energy = (batch.inputs ** 2).sum(axis=-1)  # shape (batch,)
        squared_residuals.append(np.asarray(mean_error) ** 2)
        energies.append(np.asarray(energy))
    squared_residuals = np.concatenate(squared_residuals, axis=0)  # (N, output_dim)
    energies = np.concatenate(energies, axis=0)  # (N,)
    energies_broadcast = np.repeat(energies[:, None], squared_residuals.shape[1], axis=1)
    flat_residual = squared_residuals.reshape(-1)
    flat_energy = energies_broadcast.reshape(-1)
    corr = float(np.corrcoef(flat_residual, flat_energy)[0, 1])
    return {
        "correlation_squared_residual_vs_input_energy": corr,
        "mean_squared_residual": float(flat_residual.mean()),
        "mean_input_energy": float(flat_energy.mean()),
    }


def run() -> Mapping[str, Any]:
    protocol = lg._Protocol()
    results = {}
    for name, ambiguous_flag, hidden_variance in (
        ("clean", False, 0.01),
        ("noise_matched_clean", False, _CALIBRATED_HIDDEN_VARIANCE),
        ("ambiguous", True, 0.01),
    ):
        row, network, config, batches = _run_ambiguous_condition(
            protocol, 0, ambiguous_flag, hidden_variance, learnable_residual=True,
        )
        corr_info = {}
        if row["status"] == "COMPLETE":
            corr_info = _correlation(network, config, protocol, batches)
        results[name] = {**row, **corr_info}
        _LOG.info(
            "%-20s status=%-13s weight_var=%s residual_var=%s e2=%s corr(e^2,||x||^2)=%s",
            name, row["status"],
            f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
            f"{row.get('learned_residual_variance_mean'):.5g}" if "learned_residual_variance_mean" in row else "n/a",
            f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a",
            f"{corr_info.get('correlation_squared_residual_vs_input_energy'):.4f}" if corr_info else "n/a",
        )
    return results


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
