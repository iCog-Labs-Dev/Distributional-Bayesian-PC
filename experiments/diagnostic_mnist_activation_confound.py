from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats as sp_stats

from bpcn.checkpoints import Checkpoint, _config_from_dict, _MANIFEST_NAME, _WEIGHTS_NAME
from bpcn.models.layer import Layer
from bpcn.models.network import Network
from bpcn.inference.e_step import infer_target_free
from bpcn.inference.shared_energy import presynaptic_moments
from bpcn.data import iter_minibatches, load_mnist_split
from experiments._artifacts import atomic_write_json
from experiments.mnist import _FULL_MNIST_CLASSES, _FULL_TRAIN_SIZE, _FULL_TEST_SIZE, _OUTPUT_DIM

_LOG = logging.getLogger(__name__)
_SCHEMA_VERSION = 1
_BATCH_SIZE = 10000  
_DORMANT_TOL = 1e-3
_DORMANT_TOLS = (1e-4, 1e-3, 1e-2)
_MOVED_TOL = 1e-3
_TOP_FRACTION = 0.01
_N_DECILES = 10


def _load_checkpoint_unchecked(directory: Path) -> Checkpoint:
    
    source = Path(directory)
    manifest_path = source / _MANIFEST_NAME
    weights_path = source / _WEIGHTS_NAME
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    config = _config_from_dict(manifest["config"])
    model = config.model
    layer_count = len(model.layer_dims) - 1
    with np.load(weights_path, allow_pickle=False) as archive:
        layers = []
        for index in range(layer_count):
            prefix = f"layer_{index}"
            layers.append(
                Layer(
                    mean=jnp.asarray(archive[f"{prefix}_mean"]),
                    log_variance=jnp.asarray(archive[f"{prefix}_log_variance"]),
                    residual_variance=jnp.asarray(archive[f"{prefix}_residual_variance"]),
                    prior_std=float(np.asarray(archive[f"{prefix}_prior_std"]).item()),
                )
            )
    network = Network(
        layers=tuple(layers),
        hidden_activations=model.activations,
        output_likelihood=model.output_likelihood,
        output_estimator=model.output_estimator,
    )
    return Checkpoint(config=config, network=network, metadata=manifest["metadata"])


def _load_training_inputs(seed: int) -> np.ndarray:
    split = load_mnist_split(
        _FULL_MNIST_CLASSES, train=True, seed=seed,
        train_size=_FULL_TRAIN_SIZE, test_size=_FULL_TEST_SIZE,
    )
    return split


def _accumulate_unit_statistics(network, inference_config, split, key):
    
    hidden_count = network.hidden_layer_count
    h2_sum = [None] * hidden_count
    rate_sum = [None] * hidden_count
    total_n = 0

    batch_index = 0
    for batch in iter_minibatches(
        split, batch_size=_BATCH_SIZE, class_count=_OUTPUT_DIM,
        target_variance=1.0, target_scale=1.0, drop_last=False, shuffle_seed=None,
    ):
        inputs = jnp.asarray(batch.inputs)
        batch_key = jax.random.fold_in(key, batch_index)
        batch_index += 1
        e_result = infer_target_free(network, inputs, inference_config, key=batch_key)
        latents = e_result.latents
        n = inputs.shape[0]
        for layer_index in range(hidden_count):
            input_mean, input_variance = presynaptic_moments(
                network, inputs, latents, layer_index
            )
            second_moment = np.asarray(input_mean**2 + input_variance, dtype=np.float64)
            h2_contrib = second_moment.sum(axis=0)
            rate_contrib = np.asarray(
                (latents.means[layer_index] > 0).astype(jnp.float64), dtype=np.float64
            ).sum(axis=0)
            if h2_sum[layer_index] is None:
                h2_sum[layer_index] = h2_contrib
                rate_sum[layer_index] = rate_contrib
            else:
                h2_sum[layer_index] = h2_sum[layer_index] + h2_contrib
                rate_sum[layer_index] = rate_sum[layer_index] + rate_contrib
        total_n += n

    h2_by_layer = [arr / total_n for arr in h2_sum]
    rate_by_layer = [arr / total_n for arr in rate_sum]
    return h2_by_layer, rate_by_layer, total_n


def _decile_table(x: np.ndarray, y: np.ndarray, dormant_mask: np.ndarray, n_bins: int = _N_DECILES):
    order = np.argsort(x)
    bins = np.array_split(order, n_bins)
    rows = []
    for bin_index, indices in enumerate(bins):
        rows.append({
            "decile": bin_index,
            "x_min": float(x[indices].min()),
            "x_max": float(x[indices].max()),
            "mean_y": float(y[indices].mean()),
            "dormant_fraction": float(dormant_mask[indices].mean()),
            "count": int(indices.size),
        })
    return rows


def _between_within_column_split(y: np.ndarray) -> Mapping[str, Any]:

    col_means = y.mean(axis=0)  # (in_dim,), one mean per presynaptic column j
    col_vars = y.var(axis=0)  # (in_dim,), within-column variance per column j
    total_var = float(y.var())
    between_var = float(col_means.var())
    within_var = float(col_vars.mean())
    between_share = between_var / total_var if total_var > 0 else float("nan")
    within_share = within_var / total_var if total_var > 0 else float("nan")
    return {
        "total_var": total_var,
        "between_column_var": between_var,
        "within_column_var": within_var,
        "between_column_share": between_share,
        "within_column_share": within_share,
        "decomposition_check_abs_error": abs(total_var - (between_var + within_var)),
    }


def _layer_analysis(sigma_sq: np.ndarray, alpha_sq: float, h2: np.ndarray) -> Mapping[str, Any]:
    out_dim, in_dim = sigma_sq.shape
    y = sigma_sq / alpha_sq  # (out_dim, in_dim)
    x_col = h2  # (in_dim,)
    x_full = np.broadcast_to(x_col[None, :], y.shape)

    y_flat = y.ravel()
    x_flat = x_full.ravel()
    dormant = np.abs(y_flat - 1.0) < _DORMANT_TOL
    moved = y_flat > (1.0 + _MOVED_TOL)

    pearson_all = float(np.corrcoef(x_flat, y_flat)[0, 1])
    spearman_all = float(sp_stats.spearmanr(x_flat, y_flat).correlation)
    if moved.sum() >= 2:
        pearson_moved = float(np.corrcoef(x_flat[moved], y_flat[moved])[0, 1])
        spearman_moved = float(sp_stats.spearmanr(x_flat[moved], y_flat[moved]).correlation)
    else:
        pearson_moved = float("nan")
        spearman_moved = float("nan")

    log_x = np.log(np.maximum(x_flat, 1e-12))
    design = np.stack([np.ones_like(log_x), log_x], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(design, y_flat, rcond=None)
    y_fit = design @ coeffs
    residual = y_flat - y_fit
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y_flat - y_flat.mean())**2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    residual_std = float(residual.std())

    top_count = max(1, int(round(_TOP_FRACTION * y_flat.size)))
    top_by_raw = set(np.argsort(y_flat)[-top_count:].tolist())
    top_by_residual = set(np.argsort(residual)[-top_count:].tolist())
    overlap_fraction = float(len(top_by_raw & top_by_residual)) / float(top_count)

    decile_rows = _decile_table(x_flat, y_flat, dormant)
    column_split = _between_within_column_split(y)
    dormant_by_tol = {
        f"tol_{tol:g}": float((np.abs(y_flat - 1.0) < tol).mean()) for tol in _DORMANT_TOLS
    }

    return {
        "shape": [out_dim, in_dim],
        "alpha_sq": float(alpha_sq),
        "mean_y": float(y_flat.mean()),
        "dormant_fraction": float(dormant.mean()),
        "dormant_fraction_by_tolerance": dormant_by_tol,
        "between_within_column_split": column_split,
        "moved_fraction": float(moved.mean()),
        "top_1pct_y_threshold": float(np.sort(y_flat)[-top_count]),
        "max_y": float(y_flat.max()),
        "pearson_all": pearson_all,
        "spearman_all": spearman_all,
        "pearson_moved_only": pearson_moved,
        "spearman_moved_only": spearman_moved,
        "r_squared_y_on_log_h2": r_squared,
        "residual_std": residual_std,
        "top1pct_overlap_raw_vs_residual": overlap_fraction,
        "h2_mean": float(x_col.mean()),
        "h2_std": float(x_col.std()),
        "decile_table": decile_rows,
    }


def analyze_checkpoint(checkpoint_dir: Path, seed: int = 0) -> Mapping[str, Any]:
    checkpoint = _load_checkpoint_unchecked(checkpoint_dir)
    network = checkpoint.network
    inference_config = checkpoint.config.inference
    split = _load_training_inputs(seed)

    key = jax.random.PRNGKey(12345)
    h2_by_layer, rate_by_layer, total_n = _accumulate_unit_statistics(
        network, inference_config, split, key
    )

    layers_out = []
    for layer_index in range(network.hidden_layer_count):
        layer = network.layers[layer_index]
        sigma_sq = np.asarray(jnp.exp(layer.log_variance), dtype=np.float64)
        alpha_sq = float(layer.prior_std) ** 2
        analysis = _layer_analysis(sigma_sq, alpha_sq, h2_by_layer[layer_index])
        analysis["layer_index"] = layer_index
        analysis["fan_in"] = sigma_sq.shape[1]
        analysis["fan_out"] = sigma_sq.shape[0]
        analysis["mean_activation_rate"] = float(np.mean(rate_by_layer[layer_index]))
        layers_out.append(analysis)
        _LOG.info(
            "layer=%d mean_y=%.4f dormant=%.3f top1pct_y=%.4f pearson=%.3f spearman=%.3f "
            "R2(log H2)=%.3f overlap=%.3f mean_activation_rate=%.3f",
            layer_index, analysis["mean_y"], analysis["dormant_fraction"],
            analysis["top_1pct_y_threshold"], analysis["pearson_all"], analysis["spearman_all"],
            analysis["r_squared_y_on_log_h2"], analysis["top1pct_overlap_raw_vs_residual"],
            analysis["mean_activation_rate"],
        )

    return {
        "schema_version": _SCHEMA_VERSION,
        "checkpoint_dir": str(checkpoint_dir),
        "train_sample_count": total_n,
        "layers": layers_out,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    checkpoint_dirs = sys.argv[1:]
    if not checkpoint_dirs:
        raise SystemExit("usage: python -m experiments.diagnostic_mnist_activation_confound <checkpoint_dir> [...]")
    for checkpoint_dir in checkpoint_dirs:
        path = Path(checkpoint_dir)
        _LOG.info("=== analyzing %s ===", path)
        result = analyze_checkpoint(path)
        output_path = path / "activation_confound_analysis.json"
        atomic_write_json(output_path, result)
        _LOG.info("saved analysis to %s", output_path)


if __name__ == "__main__":
    main()
