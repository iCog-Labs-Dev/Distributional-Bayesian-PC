
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import experiments.diagnostic_ambiguous_error_distribution as aed
import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.diagnostic_estep_variance_ablation as dva
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
_CALIBRATION_CANDIDATES = (0.01, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)
_SEEDS = (0, 1, 2)
_MATCH_TOLERANCE = 0.10
OUTPUT_PATH = Path("runs/diagnostics/p2c_ambiguous_proper/results.json")


def _lr_config(config):
    return replace(config, update=replace(config.update, hidden_mean_learning_rate=_MEAN_LR))


def _run_condition(protocol, seed_offset, ambiguous, hidden_variance):
    config = _lr_config(lg._build_bpcn_config(amb._SPEC, protocol))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    batches = lg._batches(data, target_variance, protocol)
    infer = make_estep(_BETA, closed_form=True)
    network, status, epochs = dva.train(infer, config, amb._SPEC, batches, protocol)
    row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
    if status != "NON_FINITE":
        row.update(amb._measure(network, config, protocol, batches))
        row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
    return row, network, config, batches, data


def run() -> Mapping[str, Any]:
    protocol = lg._Protocol()

    _LOG.info("=== calibration target: ambiguous at seed 0 ===")
    ambiguous_calib_row, _, _, _, _ = _run_condition(protocol, 0, True, 0.01)
    target_e2 = ambiguous_calib_row["e_mean_sq"]
    _LOG.info("ambiguous e_mean_sq (seed 0, calibration target) = %.6g", target_e2)

    _LOG.info("=== recalibrating noise_matched_clean's hidden_variance at the closed-form E-step ===")
    calibration_attempts = []
    for candidate in _CALIBRATION_CANDIDATES:
        row, _, _, _, _ = _run_condition(protocol, 0, False, candidate)
        calibration_attempts.append({"hidden_variance": candidate, **row})
        _LOG.info(
            "  hidden_variance=%.4g -> status=%-13s e_mean_sq=%s (target %.6g)",
            candidate, row["status"],
            f"{row.get('e_mean_sq'):.6g}" if "e_mean_sq" in row else "n/a", target_e2,
        )
    valid = [a for a in calibration_attempts if a.get("status") == "COMPLETE" and "e_mean_sq" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq"] - target_e2))
    matched_variance = best["hidden_variance"]
    achieved_ratio = best["e_mean_sq"] / target_e2
    within_tolerance = abs(achieved_ratio - 1.0) <= _MATCH_TOLERANCE
    _LOG.info(
        "Chosen hidden_variance=%.4g -> e_mean_sq ratio to target=%.4f (within %.0f%%: %s)",
        matched_variance, achieved_ratio, _MATCH_TOLERANCE * 100, within_tolerance,
    )

    _LOG.info("=== 3-seed comparison: clean, noise_matched_clean(recalibrated), ambiguous ===")
    trials = []
    for seed in _SEEDS:
        trial = {"seed": seed, "conditions": {}}
        for name, ambiguous_flag, hidden_variance in (
            ("clean", False, 0.01),
            ("noise_matched_clean", False, matched_variance),
            ("ambiguous", True, 0.01),
        ):
            row, network, config, batches, data = _run_condition(protocol, seed, ambiguous_flag, hidden_variance)
            if row["status"] == "COMPLETE":
                e_step_fn = make_estep(_BETA, closed_form=True)
                distribution = aed._per_unit_error_distribution(network, config, protocol, batches, e_step_fn)
                row["kurtosis_mean_over_units"] = distribution["kurtosis_mean_over_units"]
                row["skewness_mean_over_units"] = distribution["skewness_mean_over_units"]
            trial["conditions"][name] = row
            _LOG.info(
                "seed=%d %-20s status=%-13s weight_var=%s e2=%s kurt=%s mean_true_w2=%s",
                seed, name, row["status"],
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a",
                f"{row.get('kurtosis_mean_over_units'):.4f}" if "kurtosis_mean_over_units" in row else "n/a",
                f"{row.get('mean_true_weight_sq'):.5g}" if "mean_true_weight_sq" in row else "n/a",
            )
        if all(trial["conditions"][c]["status"] == "COMPLETE" for c in ("ambiguous", "noise_matched_clean")):
            ratio = trial["conditions"]["ambiguous"]["weight_variance"] / trial["conditions"]["noise_matched_clean"]["weight_variance"]
            trial["ambiguous_over_noise_matched_ratio"] = ratio
            trial["ambiguous_sigma2_over_mean_true_w2"] = (
                trial["conditions"]["ambiguous"]["weight_variance"] / trial["conditions"]["ambiguous"]["mean_true_weight_sq"]
            )
            _LOG.info(
                "seed=%d ratio(ambiguous/noise_matched)=%.4f ambiguous_sigma2/mean(W_true^2)=%.4f",
                seed, ratio, trial["ambiguous_sigma2_over_mean_true_w2"],
            )
        trials.append(trial)

    ratios = [t["ambiguous_over_noise_matched_ratio"] for t in trials if "ambiguous_over_noise_matched_ratio" in t]
    mean_ratio = float(np.mean(ratios)) if ratios else None
    std_ratio = float(np.std(ratios)) if ratios else None
    _LOG.info(
        "HEADLINE: mean ratio (ambiguous/noise_matched_clean) = %s +- %s (earlier T_z=20 finding: 0.840)",
        f"{mean_ratio:.4f}" if mean_ratio is not None else "n/a",
        f"{std_ratio:.4f}" if std_ratio is not None else "n/a",
    )

    return {
        "calibration_target_e2": target_e2,
        "calibration_attempts": calibration_attempts,
        "chosen_hidden_variance": matched_variance,
        "achieved_e2_ratio_to_target": achieved_ratio,
        "within_10pct_tolerance": within_tolerance,
        "trials": trials,
        "summary": {"mean_ratio": mean_ratio, "std_ratio": std_ratio},
        "note": "exact_xy is NOT used for noise_matched_clean/ambiguous -- its noise "
                "covariance does not account for the elevated hidden_variance or the sign flip.",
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
