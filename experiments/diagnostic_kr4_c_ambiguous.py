"""KR4 step 5(d): ambiguous-benchmark plain DBPCN C, 3 seeds; no widening.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.linear_gaussian as lg
from experiments.diagnostic_p3_precision_ledger import _train_ledger
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_MEAN_LR = 0.01
_SEEDS = (0, 1, 2)
OUTPUT_PATH = Path("runs/benchmark/c_ambiguous/results.json")


def _run_condition(protocol, seed_offset, ambiguous, hidden_variance):
    base_config = lg._build_bpcn_config(amb._SPEC, protocol)
    config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR, hidden_precision_ledger=True))
    target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
    data = amb._make_dataset(protocol, seed_offset, ambiguous, hidden_variance)
    batches = lg._batches(data, target_variance, protocol)
    network, status, epochs = _train_ledger(config, amb._SPEC, batches, protocol, reset_each_epoch=True, noise_variant="downstream")
    row = {"status": status, "epochs": epochs, "hidden_variance_used": hidden_variance}
    if status != "NON_FINITE":
        row.update(amb._measure(network, config, protocol, batches))
        row["mean_true_weight_sq"] = float((data.true_weight ** 2).mean())
    return row


def run(calibration_candidates=(0.01, 1.0, 3.0, 6.0, 9.0, 12.0, 16.0)) -> Mapping[str, Any]:
    protocol = replace(lg._Protocol(), max_epochs=4000)
    ambiguous_row = _run_condition(protocol, 0, True, 0.01)
    target_e2 = ambiguous_row.get("e_mean_sq")
    _LOG.info("plain-C ambiguous e_mean_sq (seed 0, target) = %s", target_e2)

    attempts = []
    for candidate in calibration_candidates:
        row = _run_condition(protocol, 0, False, candidate)
        attempts.append({"hidden_variance": candidate, **row})
        _LOG.info("  calib hv=%.4g -> status=%s e2=%s", candidate, row["status"],
                   f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a")
    valid = [a for a in attempts if a.get("status") == "COMPLETE" and "e_mean_sq" in a]
    best = min(valid, key=lambda a: abs(a["e_mean_sq"] - target_e2)) if valid else None
    matched_variance = best["hidden_variance"] if best else 0.01
    achieved_ratio = (best["e_mean_sq"] / target_e2) if best else None
    within_tolerance = abs(achieved_ratio - 1.0) <= 0.10 if achieved_ratio else False
    _LOG.info("plain-C chosen hidden_variance=%.4g e2_ratio_to_target=%s within_10pct=%s",
               matched_variance, f"{achieved_ratio:.4f}" if achieved_ratio else "n/a", within_tolerance)

    trials = []
    for seed in _SEEDS:
        trial = {"seed": seed, "conditions": {}}
        for name, ambiguous_flag, hidden_variance in (
            ("clean", False, 0.01),
            ("noise_matched_clean", False, matched_variance),
            ("ambiguous", True, 0.01),
        ):
            row = _run_condition(protocol, seed, ambiguous_flag, hidden_variance)
            trial["conditions"][name] = row
            _LOG.info("seed=%d %-20s status=%-13s weight_var=%s", seed, name, row["status"],
                      )
            _LOG.info("  weight_var=%s e2=%s", row.get("weight_variance"), row.get("e_mean_sq"))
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
    _LOG.info("plain-C HEADLINE: mean ratio(amb/nmc)=%s amb_sigma2/mean(W_true^2)=%s",
              f"{np.mean(ratios):.4f}" if ratios else "n/a",
              f"{np.mean(sigma2_over_true):.4f}" if sigma2_over_true else "n/a")
    return {
        "calibration_target_e2": target_e2, "calibration_attempts": attempts,
        "chosen_hidden_variance": matched_variance, "achieved_e2_ratio_to_target": achieved_ratio,
        "within_10pct_tolerance": within_tolerance, "trials": trials,
        "summary": {"mean_ambiguous_over_noise_matched_ratio": float(np.mean(ratios)) if ratios else None,
                    "mean_ambiguous_sigma2_over_mean_true_w2": float(np.mean(sigma2_over_true)) if sigma2_over_true else None},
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
