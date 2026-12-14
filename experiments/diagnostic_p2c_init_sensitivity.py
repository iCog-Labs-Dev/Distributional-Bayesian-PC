from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

import experiments.diagnostic_ambiguous_regression_v2 as amb
import experiments.diagnostic_estep_variance_ablation as dva
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
OUTPUT_PATH = Path("runs/diagnostics/p2c_init_sensitivity/results.json")


def _lr_config(config):
    return replace(config, update=replace(config.update, hidden_mean_learning_rate=_MEAN_LR))


def run() -> dict:
    protocol = lg._Protocol()
    infer = make_estep(_BETA, closed_form=True)
    rows = {}
    for name, ambiguous, hidden_variance in (
        ("noise_matched_clean", False, 6.0),
        ("ambiguous", True, 0.01),
    ):
        for init_label, init_log_variance in (
            ("init_at_prior_log(1.0)", math.log(protocol.prior_std ** 2)),
            ("init_at_log(0.01)", math.log(0.01)),
        ):
            base_config = lg._build_bpcn_config(amb._SPEC, protocol)
            config = _lr_config(replace(base_config, model=replace(base_config.model, initial_weight_log_variance=init_log_variance)))
            target_variance = lg._resolve_target_variance(amb._SPEC, protocol)
            data = amb._make_dataset(protocol, 0, ambiguous, hidden_variance)
            batches = lg._batches(data, target_variance, protocol)
            network, status, epochs = dva.train(infer, config, amb._SPEC, batches, protocol)
            row = {"status": status, "epochs": epochs}
            if status != "NON_FINITE":
                row.update(amb._measure(network, config, protocol, batches))
            rows[(name, init_label)] = row
            _LOG.info(
                "%-20s %-25s status=%-13s epochs=%4d weight_var=%s e2=%s",
                name, init_label, status, epochs,
                f"{row.get('weight_variance'):.6g}" if "weight_variance" in row else "n/a",
                f"{row.get('e_mean_sq'):.5g}" if "e_mean_sq" in row else "n/a",
            )

    verdicts = {}
    for name in ("noise_matched_clean", "ambiguous"):
        from_prior = rows[(name, "init_at_prior_log(1.0)")]
        from_low = rows[(name, "init_at_log(0.01)")]
        if "weight_variance" in from_prior and "weight_variance" in from_low:
            close = abs(from_prior["weight_variance"] - from_low["weight_variance"]) / from_prior["weight_variance"] < 0.10
            verdicts[name] = "GENUINE_FIXED_POINT" if close else "INITIALIZATION_DEPENDENT_PREMATURE_CONVERGENCE_CONFIRMED"
            _LOG.info(
                "%-20s: from prior-init=%.6g, from low-init=%.6g -> %s",
                name, from_prior["weight_variance"], from_low["weight_variance"], verdicts[name],
            )

    return {"rows": {f"{k[0]}|{k[1]}": v for k, v in rows.items()}, "verdicts": verdicts}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
