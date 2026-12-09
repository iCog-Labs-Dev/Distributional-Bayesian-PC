from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import experiments.diagnostic_soft_penalty_generalization as dsg
import experiments.linear_gaussian as lg
from experiments.diagnostic_estep_soft_penalty import make_estep
from experiments._artifacts import atomic_write_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
_LOG = logging.getLogger(__name__)

_BETA = 2.0
_MEAN_LR = 0.01
OUTPUT_PATH = Path("runs/diagnostics/p2c_twelve_cell_4000/results.json")


def run() -> dict:
    protocol = replace(lg._Protocol(), max_epochs=4000)
    infer = make_estep(_BETA, closed_form=True)
    cells = {}
    per_cell = []
    for case in lg._CASES:
        for output_variance in protocol.output_residual_variances:
            for target_mode in lg._TARGET_VARIANCE_MODES:
                spec = lg.CellSpec("B_hidden", case, output_variance, target_mode)
                base_config = lg._build_bpcn_config(spec, protocol)
                config = replace(base_config, update=replace(base_config.update, hidden_mean_learning_rate=_MEAN_LR))
                data = lg._make_dataset(spec, protocol)
                target_variance = lg._resolve_target_variance(spec, protocol)
                result = dsg.train_cell(infer, config, spec, data, target_variance, protocol)
                cells[spec.cell_id] = result
                per_cell.append({
                    "cell_id": spec.cell_id, "status": result.status, "epochs": result.epochs,
                    "relative_mean_error": result.metrics.relative_mean_error if result.metrics else None,
                    "relative_variance_error": result.metrics.relative_variance_error if result.metrics else None,
                    "coverage_95": result.metrics.coverage_95 if result.metrics else None,
                    "weight_variance_ratio": result.metrics.weight_variance_ratio if result.metrics else None,
                })
                _LOG.info(
                    "%-45s status=%-13s epochs=%5d ratio=%s",
                    spec.cell_id, result.status, result.epochs,
                    f"{per_cell[-1]['weight_variance_ratio']:.4g}" if per_cell[-1]["weight_variance_ratio"] else "n/a",
                )

    gates = lg._evaluate_gates(cells, protocol)
    classification = lg._classify(gates, cells, protocol)
    _LOG.info("12-cell (max_epochs=4000) classification: %s -- %s", classification["status"], classification["summary"])
    return {"per_cell": per_cell, "gates": gates["B_hidden"], "classification": classification}


def save_result(result, path: Path = OUTPUT_PATH) -> Path:
    atomic_write_json(path, result)
    return path


def main() -> None:
    result = run()
    destination = save_result(result)
    _LOG.info("saved diagnostic result to %s", destination)


if __name__ == "__main__":
    main()
