"""Run a small ATL multi-lead forecasting smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aqdatafusion import run_aqdatafusion


CONFIG = "config/testing_config.yaml"
START = "2026-12-02T18:30:00Z"
END = "2026-12-07T18:30:00Z"
LEAD_TIMES_HOURS = [1, 6, 40]
SOURCES = [
    "ground_monitors",
    "GEOS-CF",
    "TROPOMI",
    "VIIRS",
    "PACE",
    "TEMPO_NO2",
    "TEMPO_O3",
    "GOES-ABI",
    "land_cover",
]
FORECAST_FILENAME = "atl_multi_lead_predictions.nc"


def main() -> None:
    training_result = run_aqdatafusion(
        CONFIG,
        mode="forecast_training",
        start_time=START,
        end_time=END,
        source_keys=SOURCES,
        force_fit=True,
        training_options={
            "lead_times_hours": LEAD_TIMES_HOURS,
            "epochs": 10,
        },
    )
    if training_result.get("status") != "forecast_models_trained":
        raise RuntimeError(
            f"{training_result.get('status')}: {training_result.get('errors', training_result.get('message'))}"
        )

    configuration = training_result["configuration"]
    predictions_directory = Path(
        configuration["filepaths"]["working"]["predictions_directory"]
    )
    summaries = {}
    figures = {}
    for lead in LEAD_TIMES_HOURS:
        output_directory = predictions_directory / f"convnp_lead_{lead}h"
        output_directory.mkdir(parents=True, exist_ok=True)

        loaders = training_result["task_loaders"][lead]
        dates = training_result["initialization_dates"][lead]
        task_time = pd.Timestamp(dates[0]).tz_localize(None)
        task = loaders.training(
            task_time,
            context_sampling=loaders.training_context_sampling,
            target_sampling=loaders.training_target_sampling,
            split_frac=0.8,
        )
        task_summary = {
            "lead_time_hours": lead,
            "initialization_time": str(task_time),
            "context_delta_t": list(loaders.training.context_delta_t),
            "target_delta_t": list(loaders.training.target_delta_t),
            "context_variable_ids": [
                list(values) for values in loaders.training.context_var_IDs_and_delta_t
            ],
            "target_variable_ids": [
                list(values) for values in loaders.training.target_var_IDs_and_delta_t
            ],
            "context_shapes": [
                {"X": _shape(x), "Y": _shape(y)}
                for x, y in zip(task["X_c"], task["Y_c"])
            ],
            "target_shapes": [
                {"X": _shape(x), "Y": _shape(y)}
                for x, y in zip(task["X_t"], task["Y_t"])
            ],
        }
        task_path = output_directory / "task_example.json"
        task_path.write_text(
            json.dumps(task_summary, indent=2, default=str), encoding="utf-8"
        )
        summaries[lead] = task_path

        result = training_result["training"][lead]
        figure, axis = plt.subplots(figsize=(8, 5))
        epochs = range(1, len(result.losses) + 1)
        axis.plot(epochs, result.losses, marker="o", label="training")
        axis.plot(epochs, result.validation_losses, marker="o", label="validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("ConvNP loss")
        axis.set_title(f"ATL lead-{lead} h forecast training")
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        loss_path = output_directory / "training_loss.png"
        figure.savefig(loss_path, dpi=150)
        plt.close(figure)
        figures[lead] = loss_path

    application_result = run_aqdatafusion(
        CONFIG,
        mode="model_forecasting",
        start_time=START,
        end_time=END,
        source_keys=SOURCES,
        application_options={
            "lead_times_hours": LEAD_TIMES_HOURS,
            "filename": FORECAST_FILENAME,
        },
    )
    if application_result.get("status") != "forecasts_generated":
        raise RuntimeError(
            f"{application_result.get('status')}: {application_result.get('errors', application_result.get('message'))}"
        )

    dataset = application_result["dataset"]
    produced_leads = [int(value) for value in dataset["forecast_lead_hours"].values]
    if produced_leads != LEAD_TIMES_HOURS:
        raise RuntimeError(
            f"expected forecast leads {LEAD_TIMES_HOURS}, got {produced_leads}"
        )

    print(json.dumps({
        "lead_times_hours": LEAD_TIMES_HOURS,
        "task_examples": {str(lead): str(path) for lead, path in summaries.items()},
        "training_losses": {str(lead): str(path) for lead, path in figures.items()},
        "forecast_netcdf": str(application_result["output_path"]),
        "model_directories": {
            str(lead): str(path)
            for lead, path in training_result["model_directories"].items()
        },
    }, indent=2))


def _shape(value):
    if isinstance(value, tuple):
        return [_shape(item) for item in value]
    shape = getattr(value, "shape", None)
    return list(shape) if shape is not None else str(type(value).__name__)


if __name__ == "__main__":
    main()
