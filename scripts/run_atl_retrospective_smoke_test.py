"""Run a small ATL retrospective model-training/application smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aqdatafusion import run_aqdatafusion


CONFIG = "config/testing_config.yaml"
START = "2026-12-02T18:30:00Z"
END = "2026-12-07T18:30:00Z"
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


def main() -> None:
    training_result = run_aqdatafusion(
        CONFIG,
        mode="model_training",
        start_time=START,
        end_time=END,
        source_keys=SOURCES,
        force_fit=True,
        training_options={"epochs": 10},
    )
    if training_result.get("status") != "model_trained":
        raise RuntimeError(training_result)

    configuration = training_result["configuration"]
    output_directory = (
        Path(configuration["filepaths"]["working"]["predictions_directory"])
        / "retrospective_convnp"
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    loaders = training_result["task_loaders"]
    dates = training_result["training_dates"]
    task_time = pd.Timestamp(dates[0]).tz_localize(None)
    task = loaders.training(
        task_time,
        context_sampling=loaders.training_context_sampling,
        target_sampling=loaders.training_target_sampling,
        split_frac=0.8,
    )
    task_summary = {
        "time": str(task_time),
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
    (output_directory / "task_example.json").write_text(
        json.dumps(task_summary, indent=2, default=str), encoding="utf-8"
    )

    result = training_result["training"]
    figure, axis = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(result.losses) + 1)
    axis.plot(epochs, result.losses, marker="o", label="training")
    axis.plot(epochs, result.validation_losses, marker="o", label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("ConvNP loss")
    axis.set_title("ATL retrospective training")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "training_loss.png", dpi=150)
    plt.close(figure)

    application_result = run_aqdatafusion(
        CONFIG,
        mode="model_application",
        start_time=START,
        end_time=END,
        source_keys=SOURCES,
        application_options={"filename": "atl_retrospective_predictions.nc"},
    )
    if application_result.get("status") != "model_applied":
        raise RuntimeError(application_result)
    print(json.dumps({
        "task_example": str(output_directory / "task_example.json"),
        "training_loss": str(output_directory / "training_loss.png"),
        "prediction_netcdf": str(application_result["output_path"]),
        "model_directory": str(training_result["model_directory"]),
    }, indent=2))


def _shape(value):
    if isinstance(value, tuple):
        return [_shape(item) for item in value]
    shape = getattr(value, "shape", None)
    return list(shape) if shape is not None else str(type(value).__name__)


if __name__ == "__main__":
    main()
