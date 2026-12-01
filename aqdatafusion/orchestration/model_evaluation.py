"""Retrospective model-application orchestration without metric calculation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from aqdatafusion.data_conditioning import (
    build_task_loaders,
    load_and_align_sources,
    run_conditioning,
)
from aqdatafusion.data_management import DatabaseManager
from aqdatafusion.forecasting import ConvNPWrapper
from aqdatafusion.validation.baselines import (
    geos_cf_baseline,
    nearest_monitor_baseline,
)

from .model_training import _cv_options, _model_directory, _partition_times


def run_model_evaluation(
    configuration: Mapping[str, Any],
    start_time: Any,
    end_time: Any,
    *,
    source_keys: Optional[Sequence[str]] = None,
    cv_strategy: Optional[Mapping[str, Any]] = None,
    manager: Any = None,
    force_fit: bool = False,
    evaluation_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Apply one saved retrospective model fold and save prediction records."""

    manager = manager or DatabaseManager(configuration)
    split_options = _cv_options(cv_strategy)
    conditioned = run_conditioning(
        configuration,
        source_keys=source_keys,
        manager=manager,
        start_time=start_time,
        end_time=end_time,
        force_fit=force_fit,
        **split_options,
    )
    loaders = build_task_loaders(
        conditioned, configuration, fill_missing_targets=True
    )
    fold_id = conditioned.metadata.get("processor_fold_id")
    model_directory = _model_directory(configuration, fold_id)
    runner = ConvNPWrapper(conditioned.processor, loaders, configuration)
    runner.load(model_directory)
    if loaders.testing.aux_at_targets is not None:
        test_dates = list(
            pd.DatetimeIndex(
                pd.to_datetime(loaders.testing.aux_at_targets.time.values, utc=True)
            )
        )
    else:
        test_dates = _partition_times(conditioned.testing["ground_monitors"])
    if not test_dates:
        raise ValueError("the selected split produced no testing timestamps")

    options = dict(evaluation_options or {})
    n_samples = int(options.get("n_samples", 0)) if options.get("sample_posterior", False) else 0
    if n_samples < 0:
        raise ValueError("evaluation_options.n_samples must not be negative")
    seed = int(options.get("seed", 0))
    include_baselines = bool(options.get("include_baselines", True))
    tasks = runner.testing_tasks(test_dates)
    target_ids = list(loaders.testing.target_var_IDs[0])
    variables = [_unprefixed_monitor_variable(value) for value in target_ids]
    baseline_ground = _baseline_monitor_data(
        conditioned,
        manager,
        configuration,
        start_time,
        end_time,
        source_keys,
    )
    records: list[pd.DataFrame] = []
    for task_index, (task, date) in enumerate(zip(tasks, test_dates)):
        if not task["Y_t"] or task["Y_t"][0].shape[-1] == 0:
            continue
        coordinates = conditioned.processor.map_coord_array(task["X_t"][0], unnorm=True)
        predictions = runner.predict(
            task,
            X_t=coordinates,
            n_samples=n_samples,
            seed=seed + task_index,
        )
        times = [date] * len(coordinates[0])
        for variable_index, (target_id, variable) in enumerate(zip(target_ids, variables)):
            truth = _truth_values(
                conditioned.raw_testing.get("ground_monitors"),
                times,
                coordinates[0],
                coordinates[1],
                target_id,
            )
            prediction = predictions[target_id]
            frame = pd.DataFrame(
                {
                    "time": times,
                    "lat": coordinates[0],
                    "lon": coordinates[1],
                    "variable": variable,
                    "truth": _values(prediction, truth),
                    "model_mean": _values(prediction, prediction["mean"]),
                    "model_std": _values(prediction, prediction["std"]),
                }
            )
            if include_baselines:
                frame["baseline_geos_cf"] = geos_cf_baseline(
                    conditioned.raw_testing.get("GEOS-CF"),
                    times,
                    coordinates[0],
                    coordinates[1],
                    variable,
                ) if conditioned.raw_testing.get("GEOS-CF") is not None else np.nan
                frame["baseline_nearest_monitor"] = nearest_monitor_baseline(
                    baseline_ground,
                    times,
                    coordinates[0],
                    coordinates[1],
                    variable,
                )
            for sample_index in range(n_samples):
                frame[f"model_sample_{sample_index}"] = _values(
                    prediction, prediction[f"sample_{sample_index}"]
                )
            records.append(frame)

    predictions_frame = (
        pd.concat(records, ignore_index=True)
        if records
        else pd.DataFrame(
            columns=["time", "lat", "lon", "variable", "truth", "model_mean", "model_std"]
        )
    )
    output_directory = _output_directory(configuration, fold_id)
    output_directory.mkdir(parents=True, exist_ok=True)
    prediction_path = output_directory / "predictions.csv"
    predictions_frame.to_csv(prediction_path, index=False)
    return {
        "status": "model_evaluated",
        "conditioning": conditioned,
        "task_loaders": loaders,
        "predictions": predictions_frame,
        "prediction_path": prediction_path,
        "model_directory": model_directory,
        "cv_strategy": dict(cv_strategy or {}),
        "sample_posterior": n_samples > 0,
        "n_samples": n_samples,
    }


def _unprefixed_monitor_variable(value: str) -> str:
    prefix = "ground_monitors_"
    return value[len(prefix) :] if value.startswith(prefix) else value


def _values(prediction: Any, value: Any) -> np.ndarray:
    if hasattr(value, "values"):
        value = value.values
    return np.asarray(value, dtype=float).reshape(-1)


def _baseline_monitor_data(
    conditioned: Any,
    manager: Any,
    configuration: Mapping[str, Any],
    start_time: Any,
    end_time: Any,
    source_keys: Optional[Sequence[str]],
) -> pd.DataFrame:
    if configuration.get("aqdatafusion", {}).get("inputs", {}).get(
        "ground_monitors", {}
    ).get("use_as_context", False) and conditioned.raw_testing_context.get(
        "ground_monitors"
    ) is not None:
        return conditioned.raw_testing_context["ground_monitors"]
    aligned = load_and_align_sources(
        manager,
        ["ground_monitors"],
        start_time=start_time,
        end_time=end_time,
        target_frequency="1h",
        mode="retrospective",
    )
    return aligned["ground_monitors"]


def _truth_values(
    data: Any,
    times: Sequence[Any],
    latitude: Sequence[float],
    longitude: Sequence[float],
    variable: str,
) -> np.ndarray:
    """Look up original monitor truth without requiring complete pollutant rows."""

    if not isinstance(data, pd.DataFrame):
        return np.full(len(latitude), np.nan, dtype=float)
    frame = data.reset_index() if isinstance(data.index, pd.MultiIndex) else data.copy()
    column = variable if variable in frame.columns else f"ground_monitors_{_unprefixed_monitor_variable(variable)}"
    if column not in frame.columns or not {"time", "lat", "lon"}.issubset(frame.columns):
        return np.full(len(latitude), np.nan, dtype=float)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame[column] = pd.to_numeric(frame[column], errors="coerce")
    values = []
    for timestamp, lat, lon in zip(times, latitude, longitude):
        candidates = frame[
            (frame["time"] == pd.Timestamp(timestamp))
            & frame[column].notna()
            & frame["lat"].notna()
            & frame["lon"].notna()
        ]
        if candidates.empty:
            values.append(np.nan)
            continue
        distance = (candidates["lat"] - float(lat)) ** 2 + (
            candidates["lon"] - float(lon)
        ) ** 2
        index = distance.idxmin()
        if float(distance.loc[index]) > 1.0e-8:
            values.append(np.nan)
        else:
            values.append(float(candidates.loc[index, column]))
    return np.asarray(values, dtype=float)


def _output_directory(configuration: Mapping[str, Any], fold_id: Any) -> Path:
    directory = configuration.get("filepaths", {}).get("working", {}).get(
        "validation_directory"
    )
    if not directory:
        raise KeyError("filepaths.working.validation_directory is required")
    name = "predictions" if fold_id is None else f"predictions_fold_{fold_id}"
    return Path(str(directory)).expanduser() / name


__all__ = ["run_model_evaluation"]
