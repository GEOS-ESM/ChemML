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
from aqdatafusion.data_conditioning.task_loaders import (
    _remove_redundant_zero_delta_ids,
    _task_loader_factory,
    time_frequency,
)
from aqdatafusion.data_management import DatabaseManager
from aqdatafusion.forecasting import ConvNPWrapper
from aqdatafusion.forecasting.convnp import _task_date
from aqdatafusion.validation.baselines import (
    geos_cf_baseline,
    nearest_monitor_baseline,
)

from .model_training import _cv_options, _model_directory, _partition_times

# Placeholder for missing target values; DeepSensor does not read target values
# at prediction time, and the mask restores the original missing entries.
_FILL_VALUE = 0.0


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
    loaders = build_task_loaders(conditioned, configuration)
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
    target_ids = list(loaders.testing.target_var_IDs[0])
    variables = [_unprefixed_monitor_variable(value) for value in target_ids]
    # DeepSensor drops every row with any missing target value, which removes
    # all rows when no site reports every pollutant at once. The NaN mask is
    # recorded, the target is filled, and the mask is re-applied to the records.
    # The filled target is also bound to the model so that predictions are
    # sliced at the testing times rather than the training loader's times.
    filled_loader, observed_mask = _masked_testing_loader(
        loaders.testing, configuration, target_ids, conditioned.processor
    )
    runner.model.task_loader = filled_loader
    tasks = [
        filled_loader(
            _task_date(date),
            context_sampling=loaders.testing_context_sampling,
            target_sampling="all",
        )
        for date in test_dates
    ]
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
        coordinates = conditioned.processor.map_coord_array(task["X_t"][0], unnorm=True)
        predictions = runner.predict(
            task,
            X_t=coordinates,
            n_samples=n_samples,
            seed=seed + task_index,
        )
        times = [date] * len(coordinates[0])
        for variable_index, (target_id, variable) in enumerate(zip(target_ids, variables)):
            observed = _observed_rows(observed_mask, date, coordinates, target_id)
            if not observed.any():
                continue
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
            records.append(frame.loc[observed].reset_index(drop=True))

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


def _masked_testing_loader(
    testing: Any,
    configuration: Mapping[str, Any],
    target_ids: Sequence[str],
    processor: Any,
) -> tuple[Any, pd.DataFrame]:
    """Return a testing loader whose target has no missing values.

    Missing pollutant values are replaced with ``_FILL_VALUE`` so DeepSensor
    keeps every row. The returned mask records which original values were
    observed, so the filled predictions can be restricted afterwards. The
    filled values never reach the predictions because DeepSensor does not use
    target values at prediction time.
    """

    target = testing.target[0]
    observed_mask = target[list(target_ids)].notna()
    # Match sites in the same unnormalised lat/lon space as the predictions.
    lat_lon = processor.map_coord_array(
        np.array(
            [
                observed_mask.index.get_level_values("x1"),
                observed_mask.index.get_level_values("x2"),
            ]
        ),
        unnorm=True,
    )
    observed_mask.index = pd.MultiIndex.from_arrays(
        [observed_mask.index.get_level_values("time"), lat_lon[0], lat_lon[1]],
        names=["time", "lat", "lon"],
    )
    filled_target = target.fillna(_FILL_VALUE)
    factory = _task_loader_factory()
    loader = factory(
        context=testing.context,
        target=filled_target,
        aux_at_targets=testing.aux_at_targets,
        time_freq=time_frequency(configuration),
    )
    _remove_redundant_zero_delta_ids(loader)
    return loader, observed_mask


def _observed_rows(
    observed_mask: pd.DataFrame,
    date: Any,
    coordinates: Sequence[Any],
    target_id: str,
) -> np.ndarray:
    """Flag the prediction locations whose original target value was observed."""

    timestamp = pd.Timestamp(date)
    count = len(coordinates[0])
    if observed_mask.empty or target_id not in observed_mask.columns:
        return np.zeros(count, dtype=bool)
    mask = observed_mask[target_id]
    times = pd.DatetimeIndex(pd.to_datetime(mask.index.get_level_values("time"), utc=True))
    at_time = mask[times == pd.Timestamp(timestamp).tz_localize(None).tz_localize("UTC")]
    flags = np.zeros(count, dtype=bool)
    if at_time.empty:
        return flags
    site_lat = at_time.index.get_level_values("lat").to_numpy(dtype=float)
    site_lon = at_time.index.get_level_values("lon").to_numpy(dtype=float)
    values = at_time.to_numpy(dtype=bool)
    for index, (lat, lon) in enumerate(zip(coordinates[0], coordinates[1])):
        nearest = int(np.argmin((site_lat - float(lat)) ** 2 + (site_lon - float(lon)) ** 2))
        flags[index] = bool(values[nearest])
    return flags
