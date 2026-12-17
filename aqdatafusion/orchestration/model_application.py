"""Apply a saved retrospective DeepSensor model on a regular target grid."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from aqdatafusion.data_conditioning import (
    engineer_satellite_features,
    load_and_align_sources,
    select_geos_cf_analysis,
)
from aqdatafusion.data_conditioning.processor import DataProcessorManager
from aqdatafusion.data_conditioning.task_loaders import (
    TaskLoaderBundle,
    _build_time_auxiliary_data,
    _contains_variable,
    _output_variables,
    _select_variables,
    _task_loader_factory,
    time_frequency,
)
from aqdatafusion.data_management import DatabaseManager
from aqdatafusion.forecasting import ConvNPWrapper

from .model_training import _cv_options, _model_directory


def run_model_application(
    configuration: Mapping[str, Any],
    start_time: Any,
    end_time: Any,
    *,
    source_keys: Optional[Sequence[str]] = None,
    cv_strategy: Optional[Mapping[str, Any]] = None,
    manager: Any = None,
    application_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Apply a saved model to aligned context data and a regular lat/lon grid.

    The target grid is generated from the region bounds and output-grid
    resolution unless overridden in ``application_options``.  No monitor
    observations are required at target locations; the target values are
    placeholders used only to construct the DeepSensor task, while ``X_t`` is
    replaced with the requested grid during prediction.
    """

    if start_time is None or end_time is None:
        raise ValueError("model application requires start_time and end_time")
    options = dict(application_options or {})
    manager = manager or DatabaseManager(configuration)
    aligned = load_and_align_sources(
        manager,
        source_keys,
        start_time=start_time,
        end_time=end_time,
        target_frequency=str(options.get("frequency", "1h")),
        mode="retrospective",
    )
    if "GEOS-CF" in aligned:
        aligned["GEOS-CF"] = select_geos_cf_analysis(aligned["GEOS-CF"])
    if not aligned:
        raise ValueError("no enabled context sources were available")
    # Recreate the in-memory source feature schema needed by the trained model.
    # Feature-statistic persistence is a follow-up forecasting concern; for
    # retrospective application, the requested application interval supplies
    # the available source history for these auxiliary features.
    aligned, _ = engineer_satellite_features(
        aligned,
        aligned,
        mode="retrospective",
        time_names={
            key: configuration.get("input_data", {}).get("datasets", {})
            .get(key, {}).get("coordinate_names", {}).get("time", "time")
            for key in aligned
        },
    )

    fold_id = options.get("model_fold_id", _fold_id(cv_strategy))
    processor_manager = DataProcessorManager(configuration)
    processor = processor_manager.load(fold_id=fold_id)
    context_data = processor_manager.transform(processor, aligned)
    times = _reference_times(context_data, start_time, end_time, options)
    latitude, longitude = _target_axes(configuration, options)
    target_grid = _target_grid(times, latitude, longitude, configuration)
    mapped_target_grid = processor.map_coords(target_grid)
    prediction_grid = target_grid.isel(time=0, drop=True)
    loaders = _application_loaders(
        context_data, mapped_target_grid, configuration, times
    )

    model_directory = _model_directory(configuration, fold_id)
    runner = ConvNPWrapper(processor, loaders, configuration)
    runner.load(model_directory)
    n_samples = int(options.get("n_samples", 0)) if options.get("sample_posterior", False) else 0
    if n_samples < 0:
        raise ValueError("application_options.n_samples must not be negative")
    seed = int(options.get("seed", 0))
    task_loader = loaders.testing
    sampling = loaders.testing_context_sampling
    output: dict[str, list[xr.DataArray]] = {}
    target_ids = list(task_loader.target_var_IDs[0])
    for task_index, timestamp in enumerate(times):
        task = task_loader(
            _task_time(timestamp),
            context_sampling=sampling,
            target_sampling="all",
        )
        prediction_options = {
            "X_t": prediction_grid,
            "resolution_factor": 1,
        }
        if n_samples:
            prediction_options.update(n_samples=n_samples, seed=seed + task_index)
        prediction = runner.predict(task, **prediction_options)
        for target_id in target_ids:
            variable = _unprefixed_variable(target_id)
            for statistic in ("mean", "std"):
                # Standard deviations are scale-only; the mean offset is not applied.
                values = processor_manager.unnormalise_values(
                    processor,
                    target_id,
                    prediction[target_id][statistic].values,
                    add_offset=statistic == "mean",
                )
                output.setdefault(f"{variable}_{statistic}", []).append(
                    xr.DataArray(
                        np.asarray(values, dtype=float).reshape(len(latitude), len(longitude)),
                        dims=("lat", "lon"),
                        coords={"lat": latitude, "lon": longitude},
                        name=f"{variable}_{statistic}",
                    ).expand_dims(time=[pd.Timestamp(timestamp).tz_localize(None)])
                )
            for sample_index in range(n_samples):
                values = processor_manager.unnormalise_values(
                    processor,
                    target_id,
                    prediction[target_id][f"sample_{sample_index}"].values,
                )
                output.setdefault(f"{variable}_sample_{sample_index}", []).append(
                    xr.DataArray(
                        np.asarray(values, dtype=float).reshape(len(latitude), len(longitude)),
                        dims=("lat", "lon"),
                        coords={"lat": latitude, "lon": longitude},
                        name=f"{variable}_sample_{sample_index}",
                    ).expand_dims(time=[pd.Timestamp(timestamp).tz_localize(None)])
                )

    if not output:
        raise ValueError("model application produced no predictions")
    dataset = xr.merge(
        [xr.concat(values, dim="time").sortby("time") for values in output.values()],
        compat="override",
    )
    output_directory = _output_directory(configuration, fold_id)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / str(options.get("filename", "predictions.nc"))
    dataset.to_netcdf(output_path)
    return {
        "status": "model_applied",
        "dataset": dataset,
        "output_path": output_path,
        "model_directory": model_directory,
        "cv_strategy": dict(cv_strategy or {}),
        "n_samples": n_samples,
        "times": times,
        "latitude": latitude,
        "longitude": longitude,
    }


def _application_loaders(
    context_data: Mapping[str, Any],
    target_grid: xr.Dataset,
    configuration: Mapping[str, Any],
    times: pd.DatetimeIndex,
) -> TaskLoaderBundle:
    factory = _task_loader_factory()
    outputs = _output_variables(configuration)
    ground_enabled = bool(
        configuration.get("aqdatafusion", {}).get("inputs", {})
        .get("ground_monitors", {}).get("use_as_context", False)
    )
    context = []
    sampling = []
    context_keys = []
    if ground_enabled and "ground_monitors" in context_data:
        context.append(_select_variables(
            context_data["ground_monitors"], outputs, "application ground-monitor context"
        ))
        sampling.append("all")
        context_keys.append("ground_monitors")
    for source_key, data in context_data.items():
        if source_key == "ground_monitors":
            continue
        context.append(data)
        sampling.append("all")
        context_keys.append(source_key)
    missing = [name for name in outputs if not _contains_variable(target_grid, name)]
    if missing:
        raise ValueError(f"application target grid is missing variables: {missing}")
    aux = _build_time_auxiliary_data(
        times, {
            str(feature).lower()
            for feature in configuration.get("aqdatafusion", {})
            .get("feature_engineering", {}).get("additional_features", [])
        }
    )
    loader = factory(
        context=context,
        target=target_grid[outputs],
        aux_at_targets=aux,
        time_freq=time_frequency(configuration),
    )
    from aqdatafusion.data_conditioning.task_loaders import _remove_redundant_zero_delta_ids
    _remove_redundant_zero_delta_ids(loader)
    return TaskLoaderBundle(
        training=loader,
        testing=loader,
        training_context_sampling=sampling,
        testing_context_sampling=sampling,
        training_target_sampling="all",
        testing_target_sampling="all",
        links=None,
        training_aux_at_targets=aux,
        testing_aux_at_targets=aux,
        context_source_keys=context_keys,
    )


def _target_grid(
    times: pd.DatetimeIndex,
    latitude: np.ndarray,
    longitude: np.ndarray,
    configuration: Mapping[str, Any],
) -> xr.Dataset:
    outputs = _output_variables(configuration)
    values = np.zeros((len(times), len(latitude), len(longitude)), dtype=float)
    return xr.Dataset(
        {
            name: (("time", "lat", "lon"), values.copy())
            for name in outputs
        },
        coords={"time": times.tz_localize(None), "lat": latitude, "lon": longitude},
    )


def _target_axes(
    configuration: Mapping[str, Any], options: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    bounds = configuration.get("region", {}).get("bounds", {})
    resolution = float(
        options.get(
            "resolution_degrees",
            configuration.get("region", {}).get("output_grid", {})
            .get("resolution_degrees"),
        )
    )
    if resolution <= 0:
        raise ValueError("application output resolution must be positive")
    latitude_bounds = options.get("latitude_bounds", bounds.get("latitude"))
    longitude_bounds = options.get("longitude_bounds", bounds.get("longitude"))
    if not latitude_bounds or not longitude_bounds:
        raise ValueError("region bounds or application latitude/longitude bounds are required")
    return (
        _axis(float(latitude_bounds[0]), float(latitude_bounds[1]), resolution),
        _axis(float(longitude_bounds[0]), float(longitude_bounds[1]), resolution),
    )


def _axis(start: float, stop: float, step: float) -> np.ndarray:
    count = int(np.floor((stop - start) / step + 1e-9))
    values = start + step * np.arange(count + 1)
    if values[-1] < stop - 1e-8:
        values = np.append(values, stop)
    return values


def _reference_times(
    data: Mapping[str, Any], start_time: Any, end_time: Any, options: Mapping[str, Any]
) -> pd.DatetimeIndex:
    start = _utc(start_time)
    end = _utc(end_time)
    available: list[pd.DatetimeIndex] = []
    for source in data.values():
        if isinstance(source, xr.Dataset) and "time" in source.coords:
            available.append(pd.DatetimeIndex(pd.to_datetime(source.time.values, utc=True)))
        elif isinstance(source, pd.DataFrame):
            if isinstance(source.index, pd.MultiIndex) and "time" in source.index.names:
                values = source.index.get_level_values("time")
            elif "time" in source.columns:
                values = source["time"]
            else:
                continue
            available.append(pd.DatetimeIndex(pd.to_datetime(values, utc=True)))
    if available:
        times = available[0].unique().sort_values()
        return times[(times >= start) & (times < end)]
    frequency = pd.Timedelta(str(options.get("frequency", "1h")))
    return pd.date_range(start, end, freq=frequency, inclusive="left")


def _utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _task_time(value: Any) -> pd.Timestamp:
    return _utc(value).tz_localize(None)


def _fold_id(strategy: Optional[Mapping[str, Any]]) -> Any:
    options = _cv_options(strategy)
    from aqdatafusion.data_conditioning.workflow import _processor_fold_id

    return _processor_fold_id(
        options.get("temporal_folds"), options.get("temporal_fold"),
        options.get("spatial_folds"), options.get("spatial_fold"),
    )


def _output_directory(configuration: Mapping[str, Any], fold_id: Any) -> Path:
    base = configuration.get("filepaths", {}).get("working", {}).get("predictions_directory")
    if not base:
        raise KeyError("filepaths.working.predictions_directory is required")
    name = "convnp" if fold_id is None else f"convnp_fold_{fold_id}"
    return Path(str(base)).expanduser() / name


def _unprefixed_variable(value: str) -> str:
    for prefix in ("ground_monitors_", "GEOS-CF_", "GEOS-CF_"):
        if value.startswith(prefix):
            return value[len(prefix):]
    return value


__all__ = ["run_model_application"]
