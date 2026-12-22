"""Apply lead-specific DeepSensor models at forecast initialization times."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from aqdatafusion.data_conditioning import engineer_satellite_features, load_and_align_sources
from aqdatafusion.data_conditioning.processor import DataProcessorManager
from aqdatafusion.data_conditioning.task_loaders import (
    _build_forecast_auxiliary_data,
    _forecast_context,
    _output_variables,
    _configured_auxiliary_features,
    _configured_n_latest,
    _validated_leads,
    forecast_model_lead_day,
    recent_hour_of_day_offset,
    time_frequency,
)
from aqdatafusion.data_management import DatabaseManager
from aqdatafusion.forecasting import ConvNPWrapper

from .model_forecasting_helpers import forecast_model_directory
from .model_application import _output_directory, _target_axes, _target_grid
from aqdatafusion.utils.time import utc as _utc


def run_model_forecasting(
    configuration: Mapping[str, Any],
    start_time: Any,
    end_time: Any,
    *,
    source_keys: Optional[Sequence[str]] = None,
    manager: Any = None,
    forecasting_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Apply saved lead-specific models for initialization times in an interval."""

    options = dict(forecasting_options or {})
    start = _utc(start_time)
    end = _utc(end_time)
    if start >= end:
        raise ValueError("forecasting start_time must precede end_time")
    leads = _validated_leads(
        options.get(
            "lead_times_hours",
            configuration.get("aqdatafusion", {}).get("forecast", {}).get(
                "lead_times_hours", []
            ),
        )
    )
    n_latest = _configured_n_latest(configuration)
    maximum_lead = max(leads)
    context_lookback = min(
        [n_latest]
        + [recent_hour_of_day_offset(lead, n_latest) for lead in leads]
    )
    configured_frequency = time_frequency(configuration)
    frequency = (
        configured_frequency
        if any(character.isdigit() for character in configured_frequency)
        else f"1{configured_frequency}"
    )
    manager = manager or DatabaseManager(configuration)
    aligned = load_and_align_sources(
        manager,
        source_keys,
        start_time=start + pd.Timedelta(hours=context_lookback),
        end_time=end + pd.Timedelta(hours=maximum_lead + 1),
        target_frequency=frequency,
        mode="forecasting",
    )
    if not aligned:
        raise ValueError("no enabled forecast context sources were available")
    aligned, _ = engineer_satellite_features(
        aligned,
        aligned,
        mode="forecasting",
        time_names={
            key: configuration.get("input_data", {}).get("datasets", {})
            .get(key, {}).get("coordinate_names", {}).get("time", "time")
            for key in aligned
        },
    )
    fold_id = options.get("model_fold_id")
    processor_manager = DataProcessorManager(configuration)
    processor = processor_manager.load(fold_id=fold_id)
    context_data = processor_manager.transform(processor, aligned)
    init_times = pd.date_range(start, end, freq=frequency, inclusive="left")
    latitude, longitude = _target_axes(configuration, options)
    outputs = _output_variables(configuration)
    n_samples = int(options.get("n_samples", 0)) if options.get("sample_posterior", False) else 0
    if n_samples < 0:
        raise ValueError("forecasting_options.n_samples must not be negative")
    seed = int(options.get("seed", 0))
    result_parts: list[xr.Dataset] = []

    for lead in leads:
        init_times_for_lead = _available_initialization_times(
            init_times, context_data, lead, n_latest, configuration
        )
        if not len(init_times_for_lead):
            raise ValueError(f"no forecast initialization times have the required context for lead {lead}")
        target_times = init_times_for_lead + pd.Timedelta(hours=lead)
        target_grid = _target_grid(target_times, latitude, longitude, configuration)
        mapped_target_grid = processor.map_coords(target_grid)
        # Use an explicit native-coordinate point array for prediction. This
        # avoids treating the multi-variable target Dataset as a prediction
        # mask while still allowing the TaskLoader to use its gridded target.
        mesh_lat, mesh_lon = np.meshgrid(latitude, longitude, indexing="ij")
        prediction_grid = pd.DataFrame(
            {"lat": mesh_lat.ravel(), "lon": mesh_lon.ravel()}
        ).set_index(["lat", "lon"])
        loader = _application_forecast_loader(
            context_data, mapped_target_grid, configuration, init_times_for_lead, lead
        )
        model_directory = forecast_model_directory(configuration, fold_id, lead)
        runner = ConvNPWrapper(processor, loader, configuration)
        runner.load(model_directory)
        lead_parts: list[xr.Dataset] = []
        for index, initialization in enumerate(init_times_for_lead):
            task = loader.testing(
                _task_time(initialization),
                context_sampling=loader.testing_context_sampling,
                target_sampling="all",
            )
            normalized_points = processor.map_coords(prediction_grid)
            task["X_t"] = [
                normalized_points.reset_index()[["x1", "x2"]].to_numpy().T
            ]
            if loader.testing.aux_at_targets is not None:
                aux = loader.testing.time_slice_variable(
                    loader.testing.aux_at_targets, _task_time(initialization)
                )
                task["Y_t_aux"] = loader.testing.sample_offgrid_aux(
                    task["X_t"][0], aux
                )
            raw_mean = _as_numpy(runner.mean(task))
            raw_std = _as_numpy(runner.model.std(task))
            raw_samples = _draw_grid_samples(runner, task, n_samples, seed + index)
            fields = _grid_fields(
                loader.testing.target_var_IDs[0], raw_mean, raw_std, raw_samples,
                lambda target_id, values, add_offset=True: processor_manager.unnormalise_values(
                    processor, target_id, values, add_offset=add_offset
                ),
                latitude, longitude,
            )
            lead_parts.append(xr.Dataset(fields).expand_dims(time=[target_times[index].tz_localize(None)]))
        result_parts.append(
            xr.concat(lead_parts, dim="time").expand_dims(
                forecast_lead_hours=[lead]
            )
        )

    dataset = xr.concat(result_parts, dim="forecast_lead_hours").sortby("time")
    output_directory = _output_directory(configuration, fold_id)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / str(options.get("filename", "predictions.nc"))
    dataset.to_netcdf(output_path)
    return {
        "status": "forecasts_generated",
        "dataset": dataset,
        "output_path": output_path,
        "model_directories": {
            lead: forecast_model_directory(configuration, fold_id, lead) for lead in leads
        },
    }


def _application_forecast_loader(context_data, target_grid, configuration, init_times, lead):
    from aqdatafusion.data_conditioning.task_loaders import _task_loader_factory

    factory = _task_loader_factory()
    n_latest = _configured_n_latest(configuration)
    n_recent = recent_hour_of_day_offset(lead, n_latest)
    n_lead_model = forecast_model_lead_day(lead)
    output_variables = _output_variables(configuration)
    source_deltas = configuration.get("deepsensor", {}).get("forecast_task_loader", {}).get("source_delta_t", {})
    context, sampling, links, deltas, _ = _forecast_context(
        context_data, context_data, configuration, output_variables,
        n_latest, n_recent, lead, n_lead_model, source_deltas,
        bool(configuration.get("aqdatafusion", {}).get("inputs", {}).get("ground_monitors", {}).get("use_as_context", False)),
    )
    # Operational inference may use all available monitor sites; the split
    # strategy is only needed when constructing linked training tasks.
    sampling = ["all" if value == "split" else value for value in sampling]
    init_aux = _build_forecast_auxiliary_data(
        init_times, lead, _configured_auxiliary_features(configuration)
    )
    loader = factory(
        context=context,
        target=target_grid[output_variables],
        aux_at_targets=init_aux,
        links=None,
        context_delta_t=deltas,
        target_delta_t=lead,
        time_freq=time_frequency(configuration),
    )
    from aqdatafusion.data_conditioning.task_loaders import TaskLoaderBundle
    return TaskLoaderBundle(
        training=loader, testing=loader,
        training_context_sampling=sampling, testing_context_sampling=sampling,
        training_target_sampling="all", testing_target_sampling="all",
        links=None, training_aux_at_targets=init_aux,
        testing_aux_at_targets=init_aux, context_source_keys=[],
    )


def _task_time(value: Any) -> pd.Timestamp:
    timestamp = _utc(value)
    return timestamp.tz_localize(None)


def _unprefixed_variable(value: str) -> str:
    prefix = "ground_monitors_"
    return value[len(prefix):] if value.startswith(prefix) else value


def _as_numpy(value: Any) -> np.ndarray:
    """Convert a NumPy, torch, or array-like prediction to NumPy."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _grid_fields(
    target_ids: Sequence[str],
    raw_mean: np.ndarray,
    raw_std: np.ndarray,
    raw_samples: np.ndarray,
    unnormalise: Any,
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> dict[str, xr.DataArray]:
    """Assemble ``{variable}_mean``, ``_std`` and ``_sample_i`` grid fields.

    ``raw_samples`` has shape ``(n_samples, n_vars, n_points)``; it may be empty
    when no posterior samples were requested. Standard deviations are
    scale-only, so the offset is not applied to them.
    """

    shape = (len(latitude), len(longitude))
    coords = {"lat": latitude, "lon": longitude}
    fields: dict[str, xr.DataArray] = {}
    n_samples = raw_samples.shape[0] if raw_samples.ndim == 3 else 0
    for target_index, target_id in enumerate(target_ids):
        variable = _unprefixed_variable(target_id)
        mean = unnormalise(target_id, raw_mean[target_index])
        std = unnormalise(target_id, raw_std[target_index], add_offset=False)
        fields[f"{variable}_mean"] = xr.DataArray(
            np.asarray(mean).reshape(shape), dims=("lat", "lon"), coords=coords,
        )
        fields[f"{variable}_std"] = xr.DataArray(
            np.asarray(std).reshape(shape), dims=("lat", "lon"), coords=coords,
        )
        for sample_index in range(n_samples):
            sample = unnormalise(target_id, raw_samples[sample_index][target_index])
            fields[f"{variable}_sample_{sample_index}"] = xr.DataArray(
                np.asarray(sample).reshape(shape), dims=("lat", "lon"), coords=coords,
            )
    return fields


def _draw_grid_samples(runner: Any, task: Any, n_samples: int, seed: int) -> np.ndarray:
    """Draw joint posterior samples over the task's grid targets.

    DeepSensor's ``Prediction`` table cannot store forecast-mode predictions
    for multi-variable target sets, so samples are drawn directly from the
    model over the full grid ``X_t`` and returned as ``(n_samples, n_vars,
    n_points)`` in the same order as the mean and standard deviation.
    """
    if not n_samples:
        return np.empty((0,))
    # DeepSensor draws through the lab/torch backends, so seed those as well as
    # NumPy; this matches the seeding DeepSensor's predict() applies itself.
    import lab.torch as lab_torch
    import torch

    torch.manual_seed(seed)
    lab_torch.set_random_seed(seed)
    np.random.seed(seed)
    return _as_numpy(runner.model.sample(task, n_samples=n_samples))


def _available_initialization_times(
    candidates: pd.DatetimeIndex,
    context_data: Mapping[str, Any],
    lead: int,
    n_latest: int,
    configuration: Mapping[str, Any],
) -> pd.DatetimeIndex:
    ground = context_data.get("ground_monitors")
    if ground is None:
        return candidates
    from aqdatafusion.data_conditioning.task_loaders import _dataset_times

    available = set(_dataset_times(ground))
    recent = recent_hour_of_day_offset(lead, n_latest)
    valid = [
        value for value in candidates
        if value + pd.Timedelta(hours=recent) in available
        and value + pd.Timedelta(hours=n_latest) in available
    ]
    return pd.DatetimeIndex(valid)


__all__ = ["run_model_forecasting"]
