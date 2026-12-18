"""Lead-specific forecasting model training orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from aqdatafusion.data_conditioning import (
    build_forecast_task_loaders,
    recent_hour_of_day_offset,
    run_conditioning,
)
from aqdatafusion.forecasting import ConvNPTrainingResult, ConvNPWrapper

from .model_forecasting_helpers import forecast_model_directory


def run_forecast_training(
    configuration: Mapping[str, Any],
    start_time: Any,
    end_time: Any,
    *,
    source_keys: Optional[Sequence[str]] = None,
    manager: Any = None,
    force_fit: bool = False,
    training_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Train one ConvNP model for every configured forecast lead.

    ``start_time`` and ``end_time`` describe forecast initialization times.
    Conditioning is expanded to include the configured historical context and
    all requested target leads, while the returned training dates remain
    initialization times.
    """

    start = _utc(start_time)
    end = _utc(end_time)
    if start >= end:
        raise ValueError("forecast training start_time must precede end_time")
    forecast = configuration.get("aqdatafusion", {}).get("forecast", {})
    options = dict(training_options or {})
    leads = [
        int(value)
        for value in options.pop(
            "lead_times_hours", forecast.get("lead_times_hours", [])
        )
    ]
    if not leads:
        raise ValueError("at least one forecast lead time is required")
    n_latest = int(forecast.get("n_latest", -3))
    maximum_lead = max(leads)
    context_lookback = min(
        [n_latest]
        + [recent_hour_of_day_offset(lead, n_latest) for lead in leads]
    )
    conditioning_start = start + pd.Timedelta(hours=context_lookback)
    conditioning_end = end + pd.Timedelta(hours=maximum_lead + 1)

    conditioned = run_conditioning(
        configuration,
        source_keys=source_keys,
        manager=manager,
        start_time=conditioning_start,
        end_time=conditioning_end,
        mode="forecasting",
        force_fit=force_fit,
    )
    loaders = build_forecast_task_loaders(
        conditioned, configuration, lead_times_hours=leads
    )
    results: dict[int, ConvNPTrainingResult] = {}
    directories: dict[int, Path] = {}
    dates_by_lead: dict[int, list[pd.Timestamp]] = {}
    fold_id = conditioned.metadata.get("processor_fold_id")
    for lead in leads:
        if lead not in loaders.by_lead_hours:
            raise ValueError(f"no forecast TaskLoader was created for lead {lead}")
        dates = _loader_initialization_dates(loaders[lead], start, end)
        if not dates:
            raise ValueError(f"no training initialization times are available for lead {lead}")
        directory = forecast_model_directory(configuration, fold_id, lead)
        runner = ConvNPWrapper(conditioned.processor, loaders[lead], configuration)
        results[lead] = runner.train(
            dates,
            validation_dates=dates,
            model_directory=directory,
            **options,
        )
        directories[lead] = directory
        dates_by_lead[lead] = dates
    return {
        "status": "forecast_models_trained",
        "conditioning": conditioned,
        "task_loaders": loaders,
        "training": results,
        "model_directories": directories,
        "initialization_dates": dates_by_lead,
    }


def _initialization_dates(
    data: Any,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lead: int,
    n_latest: int,
) -> list[pd.Timestamp]:
    if hasattr(data, "time"):
        target_times = pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True))
    elif hasattr(data, "index") and isinstance(data.index, pd.MultiIndex) and "time" in data.index.names:
        target_times = pd.DatetimeIndex(
            pd.to_datetime(data.index.get_level_values("time"), utc=True)
        )
    else:
        raise ValueError("forecast targets must contain a time coordinate")
    initialization = target_times - pd.Timedelta(hours=lead)
    available = set(target_times)
    recent = recent_hour_of_day_offset(lead, n_latest)
    valid = [
        value for value in initialization
        if value + pd.Timedelta(hours=recent) in available
        and value + pd.Timedelta(hours=n_latest) in available
    ]
    values = pd.DatetimeIndex(valid)
    values = values[(values >= start) & (values < end)]
    return list(values.unique().sort_values())


def _loader_initialization_dates(
    loader_bundle: Any, start: pd.Timestamp, end: pd.Timestamp
) -> list[pd.Timestamp]:
    auxiliary = loader_bundle.training_aux_at_targets
    if auxiliary is None or "time" not in auxiliary.coords:
        raise ValueError("forecast loader did not provide initialization timestamps")
    values = pd.DatetimeIndex(pd.to_datetime(auxiliary.time.values, utc=True))
    values = values[(values >= start) & (values < end)]
    return list(values.unique().sort_values())


def _utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


__all__ = ["run_forecast_training"]
