"""Construct retrospective DeepSensor task loaders from conditioned data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from .workflow import TrainingTestingData


@dataclass
class TaskLoaderBundle:
    """Training and testing loaders plus the sampling metadata they require."""

    training: Any
    testing: Any
    training_context_sampling: list[str]
    testing_context_sampling: list[str]
    training_target_sampling: str
    testing_target_sampling: str
    links: list[tuple[int, int]] | None
    training_aux_at_targets: xr.Dataset | None
    testing_aux_at_targets: xr.Dataset | None
    context_source_keys: list[str]


def build_task_loaders(
    conditioned: TrainingTestingData,
    configuration: Mapping[str, Any],
    *,
    task_loader_factory: Callable[..., Any] | None = None,
) -> TaskLoaderBundle:
    """Build retrospective DeepSensor loaders from conditioned partitions.

    Ground monitors are one multi-variable target set.  When configured as a
    context source they are also the first context set and are linked to that
    target set with ``(0, 0)``.  All other available conditioned sources are
    added as context in their existing configuration/database order.
    """

    factory = task_loader_factory or _task_loader_factory()
    output_variables = _output_variables(configuration)
    ground_context_enabled = _ground_monitor_context_enabled(configuration)

    training_target = _select_variables(
        conditioned.training["ground_monitors"],
        output_variables,
        "training ground-monitor target",
    )
    testing_target = _select_variables(
        conditioned.testing["ground_monitors"],
        output_variables,
        "testing ground-monitor target",
    )

    context_source_keys = [
        source_key
        for source_key in conditioned.training
        if source_key != "ground_monitors"
    ]
    training_context: list[Any] = []
    testing_context: list[Any] = []
    training_sampling: list[str] = []
    testing_sampling: list[str] = []
    used_context_keys: list[str] = []

    links: list[tuple[int, int]] | None = None
    if ground_context_enabled:
        if "ground_monitors" not in conditioned.testing_context:
            raise ValueError(
                "ground monitors are configured as context, but no testing-time "
                "training-site context was produced"
            )
        training_context.append(
            _select_variables(
                conditioned.training["ground_monitors"],
                output_variables,
                "training ground-monitor context",
            )
        )
        testing_context.append(
            _select_variables(
                conditioned.testing_context["ground_monitors"],
                output_variables,
                "testing ground-monitor context",
            )
        )
        training_sampling.append("split")
        testing_sampling.append("all")
        links = [(0, 0)]
        used_context_keys.append("ground_monitors")

    for source_key in context_source_keys:
        if source_key not in conditioned.testing:
            continue
        training_context.append(conditioned.training[source_key])
        testing_context.append(conditioned.testing[source_key])
        training_sampling.append("all")
        testing_sampling.append("all")
        used_context_keys.append(source_key)

    feature_names = _configured_auxiliary_features(configuration)
    training_aux = _build_time_auxiliary_data(
        _dataset_times(training_target), feature_names
    )
    testing_aux = _build_time_auxiliary_data(
        _dataset_times(testing_target), feature_names
    )

    time_freq = time_frequency(configuration)
    training_loader = factory(
        context=training_context,
        target=training_target,
        aux_at_targets=training_aux,
        links=links,
        time_freq=time_freq,
    )
    testing_loader = factory(
        context=testing_context,
        target=testing_target,
        aux_at_targets=testing_aux,
        time_freq=time_freq,
    )
    return TaskLoaderBundle(
        training=training_loader,
        testing=testing_loader,
        training_context_sampling=training_sampling,
        testing_context_sampling=testing_sampling,
        training_target_sampling="split" if ground_context_enabled else "all",
        testing_target_sampling="all",
        links=links,
        training_aux_at_targets=training_aux,
        testing_aux_at_targets=testing_aux,
        context_source_keys=used_context_keys,
    )


def _task_loader_factory() -> Callable[..., Any]:
    try:
        from deepsensor.data import TaskLoader
    except ImportError as error:
        raise RuntimeError(
            "DeepSensor is required to construct TaskLoaders; install it in "
            "the runtime environment or inject task_loader_factory"
        ) from error
    return TaskLoader


def _ground_monitor_context_enabled(configuration: Mapping[str, Any]) -> bool:
    settings = configuration.get("aqdatafusion", {}).get("inputs", {}).get(
        "ground_monitors", {}
    )
    return bool(settings.get("enabled", True) and settings.get("use_as_context", False))


def _output_variables(configuration: Mapping[str, Any]) -> list[str]:
    configured = configuration.get("aqdatafusion", {}).get("forecast", {}).get(
        "output_variables", ["pm25", "o3", "no2"]
    )
    aliases = {
        "pm25": "PM2.5",
        "pm2.5": "PM2.5",
        "no2": "NO2",
        "o3": "O3",
    }
    prefix = configuration.get("input_data", {}).get("datasets", {}).get(
        "ground_monitors", {}
    ).get("variable_prefix", "ground_monitors_")
    return [f"{prefix}{aliases.get(str(name).lower(), name)}" for name in configured]


def _select_variables(data: Any, variables: Sequence[str], description: str) -> Any:
    missing = [name for name in variables if not _contains_variable(data, name)]
    if missing:
        raise ValueError(f"{description} is missing variables: {missing}")
    if isinstance(data, pd.DataFrame):
        selected = data.loc[:, list(variables)].copy()
        if isinstance(selected.index, pd.MultiIndex):
            coordinate_levels = [level for level in ("x1", "x2", "lat", "lon") if level in selected.index.names]
            for level in coordinate_levels:
                selected = selected[selected.index.get_level_values(level).notna()]
        return _normalize_task_times(selected)
    if isinstance(data, xr.Dataset):
        return _normalize_task_times(data[list(variables)])
    raise TypeError(f"{description} has unsupported type {type(data)!r}")


def _contains_variable(data: Any, name: str) -> bool:
    if isinstance(data, pd.DataFrame):
        return name in data.columns
    if isinstance(data, xr.Dataset):
        return name in data.data_vars
    return False


def _normalize_task_times(data: Any) -> Any:
    """Use DeepSensor's naive-UTC timestamp convention for all task inputs."""

    if isinstance(data, xr.Dataset):
        if "time" not in data.coords:
            return data
        times = pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True))
        return data.assign_coords(time=times.tz_localize(None))
    if isinstance(data, pd.DataFrame):
        if not isinstance(data.index, pd.MultiIndex) or "time" not in data.index.names:
            return data
        index_names = list(data.index.names)
        frame = data.reset_index()
        frame["time"] = pd.DatetimeIndex(
            pd.to_datetime(frame["time"], utc=True)
        ).tz_localize(None)
        return frame.set_index(index_names).sort_index()
    return data


def time_frequency(configuration: Mapping[str, Any]) -> str:
    """Return the DeepSensor time unit used for TaskLoader time offsets."""

    return str(
        configuration.get("deepsensor", {}).get("task_loader", {}).get("time_freq", "h")
    )


def _configured_auxiliary_features(configuration: Mapping[str, Any]) -> set[str]:
    features = configuration.get("aqdatafusion", {}).get("feature_engineering", {}).get(
        "additional_features", []
    )
    return {str(feature).lower() for feature in features}


def _dataset_times(data: Any) -> pd.DatetimeIndex:
    if isinstance(data, xr.Dataset):
        return pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True)).unique().sort_values()
    if isinstance(data, pd.DataFrame):
        if isinstance(data.index, pd.MultiIndex) and "time" in data.index.names:
            values = data.index.get_level_values("time")
        elif "time" in data.columns:
            values = data["time"]
        else:
            raise ValueError("target data does not contain a time coordinate")
        return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).unique().sort_values()
    raise TypeError(f"target data has unsupported type {type(data)!r}")


def _build_time_auxiliary_data(
    times: pd.DatetimeIndex, features: set[str]
) -> xr.Dataset | None:
    if not features:
        return None
    times = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    # Time-only features are spatially uniform, so a single placeholder grid
    # point is sufficient: DeepSensor samples it by nearest-neighbour lookup.
    values: dict[str, tuple[tuple[str, str, str], np.ndarray]] = {}
    hours = times.hour.to_numpy() + times.minute.to_numpy() / 60.0
    weekdays = times.day_of_week.to_numpy()
    if "time_of_day" in features:
        phase = 2.0 * np.pi * hours / 24.0
        values["time_of_day_sin"] = (("time", "x1", "x2"), np.sin(phase)[:, None, None])
        values["time_of_day_cos"] = (("time", "x1", "x2"), np.cos(phase)[:, None, None])
    if "day_of_week" in features:
        phase = 2.0 * np.pi * weekdays / 7.0
        values["day_of_week_sin"] = (("time", "x1", "x2"), np.sin(phase)[:, None, None])
        values["day_of_week_cos"] = (("time", "x1", "x2"), np.cos(phase)[:, None, None])
    if not values:
        return None
    return xr.Dataset(
        values,
        coords={"time": times.tz_localize(None), "x1": [0.5], "x2": [0.5]},
    )


__all__ = ["TaskLoaderBundle", "build_task_loaders"]
