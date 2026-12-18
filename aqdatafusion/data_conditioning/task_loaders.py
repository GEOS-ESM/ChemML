"""Construct retrospective and forecasting DeepSensor task loaders."""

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


@dataclass
class ForecastTaskLoaderBundle:
    """Lead-specific forecast loaders and their configured time offsets."""

    by_lead_hours: dict[int, TaskLoaderBundle]
    n_latest: int

    def __getitem__(self, lead_hours: int) -> TaskLoaderBundle:
        return self.by_lead_hours[lead_hours]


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
        training_source = conditioned.training[source_key]
        testing_source = conditioned.testing[source_key]
        if source_key == "GEOS-CF":
            training_source = _select_geos_lead(training_source, 0)
            testing_source = _select_geos_lead(testing_source, 0)
        training_context.append(training_source)
        testing_context.append(testing_source)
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
    _remove_redundant_zero_delta_ids(training_loader)
    _remove_redundant_zero_delta_ids(testing_loader)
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


def build_forecast_task_loaders(
    conditioned: TrainingTestingData,
    configuration: Mapping[str, Any],
    *,
    task_loader_factory: Callable[..., Any] | None = None,
    lead_times_hours: Sequence[int] | None = None,
) -> ForecastTaskLoaderBundle:
    """Build one causal DeepSensor loader bundle for each forecast lead.

    The data are already aligned and normalized when this function is called.
    Each source is copied into one or more context sets because DeepSensor
    assigns one ``context_delta_t`` to each set.  GEOS-CF channels are selected
    explicitly: analysis channels (lead zero) are used for historical context
    and the configured forecast lead channel is used at the target lead.
    """

    factory = task_loader_factory or _task_loader_factory()
    forecast = configuration.get("aqdatafusion", {}).get("forecast", {})
    requested_leads = lead_times_hours or forecast.get("lead_times_hours", [])
    leads = _validated_leads(requested_leads)
    n_latest = _configured_n_latest(configuration)
    output_variables = _output_variables(configuration)
    ground_context_enabled = _ground_monitor_context_enabled(configuration)
    task_config = configuration.get("deepsensor", {}).get("forecast_task_loader", {})
    source_deltas = task_config.get("source_delta_t", {})

    bundles: dict[int, TaskLoaderBundle] = {}
    for n_lead in leads:
        n_recent_hod = recent_hour_of_day_offset(n_lead, n_latest)
        n_lead_model = forecast_model_lead_day(n_lead)
        training_target = _select_variables(
            conditioned.training["ground_monitors"], output_variables,
            "training ground-monitor target",
        )
        testing_target = _select_variables(
            conditioned.testing["ground_monitors"], output_variables,
            "testing ground-monitor target",
        )
        training_context, training_sampling, training_links, training_deltas, used_keys = _forecast_context(
            conditioned.training, conditioned.training, configuration,
            output_variables, n_latest, n_recent_hod, n_lead, n_lead_model,
            source_deltas, ground_context_enabled,
        )
        testing_context_data = conditioned.testing_context or conditioned.testing
        testing_context, testing_sampling, _, testing_deltas, _ = _forecast_context(
            conditioned.testing, testing_context_data, configuration,
            output_variables, n_latest, n_recent_hod, n_lead, n_lead_model,
            source_deltas, ground_context_enabled,
        )
        # Forecast training currently has no spatial-CV split parameter. Use
        # all available monitor observations so differing site availability
        # between offsets cannot violate DeepSensor's linked split cardinality
        # requirement. Spatial-CV callers can add linked split handling later.
        training_sampling = ["all"] * len(training_sampling)
        training_links = None
        testing_sampling = ["all"] * len(testing_sampling)
        training_init_times = _forecast_initialization_times(
            training_target, n_lead, n_recent_hod, n_latest,
            availability_data=training_context[0] if training_context else None,
        )
        testing_init_times = _forecast_initialization_times(
            testing_target, n_lead, n_recent_hod, n_latest,
            availability_data=testing_context[0] if testing_context else None,
        )
        training_aux = _build_forecast_auxiliary_data(
            training_init_times, n_lead, _configured_auxiliary_features(configuration)
        )
        testing_aux = _build_forecast_auxiliary_data(
            testing_init_times, n_lead, _configured_auxiliary_features(configuration)
        )
        time_freq = time_frequency(configuration)
        training_loader = factory(
            context=training_context,
            target=training_target,
            aux_at_targets=training_aux,
            links=training_links,
            context_delta_t=training_deltas,
            target_delta_t=n_lead,
            time_freq=time_freq,
        )
        testing_loader = factory(
            context=testing_context,
            target=testing_target,
            aux_at_targets=testing_aux,
            context_delta_t=testing_deltas,
            target_delta_t=n_lead,
            time_freq=time_freq,
        )
        bundles[n_lead] = TaskLoaderBundle(
            training=training_loader,
            testing=testing_loader,
            training_context_sampling=training_sampling,
            testing_context_sampling=testing_sampling,
            training_target_sampling="all",
            testing_target_sampling="all",
            links=training_links,
            training_aux_at_targets=training_aux,
            testing_aux_at_targets=testing_aux,
            context_source_keys=used_keys,
        )
    return ForecastTaskLoaderBundle(bundles, n_latest)


def recent_hour_of_day_offset(n_lead: int, n_latest: int) -> int:
    """Return the latest available historical offset matching target HOD."""

    if n_latest > 0:
        raise ValueError("n_latest must be less than or equal to zero")
    if n_lead < 0:
        raise ValueError("n_lead must be non-negative")
    return int(n_lead - 24 * np.ceil((n_lead - n_latest) / 24))


def forecast_model_lead_day(n_lead: int) -> int:
    """Map an hourly lead to the one-indexed GEOS-CF forecast lead day."""

    if n_lead < 0:
        raise ValueError("n_lead must be non-negative")
    return int(n_lead // 24 + 1)


def _configured_n_latest(configuration: Mapping[str, Any]) -> int:
    value = configuration.get("aqdatafusion", {}).get("forecast", {}).get("n_latest", -3)
    if isinstance(value, bool) or not isinstance(value, int) or value > 0:
        raise ValueError("aqdatafusion.forecast.n_latest must be an integer <= 0")
    return value


def _validated_leads(values: Sequence[int]) -> list[int]:
    leads = [int(value) for value in values]
    if any(value < 0 for value in leads) or len(set(leads)) != len(leads):
        raise ValueError("forecast lead times must be unique non-negative integers")
    if not leads:
        raise ValueError("at least one forecast lead time is required")
    return leads


def _forecast_context(
    primary: Mapping[str, Any], ground_context_data: Mapping[str, Any],
    configuration: Mapping[str, Any], output_variables: Sequence[str],
    n_latest: int, n_recent_hod: int, n_lead: int, n_lead_model: int,
    source_deltas: Mapping[str, Any], ground_context_enabled: bool,
) -> tuple[list[Any], list[str], list[tuple[int, int]] | None, list[int], list[str]]:
    context: list[Any] = []
    sampling: list[str] = []
    links: list[tuple[int, int]] = []
    deltas: list[int] = []
    used: list[str] = []

    if ground_context_enabled and "ground_monitors" in ground_context_data:
        ground = ground_context_data["ground_monitors"]
        for index, delta in enumerate((n_recent_hod, n_latest)):
            context.append(_select_variables(ground, output_variables, "ground-monitor context"))
            # DeepSensor's linked split strategy requires one split context
            # set per split target set. The second offset remains restricted
            # to the same monitor population but is sampled normally.
            sampling.append("split" if index == 0 else "all")
            deltas.append(delta)
            if index == 0:
                links.append((len(context) - 1, 0))
        used.append("ground_monitors")

    for source_key, data in primary.items():
        if source_key == "ground_monitors" or data is None:
            continue
        if source_key == "GEOS-CF":
            analysis = _select_geos_lead(data, 0)
            forecast = _select_geos_lead(data, n_lead_model, fallback=True)
            context.extend([analysis, analysis, forecast])
            sampling.extend(["all", "all", "all"])
            deltas.extend([n_recent_hod, n_latest, n_lead])
            used.append(source_key)
            continue
        categories = _source_feature_categories(source_key)
        for category, delta in (
            ("historical", _source_delta(
                source_deltas, source_key, "historical",
                0 if source_key == "land_cover" else n_recent_hod,
            )),
            ("latest", _source_delta(source_deltas, source_key, "latest", n_latest)),
            ("lead", _source_delta(source_deltas, source_key, "lead", n_lead)),
        ):
            selected = _select_source_category(data, category, categories)
            if selected is not None:
                context.append(selected)
                sampling.append("all")
                deltas.append(delta)
        used.append(source_key)
    return context, sampling, links or None, deltas, used


def _source_delta(source_deltas: Mapping[str, Any], source_key: str, category: str, default: int) -> int:
    configured = source_deltas.get(source_key, {}) if isinstance(source_deltas, Mapping) else {}
    value = configured.get(category, default) if isinstance(configured, Mapping) else default
    if isinstance(value, str):
        symbolic = {"n_latest": default, "n_recent_hod": default, "n_lead": default}
        if value not in symbolic:
            raise ValueError(f"unsupported forecast delta-t reference {value!r}")
        return int(symbolic[value])
    return int(value)


def _source_feature_categories(source_key: str) -> dict[str, str]:
    if source_key in {"TROPOMI", "VIIRS", "PACE"}:
        return {"historical": "base_weekly", "latest": "none", "lead": "calendar"}
    if source_key in {"TEMPO_NO2", "TEMPO_O3", "GOES-ABI"}:
        return {"historical": "weekly", "latest": "base", "lead": "calendar"}
    if source_key == "land_cover":
        return {"historical": "static", "latest": "none", "lead": "none"}
    return {"historical": "all", "latest": "none", "lead": "none"}


def _select_source_category(data: Any, category: str, categories: Mapping[str, str]) -> Any:
    selection = categories.get(category, "none")
    if selection == "none":
        return None
    if selection == "static":
        return data
    if not isinstance(data, xr.Dataset):
        return data if selection == "all" else None
    names = list(data.data_vars)
    if selection == "base":
        names = [name for name in names if not _is_feature(name)]
    elif selection == "base_weekly":
        names = [name for name in names if not _is_calendar(name)]
    elif selection == "weekly":
        names = [name for name in names if name.endswith("_weekly_mean")]
    elif selection == "calendar":
        names = [name for name in names if _is_calendar(name)]
    return data[names] if names else None


def _is_feature(name: str) -> bool:
    return _is_calendar(name) or name.endswith("_weekly_mean")


def _is_calendar(name: str) -> bool:
    return "_dayofweek" in name or name.endswith("_time_of_day")


def _select_geos_lead(data: Any, lead_day: int, *, fallback: bool = False) -> Any:
    if not isinstance(data, xr.Dataset):
        return data
    # Retrospective conditioning may already have reduced GEOS-CF to native
    # analysis variables before this defensive TaskLoader-level selection.
    if lead_day == 0 and "forecast_lead_day" not in data.dims and not any(
        name.endswith("_forecast_lead_day_0") for name in data.data_vars
    ):
        return data
    available = range(lead_day, 6) if fallback else (lead_day,)
    for candidate in available:
        suffix = f"_forecast_lead_day_{candidate}"
        names = [name for name in data.data_vars if name.endswith(suffix)]
        if not names:
            continue
        selected = data[names]
        if fallback:
            has_valid = np.isfinite(selected.to_array()).any()
            if hasattr(has_valid, "compute"):
                has_valid = has_valid.compute()
            if not bool(has_valid.item()):
                continue
        return selected.rename({name: name[: -len(suffix)] for name in names})
    if fallback:
        raise ValueError(
            f"GEOS-CF data do not contain valid forecast lead day {lead_day} or a later lead"
        )
    raise ValueError(f"GEOS-CF data do not contain forecast lead day {lead_day}")


def _forecast_initialization_times(
    data: Any,
    n_lead: int,
    n_recent_hod: int,
    n_latest: int,
    *,
    availability_data: Any = None,
) -> list[pd.Timestamp]:
    times = _dataset_times(data)
    initialization = times - pd.Timedelta(hours=n_lead)
    available = set(_dataset_times(availability_data)) if availability_data is not None else set(times)
    valid = [
        value
        for value in initialization
        if value + pd.Timedelta(hours=n_recent_hod) in available
        and value + pd.Timedelta(hours=n_latest) in available
    ]
    return list(pd.DatetimeIndex(valid).unique().sort_values())


def _build_forecast_auxiliary_data(
    initialization_times: Sequence[Any], n_lead: int, features: set[str]
) -> xr.Dataset | None:
    init = pd.DatetimeIndex(pd.to_datetime(initialization_times, utc=True))
    target = init + pd.Timedelta(hours=n_lead)
    result = _build_time_auxiliary_data(target, features)
    if result is not None:
        result = result.assign_coords(time=init.tz_localize(None))
    return result


def _task_loader_factory() -> Callable[..., Any]:
    try:
        from deepsensor.data import TaskLoader
    except ImportError as error:
        raise RuntimeError(
            "DeepSensor is required to construct TaskLoaders; install it in "
            "the runtime environment or inject task_loader_factory"
        ) from error
    return TaskLoader


def _remove_redundant_zero_delta_ids(loader: Any) -> None:
    """Use unqualified variable IDs for retrospective zero-offset loaders.

    DeepSensor retains both base IDs and delta-qualified IDs and appends
    ``_t0`` even when every offset is zero.  The offsets remain available in
    ``context_delta_t`` and ``target_delta_t``; only the redundant metadata
    suffix is removed.  Forecast loaders intentionally retain their qualified
    IDs because nonzero offsets distinguish otherwise identical variables.
    """

    context_deltas = tuple(getattr(loader, "context_delta_t", ()))
    target_deltas = tuple(getattr(loader, "target_delta_t", ()))
    if context_deltas and any(delta != 0 for delta in context_deltas):
        return
    if target_deltas and any(delta != 0 for delta in target_deltas):
        return
    if not hasattr(loader, "context_var_IDs") or not hasattr(loader, "target_var_IDs"):
        return
    loader.context_var_IDs_and_delta_t = loader.context_var_IDs
    loader.target_var_IDs_and_delta_t = loader.target_var_IDs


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


def _naive_ns_times(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return naive UTC times at nanosecond precision, matching xarray."""

    return pd.DatetimeIndex(times.tz_localize(None).astype("datetime64[ns]"))


def _normalize_task_times(data: Any) -> Any:
    """Use DeepSensor's naive-UTC timestamp convention for all task inputs."""

    if isinstance(data, xr.Dataset):
        if "time" not in data.coords:
            return data
        times = pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True))
        return data.assign_coords(time=_naive_ns_times(times))
    if isinstance(data, pd.DataFrame):
        if not isinstance(data.index, pd.MultiIndex) or "time" not in data.index.names:
            return data
        index_names = list(data.index.names)
        frame = data.reset_index()
        frame["time"] = _naive_ns_times(pd.DatetimeIndex(pd.to_datetime(frame["time"], utc=True)))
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
