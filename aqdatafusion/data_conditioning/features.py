"""Generic, in-memory constructed-feature operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd
import numpy as np
import xarray as xr


GEOS_CF_AOD_COMPONENTS = (
    "aod550_bc",
    "aod550_dust",
    "aod550_oc",
    "aod550_psc",
    "aod550_sla",
    "aod550_sna",
    "aod550_ss",
)
DAILY_SATELLITE_SOURCES = frozenset({"VIIRS", "PACE", "TROPOMI"})
HOURLY_SATELLITE_SOURCES = frozenset({"TEMPO_NO2", "TEMPO_O3", "GOES-ABI"})


def rolling_mean(
    data: Any,
    window: int,
    *,
    center: bool = False,
    min_periods: int | None = None,
    time_name: str = "time",
) -> Any:
    """Create a rolling mean using a sample-count window."""

    if window < 1:
        raise ValueError("window must be positive")
    minimum = min_periods if min_periods is not None else window
    if isinstance(data, xr.Dataset):
        result = data.rolling({time_name: window}, center=center,
                               min_periods=minimum).mean()
        result.attrs = {**data.attrs, "feature_operation": "rolling_mean",
                        "feature_window": window, "feature_center": center}
        return result
    if isinstance(data, pd.DataFrame):
        result = data.copy()
        result[time_name] = pd.to_datetime(result[time_name], utc=True)
        value_columns = [name for name in result.columns if name != time_name]
        result[value_columns] = result.set_index(time_name)[value_columns].rolling(
            window=window, center=center, min_periods=minimum
        ).mean().to_numpy()
        return result
    raise TypeError("data must be a pandas DataFrame or xarray Dataset")


def resampled_mean(
    data: Any,
    frequency: str,
    *,
    time_name: str = "time",
    centered: bool = False,
) -> Any:
    """Create a resampled mean feature without persisting it."""

    if isinstance(data, xr.Dataset):
        result = data.resample({time_name: frequency}).mean()
        if centered:
            result = result.assign_coords(
                {time_name: result[time_name] + pd.Timedelta(frequency) / 2}
            )
        return result
    if isinstance(data, pd.DataFrame):
        result = data.copy()
        result[time_name] = pd.to_datetime(result[time_name], utc=True)
        protected = {time_name, "site_id", "lat", "lon"}
        value_columns = [
            name for name in result.columns
            if name not in protected and pd.api.types.is_numeric_dtype(result[name])
        ]
        if "site_id" in result.columns:
            aggregated = (
                result.set_index(time_name)
                .groupby("site_id")[value_columns]
                .resample(frequency)
                .mean()
                .reset_index()
            )
            site_columns = [name for name in ("site_id", "lat", "lon") if name in result]
            site_metadata = result[site_columns].drop_duplicates("site_id")
            aggregated = aggregated.merge(site_metadata, on="site_id", how="left")
        else:
            aggregated = result.set_index(time_name)[value_columns].resample(frequency).mean().reset_index()
        if centered:
            aggregated[time_name] += pd.Timedelta(frequency) / 2
        return aggregated
    raise TypeError("data must be a pandas DataFrame or xarray Dataset")


def grouped_time_mean(
    data: Any,
    group: str,
    *,
    time_name: str = "time",
) -> Any:
    """Average by a time-of-day group such as ``hour`` or ``dayofweek``."""

    if group not in {"hour", "minute", "dayofweek", "day"}:
        raise ValueError("group must be hour, minute, dayofweek, or day")
    if isinstance(data, xr.Dataset):
        values = getattr(data[time_name].dt, group)
        return data.assign_coords(_time_group=(time_name, values)).groupby(
            "_time_group"
        ).mean(time_name)
    if isinstance(data, pd.DataFrame):
        result = data.copy()
        timestamps = pd.to_datetime(result[time_name], utc=True)
        values = getattr(timestamps.dt, group)
        result["_time_group"] = values
        value_columns = [name for name in result.columns if name not in {time_name, "_time_group"}]
        return result.groupby("_time_group", as_index=False)[value_columns].mean()
    raise TypeError("data must be a pandas DataFrame or xarray Dataset")


def add_geos_cf_features(data: xr.Dataset) -> xr.Dataset:
    """Add the configured deterministic GEOS-CF derived variables.

    The input is expected to have model-facing source prefixes already
    applied.  Requiring every AOD component makes incomplete GEOS-CF input
    fail loudly instead of silently producing a scientifically different
    total.  ``u2m`` and ``v2m`` are the normalized near-surface wind fields.
    """

    if not isinstance(data, xr.Dataset):
        raise TypeError("GEOS-CF feature engineering requires an xarray Dataset")
    prefix = "GEOS-CF_"
    aliases = {
        f"{prefix}u2m": f"{prefix}u",
        f"{prefix}v2m": f"{prefix}v",
    }
    rename = {
        alias: canonical
        for canonical, alias in aliases.items()
        if canonical not in data and alias in data
    }
    normalized = data.rename(rename) if rename else data
    required = [f"{prefix}{name}" for name in (*GEOS_CF_AOD_COMPONENTS, "u2m", "v2m")]
    missing = [name for name in required if name not in normalized]
    if missing:
        raise KeyError(
            "GEOS-CF feature engineering requires missing variables: "
            + ", ".join(missing)
        )
    result = normalized.copy()
    result[f"{prefix}aod550"] = sum(
        (result[f"{prefix}{name}"] for name in GEOS_CF_AOD_COMPONENTS),
        xr.zeros_like(result[required[0]]),
    )
    result[f"{prefix}windspeed"] = xr.apply_ufunc(
        np.hypot,
        result[f"{prefix}u2m"],
        result[f"{prefix}v2m"],
        dask="allowed",
    )
    return result


def select_geos_cf_analysis(data: xr.Dataset) -> xr.Dataset:
    """Select only GEOS-CF analysis (model lead day 0) channels.

    Retrospective models must not receive future GEOS-CF forecast channels.
    This is applied before processor fitting so those channels are absent from
    both the fitted normalization statistics and the resulting TaskLoader.
    """

    if not isinstance(data, xr.Dataset):
        raise TypeError("GEOS-CF lead selection requires an xarray Dataset")
    if "forecast_lead_day" in data.dims:
        return data.sel(forecast_lead_day=0, drop=True)
    suffix = "_forecast_lead_day_0"
    selected = [name for name in data.data_vars if name.endswith(suffix)]
    if not selected:
        return data
    return data[selected].rename({name: name[: -len(suffix)] for name in selected})


@dataclass(frozen=True)
class PeriodicFeatureFit:
    """Training-only source data and calendar means for feature transforms."""

    source_key: str
    source_data: xr.Dataset
    calendar_means: xr.Dataset
    group_name: str
    suffix: str
    time_name: str = "time"


def fit_periodic_features(
    data: xr.Dataset,
    source_key: str,
    *,
    mode: str = "retrospective",
    time_name: str = "time",
) -> PeriodicFeatureFit:
    """Fit UTC calendar and weekly features from one training dataset.

    Daily sources are grouped by UTC day of week. Hourly sources are grouped
    by the combined UTC day of week and hour. The original training dataset is
    retained as the only source for weekly rolling transforms, preventing
    statistics from being fitted on held-out data.
    """

    if mode not in {"retrospective", "forecasting"}:
        raise ValueError("mode must be 'retrospective' or 'forecasting'")
    if source_key in DAILY_SATELLITE_SOURCES:
        group_name = "_dayofweek"
        suffix = "dayofweek_mean"
        groups = _utc_time_index(data, time_name).day_of_week
    elif source_key in HOURLY_SATELLITE_SOURCES:
        group_name = "_dayofweek_hour"
        suffix = "dayofweek_hour_mean"
        timestamps = _utc_time_index(data, time_name)
        groups = timestamps.day_of_week * 24 + timestamps.hour
    else:
        raise ValueError(f"periodic features are not configured for {source_key!r}")
    grouped = data.assign_coords({group_name: (time_name, groups)})
    means = grouped.groupby(group_name).mean(time_name, skipna=True)
    return PeriodicFeatureFit(source_key, data, means, group_name, suffix, time_name)


def apply_periodic_features(
    data: xr.Dataset,
    fit: PeriodicFeatureFit,
    *,
    mode: str = "retrospective",
    rolling_source: xr.Dataset | None = None,
) -> xr.Dataset:
    """Apply calendar means and causal weekly rolling means.

    Calendar means always come from ``fit`` and are therefore fitted on the
    training dataset only.  In forecasting mode, ``rolling_source`` may
    include observations from the testing or inference period; the rolling
    window is still restricted to timestamps before each requested timestamp
    by :func:`_weekly_mean_feature`.  When it is omitted, the fitted training
    source is used for backwards compatibility.
    """

    if mode not in {"retrospective", "forecasting"}:
        raise ValueError("mode must be 'retrospective' or 'forecasting'")
    time_name = fit.time_name
    target_times = _utc_time_index(data, time_name)
    if fit.source_key in DAILY_SATELLITE_SOURCES:
        groups = target_times.dayofweek
        rolling_suffix = "weekly_mean"
        hours = None
    else:
        groups = target_times.day_of_week * 24 + target_times.hour
        rolling_suffix = "weekly_mean"
        hours = target_times.hour

    result = data.copy()
    means = fit.calendar_means
    rolling_data = rolling_source if rolling_source is not None else fit.source_data
    for variable in _science_variables(fit.source_data):
        if variable not in means:
            continue
        calendar = means[variable].reindex({fit.group_name: groups}, method=None)
        calendar = calendar.rename({fit.group_name: time_name}).assign_coords(
            {time_name: data[time_name]}
        )
        result[f"{variable}_{fit.suffix}"] = calendar

        weekly = _weekly_mean_feature(
            rolling_data,
            variable,
            target_times,
            mode=mode,
            daily=fit.source_key in DAILY_SATELLITE_SOURCES,
            hours=hours,
            time_name=time_name,
        )
        result[f"{variable}_{rolling_suffix}"] = weekly
    return result


def engineer_satellite_features(
    training: Mapping[str, Any],
    testing: Mapping[str, Any],
    *,
    mode: str = "retrospective",
    time_names: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit and apply configured satellite features to train and test sources."""

    train_result = dict(training)
    test_result = dict(testing)
    time_names = time_names or {}
    for source_key in DAILY_SATELLITE_SOURCES | HOURLY_SATELLITE_SOURCES:
        train_data = training.get(source_key)
        if not isinstance(train_data, xr.Dataset) or not train_data.sizes.get(
            time_names.get(source_key, "time"), 0
        ):
            continue
        time_name = time_names.get(source_key, "time")
        fit = fit_periodic_features(train_data, source_key, mode=mode, time_name=time_name)
        train_result[source_key] = apply_periodic_features(
            train_data, fit, mode=mode, rolling_source=train_data
        )
        test_data = testing.get(source_key)
        if isinstance(test_data, xr.Dataset):
            # Calendar statistics remain training-only, but causal rolling
            # features may use observations in the testing/inference period
            # that precede the requested timestamp.
            rolling_source = (
                _combine_time_sources(train_data, test_data, time_name=time_name)
                if mode == "forecasting"
                else train_data
            )
            test_result[source_key] = apply_periodic_features(
                test_data, fit, mode=mode, rolling_source=rolling_source
            )
    return train_result, test_result


def _combine_time_sources(
    first: xr.Dataset,
    second: xr.Dataset,
    *,
    time_name: str,
) -> xr.Dataset:
    """Combine source history while retaining one value per timestamp.

    The second dataset takes precedence at duplicate timestamps.  This makes
    the helper suitable for an archive plus a freshly conditioned inference
    partition without changing the training-fitted calendar statistics.
    """

    combined = xr.concat((first, second), dim=time_name)
    timestamps = pd.DatetimeIndex(pd.to_datetime(combined[time_name].values, utc=True))
    keep = ~timestamps.duplicated(keep="last")
    return combined.isel({time_name: np.flatnonzero(keep)}).sortby(time_name)


def _science_variables(data: xr.Dataset) -> list[str]:
    return [name for name in data.data_vars if name not in {"_dayofweek", "_dayofweek_hour"}]


def _weekly_mean_feature(
    source: xr.Dataset,
    variable: str,
    target_times: pd.DatetimeIndex,
    *,
    mode: str,
    daily: bool,
    hours: pd.Index | None,
    time_name: str,
) -> xr.DataArray:
    """Calculate a seven-calendar-day same-period rolling mean."""

    source_times = _utc_time_index(source, time_name)
    source_dates = source_times.normalize()
    target_parts: list[xr.DataArray] = []
    template = source[variable].isel({time_name: 0}, drop=True)
    for target, hour in zip(target_times, hours if hours is not None else [None] * len(target_times)):
        target_date = target.normalize()
        if mode == "forecasting":
            dates = pd.date_range(target_date - pd.Timedelta(days=7), target_date - pd.Timedelta(days=1), freq="1D")
        else:
            dates = pd.date_range(target_date - pd.Timedelta(days=3), target_date + pd.Timedelta(days=3), freq="1D")
        selected = source_dates.isin(dates)
        if not daily and hour is not None:
            selected &= source_times.hour == hour
        indices = np.flatnonzero(selected)
        if indices.size:
            if daily:
                daily_values = []
                for date in dates:
                    date_indices = np.flatnonzero(source_dates == date)
                    if date_indices.size:
                        daily_values.append(
                            source[variable]
                            .isel({time_name: date_indices})
                            .mean(time_name, skipna=True)
                        )
                value = xr.concat(daily_values, dim="_weekly_day").mean(
                    "_weekly_day", skipna=True
                )
            else:
                value = source[variable].isel({time_name: indices}).mean(
                    time_name, skipna=True
                )
        else:
            value = xr.full_like(template, np.nan)
        target_parts.append(value.expand_dims({time_name: [target.tz_localize(None)]}))
    if not target_parts:
        return xr.full_like(source[variable].isel({time_name: slice(0, 0)}), np.nan)
    return xr.concat(target_parts, dim=time_name).assign_coords(
        {time_name: target_times.tz_localize(None)}
    )


def _utc_time_index(data: xr.Dataset, time_name: str) -> pd.DatetimeIndex:
    """Return an xarray time coordinate as a UTC DatetimeIndex."""

    index = data[time_name].to_index()
    if index.tz is None:
        return index.tz_localize("UTC")
    return index.tz_convert("UTC")


__all__ = [
    "DAILY_SATELLITE_SOURCES",
    "GEOS_CF_AOD_COMPONENTS",
    "HOURLY_SATELLITE_SOURCES",
    "PeriodicFeatureFit",
    "add_geos_cf_features",
    "apply_periodic_features",
    "engineer_satellite_features",
    "fit_periodic_features",
    "grouped_time_mean",
    "resampled_mean",
    "rolling_mean",
]
