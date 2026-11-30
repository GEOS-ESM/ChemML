"""Generic, in-memory constructed-feature operations."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd
import xarray as xr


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


__all__ = ["grouped_time_mean", "resampled_mean", "rolling_mean"]
