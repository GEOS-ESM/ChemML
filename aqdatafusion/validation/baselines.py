"""Retrospective baseline predictors for model-evaluation outputs."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr


def geos_cf_baseline(
    data: xr.Dataset,
    times: Iterable[Any],
    latitude: Sequence[float],
    longitude: Sequence[float],
    variable: str,
    *,
    variable_map: Mapping[str, str] | None = None,
    gas_mole_fraction_to_ppb: bool = True,
) -> np.ndarray:
    """Sample a GEOS-CF variable at target times and locations.

    Retrospective GEOS-CF analysis values are selected with lead day zero.
    Nitrogen dioxide and ozone mole fractions are converted to ppb by default;
    non-gas variables are returned without conversion.
    """

    if not isinstance(data, xr.Dataset):
        raise TypeError("GEOS-CF baseline data must be an xarray Dataset")
    names = variable_map or {
        "pm25": "GEOS-CF_pm25",
        "pm2.5": "GEOS-CF_pm25",
        "no2": "GEOS-CF_no2",
        "o3": "GEOS-CF_o3",
    }
    variable_name = names.get(variable.lower(), variable)
    if variable_name not in data:
        candidates = [
            name for name in data.data_vars
            if str(name).lower() in {
                variable_name.lower(),
                f"geos-cf_{variable.lower()}",
                f"geos_cf_{variable.lower()}",
            }
            or (
                variable.lower() in {"pm25", "pm2.5"}
                and str(name).lower().startswith("geos-cf_pm25")
            )
        ]
        if candidates:
            variable_name = candidates[0]
    if variable_name not in data:
        return np.full(len(latitude), np.nan, dtype=float)
    source = data[variable_name]
    if "forecast_lead_day" in source.dims:
        source = source.sel(forecast_lead_day=0)
    result = []
    for timestamp, lat, lon in zip(times, latitude, longitude):
        value = np.nan
        try:
            selected = source.sel(
                time=_naive_utc(timestamp), lat=float(lat), lon=float(lon), method="nearest"
            )
            value = float(np.asarray(selected).squeeze())
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        result.append(value)
    result_array = np.asarray(result, dtype=float)
    if gas_mole_fraction_to_ppb and variable.lower() in {"no2", "o3"}:
        result_array *= 1.0e9
    return result_array


def nearest_monitor_baseline(
    data: pd.DataFrame,
    times: Iterable[Any],
    latitude: Sequence[float],
    longitude: Sequence[float],
    variable: str,
    *,
    variable_prefix: str = "ground_monitors_",
) -> np.ndarray:
    """Use the closest finite monitor measurement at each target timestamp."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("nearest-monitor baseline data must be a pandas DataFrame")
    column = variable if variable in data.columns else f"{variable_prefix}{variable}"
    if column not in data.columns:
        return np.full(len(latitude), np.nan, dtype=float)
    frame = data.copy()
    time_name = "time"
    if time_name not in frame.columns and isinstance(frame.index, pd.MultiIndex):
        frame = frame.reset_index()
    if time_name not in frame.columns:
        return np.full(len(latitude), np.nan, dtype=float)
    frame[time_name] = pd.to_datetime(frame[time_name], utc=True)
    frame[column] = pd.to_numeric(frame[column], errors="coerce")
    result = []
    for timestamp, lat, lon in zip(times, latitude, longitude):
        candidates = frame[
            (frame[time_name] == _utc_timestamp(timestamp))
            & frame[column].notna()
        ]
        if candidates.empty:
            result.append(np.nan)
            continue
        distance = (candidates["lat"] - float(lat)) ** 2 + (
            candidates["lon"] - float(lon)
        ) ** 2
        result.append(float(candidates.loc[distance.idxmin(), column]))
    return np.asarray(result, dtype=float)


def _naive_utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp
    return timestamp.tz_convert("UTC").tz_localize(None)


def _utc_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


__all__ = ["geos_cf_baseline", "nearest_monitor_baseline"]
