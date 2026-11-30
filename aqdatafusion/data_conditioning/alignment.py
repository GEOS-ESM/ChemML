"""Common-time alignment for DeepSensor-facing datasets."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
import xarray as xr


def build_reference_times(
    start_time: Any,
    end_time: Any,
    frequency: str = "1h",
    timestamp_convention: str = "center",
) -> pd.DatetimeIndex:
    """Build a UTC, half-open, evenly spaced reference timeline.

    Center timestamps are placed on the half-hour for hourly data. Start
    timestamps are retained for callers that need interval-start semantics.
    """

    start = _utc(start_time)
    end = _utc(end_time)
    if start >= end:
        raise ValueError("reference start_time must be earlier than end_time")
    if timestamp_convention == "center":
        first = (start - pd.Timedelta(minutes=30)).ceil(frequency) + pd.Timedelta(minutes=30)
    elif timestamp_convention == "start":
        first = start.ceil(frequency)
    else:
        raise ValueError("timestamp_convention must be 'center' or 'start'")
    return pd.date_range(first, end, freq=frequency, inclusive="left")


def align_to_reference_times(
    data: Any,
    reference_times: Iterable[Any],
    *,
    mode: str = "retrospective",
    method: str = "nearest",
    tolerance: Any = None,
    time_name: str = "time",
    return_source_times: bool = False,
) -> Any:
    """Align a DataFrame or Dataset to reference timestamps.

    Retrospective alignment permits nearest-time matching. Forecasting mode is
    causal and uses the latest source value at or before each reference time.
    ``method='exact'`` is available in either mode. Missing matches remain
    missing rather than being fabricated.
    """

    if mode not in {"retrospective", "forecasting"}:
        raise ValueError("mode must be 'retrospective' or 'forecasting'")
    if method not in {"exact", "nearest", "pad"}:
        raise ValueError("method must be 'exact', 'nearest', or 'pad'")
    if mode == "forecasting" and method == "nearest":
        method = "pad"
    reference = pd.DatetimeIndex(pd.to_datetime(list(reference_times), utc=True))
    if not reference.is_monotonic_increasing or reference.has_duplicates:
        raise ValueError("reference_times must be unique and increasing")
    validate_evenly_spaced(reference)
    tolerance_value = pd.Timedelta(tolerance) if tolerance is not None else None

    if isinstance(data, xr.Dataset):
        target = reference.tz_localize(None)
        normalized = data.assign_coords(
            {
                time_name: pd.DatetimeIndex(
                    pd.to_datetime(data[time_name].values, utc=True)
                ).tz_localize(None)
            }
        )
        result = normalized.sortby(time_name).reindex(
            {time_name: target}, method=None if method == "exact" else method,
            tolerance=tolerance_value,
        )
        result.attrs = {
            **data.attrs,
            "alignment_mode": mode,
            "alignment_method": method,
            "alignment_tolerance": str(tolerance_value) if tolerance_value else None,
        }
        if return_source_times:
            return result, _xarray_source_times(
                normalized[time_name].values, reference, method, tolerance_value
            )
        return result
    if isinstance(data, pd.DataFrame):
        return _align_dataframe(
            data,
            reference,
            mode=mode,
            method=method,
            tolerance=tolerance_value,
            time_name=time_name,
            return_source_times=return_source_times,
        )
    raise TypeError("data must be a pandas DataFrame or xarray Dataset")


def validate_evenly_spaced(times: Iterable[Any]) -> pd.Timedelta:
    """Return the common interval or raise when timestamps are irregular."""

    values = pd.DatetimeIndex(pd.to_datetime(list(times), utc=True))
    if len(values) < 2:
        return pd.Timedelta(0)
    differences = values[1:] - values[:-1]
    if any(difference != differences[0] for difference in differences):
        raise ValueError("timestamps must be evenly spaced")
    return pd.Timedelta(differences[0])


def _align_dataframe(
    data: pd.DataFrame,
    reference: pd.DatetimeIndex,
    *,
    mode: str,
    method: str,
    tolerance: pd.Timedelta | None,
    time_name: str,
    return_source_times: bool,
) -> pd.DataFrame:
    if time_name not in data.columns:
        raise KeyError(f"data does not contain time column {time_name!r}")
    site_name = "site_id" if "site_id" in data.columns else None
    groups = data.groupby(site_name, dropna=False, sort=False) if site_name else [(None, data)]
    aligned: list[pd.DataFrame] = []
    for site_id, frame in groups:
        frame = frame.copy()
        frame[time_name] = pd.to_datetime(frame[time_name], utc=True)
        frame = frame.sort_values(time_name).set_index(time_name)
        target = reference
        reindexed = frame.reindex(
            target,
            method=None if method == "exact" else method,
            tolerance=tolerance,
        )
        reindexed.index.name = time_name
        reindexed = reindexed.reset_index()
        if return_source_times:
            source_times = pd.DatetimeIndex(frame.index)
            indices = _source_indices(source_times, reference, method, tolerance)
            provenance = pd.Series(pd.NaT, index=range(len(indices)), dtype="datetime64[ns, UTC]")
            valid = indices >= 0
            if valid.any():
                provenance.iloc[np.flatnonzero(valid)] = source_times[indices[valid]]
            reindexed["source_time"] = provenance.to_numpy()
        if site_name:
            reindexed[site_name] = site_id
        aligned.append(reindexed)
    if not aligned:
        return data.iloc[0:0].copy()
    result = pd.concat(aligned, ignore_index=True)
    return result


def _source_indices(
    source_times: Iterable[Any],
    reference: pd.DatetimeIndex,
    method: str,
    tolerance: pd.Timedelta | None,
):
    source = pd.DatetimeIndex(pd.to_datetime(list(source_times), utc=True))
    return source.get_indexer(
        reference,
        method=None if method == "exact" else method,
        tolerance=tolerance,
    )


def _xarray_source_times(
    source_times: Iterable[Any],
    reference: pd.DatetimeIndex,
    method: str,
    tolerance: pd.Timedelta | None,
) -> xr.DataArray:
    source = pd.DatetimeIndex(pd.to_datetime(list(source_times), utc=True))
    indices = _source_indices(source, reference, method, tolerance)
    values = np.empty(len(indices), dtype="datetime64[ns]")
    values[:] = np.datetime64("NaT", "ns")
    valid = indices >= 0
    if valid.any():
        values[valid] = source[indices[valid]].tz_localize(None).to_numpy(dtype="datetime64[ns]")
    return xr.DataArray(values, dims="time", coords={"time": reference.tz_localize(None)}, name="source_time")


def _utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


__all__ = ["align_to_reference_times", "build_reference_times", "validate_evenly_spaced"]
