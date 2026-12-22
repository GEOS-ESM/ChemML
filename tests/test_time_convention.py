"""Regression tests for the shared ChemML time-handling convention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aqdatafusion.utils.time import naive_utc, naive_utc_ns, naive_utc_ns_int, utc, utc_index


def test_naive_inputs_are_interpreted_as_utc():
    assert utc("2026-01-01 06:00") == pd.Timestamp("2026-01-01 06:00", tz="UTC")


def test_offset_inputs_are_converted_to_utc():
    assert utc("2026-01-01 05:00+09:00") == pd.Timestamp("2025-12-31 20:00", tz="UTC")


def test_naive_ns_output_is_utc_wall_time_for_offset_input():
    result = naive_utc_ns(["2026-01-01T05:00:00+09:00"])
    assert result.tz is None
    assert result[0] == pd.Timestamp("2025-12-31 20:00:00")


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_naive_ns_normalizes_any_input_resolution(unit):
    values = pd.DatetimeIndex(["2026-01-01 00:30:00"]).as_unit(unit)
    result = naive_utc_ns(values)
    assert str(result.dtype) == "datetime64[ns]"
    assert result.asi8[0] == pd.Timestamp("2026-01-01 00:30:00").value


def test_int_helper_matches_nanoseconds_across_resolutions():
    seconds = pd.DatetimeIndex(["2026-01-01"]).as_unit("s")
    nanoseconds = pd.DatetimeIndex(["2026-01-01"]).as_unit("ns")
    assert naive_utc_ns_int(seconds)[0] == naive_utc_ns_int(nanoseconds)[0]


def test_utc_index_handles_mixed_aware_and_naive_strings():
    index = utc_index(["2026-01-01 00:00", "2026-01-01T02:00:00+02:00"])
    assert index.tz is not None
    assert list(index) == [pd.Timestamp("2026-01-01", tz="UTC")] * 2


def test_naive_utc_scalar_drops_timezone_at_ns():
    result = naive_utc("2026-01-01 05:00+09:00")
    assert result.tzinfo is None
    assert result.unit == "ns"


def test_xarray_coordinate_round_trip_is_naive_utc_ns():
    times = pd.DatetimeIndex(pd.to_datetime(["2026-01-01T05:00:00+09:00"], utc=True)).as_unit("s")
    dataset = xr.Dataset(coords={"time": times})
    normalized = naive_utc_ns(dataset.time.to_index())
    assert normalized.tz is None
    assert np.datetime_data(normalized.dtype) == ("ns", 1)
    assert normalized[0] == pd.Timestamp("2025-12-31 20:00:00")
