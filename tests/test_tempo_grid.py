"""Offline tests for TEMPO grid alignment to the configured region."""

import numpy as np
import pytest
import xarray as xr

from aqdatafusion.preprocessing.tempo_grid import grid_axis, normalize_tempo_grid


def test_aligned_bounds_keep_the_configured_cell_centers():
    axis = grid_axis([33.0, 35.0], 0.04)

    assert len(axis) == 50
    assert axis[0] == pytest.approx(33.02)
    assert axis[-1] == pytest.approx(34.98)


def test_unaligned_lower_bound_snaps_to_native_lattice():
    axis = grid_axis([18.5, 20.5], 0.04)

    assert axis[0] == pytest.approx(18.50)
    assert axis[-1] == pytest.approx(20.50)
    native = 18.5 + 0.04 * np.arange(50)
    assert np.all(np.isin(np.round(native, 6), np.round(axis, 6)))


def test_normalization_keeps_native_rows_for_unaligned_region():
    configuration = {
        "region": {"bounds": {"latitude": [18.5, 20.5], "longitude": [-100.0, -98.0]}},
        "input_data": {
            "datasets": {"TEMPO_O3": {"regridding": {"latlon_resolution": 0.04}}}
        },
    }
    lat = 18.5 + 0.04 * np.arange(50)
    lon = -99.98 + 0.04 * np.arange(50)
    dataset = xr.Dataset(
        {"ozone_profile_layer_24": (("time", "lat", "lon"), np.ones((1, 50, 50)))},
        coords={"time": [np.datetime64("2026-12-01T19:30")], "lat": lat, "lon": lon},
    )

    result = normalize_tempo_grid(
        dataset, configuration, "TEMPO_O3", ["ozone_profile_layer_24"]
    )

    filled_rows = int(result["ozone_profile_layer_24"].notnull().any(dim=("time", "lon")).sum())
    assert filled_rows == 50
    assert float(result.lat[0]) == pytest.approx(18.50)
