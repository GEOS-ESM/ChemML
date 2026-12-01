import numpy as np
import pandas as pd
import xarray as xr

from aqdatafusion.validation.baselines import geos_cf_baseline, nearest_monitor_baseline


def test_geos_cf_baseline_samples_and_converts_gas_values():
    data = xr.Dataset(
        {"GEOS-CF_no2": (("time", "lat", "lon"), [[[2.0e-9]]])},
        coords={"time": [pd.Timestamp("2026-09-30")], "lat": [33.7], "lon": [-84.4]},
    )
    values = geos_cf_baseline(
        data,
        [pd.Timestamp("2026-09-30")],
        [33.7],
        [-84.4],
        "NO2",
    )
    assert np.allclose(values, [2.0])


def test_nearest_monitor_baseline_accepts_naive_and_aware_times():
    data = pd.DataFrame(
        {
            "time": [pd.Timestamp("2026-09-30T00:00:00Z")],
            "lat": [33.7],
            "lon": [-84.4],
            "ground_monitors_NO2": [12.5],
        }
    )
    values = nearest_monitor_baseline(
        data,
        [pd.Timestamp("2026-09-30")],
        [33.71],
        [-84.41],
        "NO2",
    )
    assert np.allclose(values, [12.5])


def test_geos_cf_baseline_recognizes_pm25_rh35_without_conversion():
    data = xr.Dataset(
        {"GEOS-CF_pm25_rh35": (("time", "lat", "lon"), [[[8.5]]])},
        coords={"time": [pd.Timestamp("2026-09-30")], "lat": [33.7], "lon": [-84.4]},
    )
    values = geos_cf_baseline(
        data, [pd.Timestamp("2026-09-30")], [33.7], [-84.4], "PM2.5"
    )
    assert np.allclose(values, [8.5])
