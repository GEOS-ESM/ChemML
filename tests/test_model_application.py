import numpy as np
import pandas as pd

from aqdatafusion.orchestration.model_application import (
    _reference_times,
    _target_axes,
)


def test_application_grid_uses_region_resolution_and_includes_bounds():
    configuration = {
        "region": {
            "bounds": {"latitude": [33.0, 33.02], "longitude": [-85.0, -84.96]},
            "output_grid": {"resolution_degrees": 0.01},
        }
    }
    latitude, longitude = _target_axes(configuration, {})
    assert np.allclose(latitude, [33.0, 33.01, 33.02])
    assert np.allclose(longitude, [-85.0, -84.99, -84.98, -84.97, -84.96])


def test_application_times_are_hourly_utc_and_half_open():
    times = _reference_times(
        {}, "2026-09-30T00:00:00Z", "2026-09-30T03:00:00Z", {}
    )
    assert list(times) == list(
        pd.date_range("2026-09-30T00:00:00Z", periods=3, freq="1h")
    )
