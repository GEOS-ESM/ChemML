"""Regression tests for Phase 3 database loading selections."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aqdatafusion.data_management import DatabaseManager


def _configuration(tmp_path: Path) -> dict:
    return {
        "aqdatafusion": {
            "inputs": {
                "ground_monitors": {"enabled": True},
                "grid": {"enabled": True},
            }
        },
        "filepaths": {
            "data_sources": {
                "ground_monitors": str(tmp_path / "ground_monitors"),
                "grid": str(tmp_path / "grid"),
            }
        },
        "input_data": {
            "datasets": {
                "ground_monitors": {
                    "file_template": "AirNow_ATL_{month_string}_point_h.csv",
                    "variables": ["site_id", "lat", "lon", "time", "NO2", "O3"],
                    "site_id": "site_id",
                    "coordinate_names": {"latitude": "lat", "longitude": "lon", "time": "time"},
                    "storage": {"format": "csv"},
                },
                "grid": {
                    "file_template": "grid_ATL_{month_string}_grid.nc",
                    "variables": ["value"],
                    "coordinate_names": {"latitude": "lat", "longitude": "lon", "time": "time"},
                    "storage": {"format": "netcdf"},
                },
            }
        },
    }


def _write_databases(tmp_path: Path) -> None:
    source = tmp_path / "ground_monitors"
    source.mkdir()
    pd.DataFrame(
        {
            "site_id": ["A", "A", "B", "B"],
            "lat": [33.1, 33.1, 33.2, 33.2],
            "lon": [-84.1, -84.1, -84.2, -84.2],
            "time": [
                "2026-01-01T00:30:00Z",
                "2026-01-01T01:30:00Z",
                "2026-01-01T00:30:00Z",
                "2026-01-01T01:30:00Z",
            ],
            "NO2": [1.0, 2.0, 3.0, 4.0],
            "O3": [5.0, 6.0, 7.0, 8.0],
        }
    ).to_csv(source / "AirNow_ATL_202601_point_h.csv", index=False)

    grid = tmp_path / "grid"
    grid.mkdir()
    xr.Dataset(
        {"value": (("time", "lat", "lon"), np.arange(8.0).reshape(2, 2, 2))},
        coords={
            "time": pd.to_datetime(["2026-01-01T00:30:00", "2026-01-01T01:30:00"]),
            "lat": [33.0, 33.1],
            "lon": [-84.0, -83.9],
        },
    ).to_netcdf(grid / "grid_ATL_202601_grid.nc")


def test_read_database_supports_windows_sites_and_variables(tmp_path: Path) -> None:
    configuration = _configuration(tmp_path)
    _write_databases(tmp_path)
    manager = DatabaseManager(configuration)

    selected = manager.read_database(
        "ground_monitors",
        start_time="2026-01-01T00:30:00Z",
        end_time="2026-01-01T01:30:00Z",
        site_ids=["B"],
        variables=["NO2"],
    )

    assert len(selected) == 1
    assert selected["site_id"].tolist() == ["B"]
    assert selected["NO2"].tolist() == [3.0]
    assert list(selected.columns) == ["time", "site_id", "lat", "lon", "NO2"]


def test_read_database_supports_reproducible_relative_windows(tmp_path: Path) -> None:
    configuration = _configuration(tmp_path)
    _write_databases(tmp_path)
    manager = DatabaseManager(configuration)

    selected = manager.read_database(
        "ground_monitors",
        reference_time="2026-01-01T01:30:00Z",
        lookback="1h",
        lookahead="0h",
    )

    assert selected["time"].tolist() == [
        pd.Timestamp("2026-01-01T00:30:00+0000"),
        pd.Timestamp("2026-01-01T00:30:00+0000"),
    ]


def test_read_database_selects_gridded_times_and_multiple_sources(tmp_path: Path) -> None:
    configuration = _configuration(tmp_path)
    _write_databases(tmp_path)
    manager = DatabaseManager(configuration)

    grid = manager.read_database(
        "grid",
        start_time="2026-01-01T01:00:00Z",
        end_time="2026-01-01T02:00:00Z",
        variables=["value"],
    )
    try:
        assert grid.sizes["time"] == 1
        assert grid.time.values[0] == np.datetime64("2026-01-01T01:30:00")
        assert list(grid.data_vars) == ["value"]
    finally:
        grid.close()

    all_sources = manager.read_databases()
    assert set(all_sources) == {"ground_monitors", "grid"}
    all_sources["grid"].close()
