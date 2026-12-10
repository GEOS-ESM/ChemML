"""Network-free tests for GOES ABI AOD acquisition and preprocessing."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from netCDF4 import Dataset
import pytest

from aqdatafusion.contracts import DataRequest, DatasetBundle
from aqdatafusion.data_acquisition.goes_abi import GoesAbiAodDataSource
from aqdatafusion.preprocessing.goes_abi import GoesAbiAodPreprocessor
from aqdatafusion.utils.goes_geometry import (
    fixed_grid_latlon,
    projection_constants,
    satellite_constants,
    visible_fraction,
)


SCL_BOUNDS = {"latitude": [-34.5, -32.5], "longitude": [-72.0, -70.0]}
CONUS_COVERAGE = {"latitude": [14.6, 56.6], "longitude": [-151.6, -53.0]}


def _configuration(tmp_path: Path):
    return {
        "region": {
            "region_code": "ATL",
            "bounds": {"latitude": [33.0, 34.0], "longitude": [-85.0, -84.0]},
        },
        "input_data": {
            "datasets": {
                "GOES-ABI": {
                    "source_key": "GOES-ABI",
                    "variables": ["aod550"],
                    "coordinate_names": {"latitude": "lat", "longitude": "lon", "time": "time"},
                    "quality_control": {"dqf_max": 1, "aod_min": 0.0, "aod_max": 5.0},
                    "regridding": {"latlon_resolution": 0.02},
                    "access": {
                        "product": "ABI-L2-AODC",
                        "satellite_order": ["noaa-goes19", "noaa-goes16", "noaa-goes18", "noaa-goes17"],
                    },
                }
            }
        },
    }


def _write_granule(path: Path, *, time: str, dqf_value: int, values=None) -> None:
    with Dataset(path, "w") as root:
        root.createDimension("x", 2)
        root.createDimension("y", 2)
        x = root.createVariable("x", "f8", ("x",))
        y = root.createVariable("y", "f8", ("y",))
        x[:] = [-0.02450, -0.02400]
        y[:] = [0.09520, 0.09470]
        projection = root.createVariable("goes_imager_projection", "i4")
        projection.perspective_point_height = 35786023.0
        projection.semi_major_axis = 6378137.0
        projection.semi_minor_axis = 6356752.31414
        projection.longitude_of_projection_origin = -75.0
        aod = root.createVariable("AOD", "f4", ("y", "x"), fill_value=-999.0)
        aod[:] = values if values is not None else [[0.1, 0.2], [0.3, 0.4]]
        dqf = root.createVariable("DQF", "u1", ("y", "x"), fill_value=255)
        dqf[:] = dqf_value
        root.setncattr("time_coverage_start", time)


def _scan_angles(latitude: float, longitude: float, origin: float = -75.0):
    """Forward GEOS projection (CGMS) used only to build synthetic granules."""
    equatorial, polar = 6378137.0, 6356752.31414
    height = 35786023.0 + equatorial
    eccentricity_squared = 1.0 - (polar / equatorial) ** 2
    phi = np.radians(latitude)
    lam = np.radians(longitude - origin)
    phi_c = np.arctan((polar / equatorial) ** 2 * np.tan(phi))
    radius = polar / np.sqrt(1.0 - eccentricity_squared * np.cos(phi_c) ** 2)
    s_x = height - radius * np.cos(phi_c) * np.cos(lam)
    s_y = -radius * np.cos(phi_c) * np.sin(lam)
    s_z = radius * np.sin(phi_c)
    norm = np.sqrt(s_x**2 + s_y**2 + s_z**2)
    return float(np.arcsin(-s_y / norm)), float(np.arctan(s_z / s_x))


def _write_chile_granule(path: Path, *, time: str, size: int = 200) -> None:
    center_x, center_y = _scan_angles(-33.5, -71.0)
    half_width = 0.02
    x = np.linspace(center_x - half_width, center_x + half_width, size)
    y = np.linspace(center_y + half_width, center_y - half_width, size)
    with Dataset(path, "w") as root:
        root.createDimension("x", size)
        root.createDimension("y", size)
        for name, values in (("x", x), ("y", y)):
            packed = root.createVariable(name, "i2", (name,))
            packed.scale_factor = 5.6e-05
            packed.add_offset = -0.15184
            packed[:] = values
        projection = root.createVariable("goes_imager_projection", "i4")
        projection.perspective_point_height = 35786023.0
        projection.semi_major_axis = 6378137.0
        projection.semi_minor_axis = 6356752.31414
        projection.longitude_of_projection_origin = -75.0
        aod = root.createVariable("AOD", "f4", ("y", "x"), fill_value=-999.0)
        aod[:] = np.full((size, size), 0.2)
        dqf = root.createVariable("DQF", "u1", ("y", "x"), fill_value=255)
        dqf[:] = np.zeros((size, size), dtype=np.uint8)
        root.setncattr("time_coverage_start", time)


def test_goes_preprocessing_qc_fallback_regrids_and_centers_time(tmp_path: Path) -> None:
    preferred = tmp_path / "preferred.nc"
    fallback = tmp_path / "fallback.nc"
    _write_granule(preferred, time="2026-05-01T16:01:17Z", dqf_value=3)
    _write_granule(fallback, time="2026-05-01T16:04:17Z", dqf_value=0)
    configuration = _configuration(tmp_path)
    result = GoesAbiAodPreprocessor().preprocess(
        DatasetBundle(
            "GOES-ABI",
            [preferred, fallback],
            {
                "files_by_satellite": {
                    "noaa-goes19": [str(preferred)],
                    "noaa-goes16": [str(fallback)],
                },
                "satellite_order": ["noaa-goes19", "noaa-goes16"],
                "requested_start_time": "2026-05-01T16:00:00Z",
                "requested_end_time": "2026-05-01T17:00:00Z",
            },
        ),
        configuration,
    )

    assert result.data.sizes == {"time": 1, "lat": 50, "lon": 50}
    assert result.data.time.values[0] == np.datetime64("2026-05-01T16:30:00")
    assert int(result.data.aod550.notnull().sum()) == 4
    assert np.isclose(float(result.data.aod550.max()), 0.4)


def test_scan_angle_inverse_round_trips_to_geolocation() -> None:
    x, y = _scan_angles(-33.5, -71.0)
    latitude, longitude = fixed_grid_latlon(
        np.array([x]),
        np.array([y]),
        projection_constants(
            {
                "perspective_point_height": 35786023.0,
                "semi_major_axis": 6378137.0,
                "semi_minor_axis": 6356752.31414,
                "longitude_of_projection_origin": -75.0,
            }
        ),
    )
    assert np.isclose(latitude[0, 0], -33.5, atol=1e-6)
    assert np.isclose(longitude[0, 0], -71.0, atol=1e-6)


def _remote_tree(tmp_path: Path) -> Path:
    root = tmp_path / "remote"
    root.mkdir()
    return root


class _FakeS3:
    """Serves granules from a local directory laid out like the NOAA bucket."""

    calls: list[str] = []
    root: Path = Path(".")

    def __init__(self, anon):
        assert anon is True

    def glob(self, pattern):
        type(self).calls.append(pattern)
        return sorted(str(path) for path in type(self).root.glob(pattern))

    def open(self, remote, mode="rb"):
        return open(remote, mode)


def _install_fake_s3(monkeypatch, root: Path) -> None:
    _FakeS3.calls = []
    _FakeS3.root = root
    monkeypatch.setitem(sys.modules, "s3fs", SimpleNamespace(S3FileSystem=_FakeS3))


def _request(tmp_path: Path, region_code: str = "ATL") -> DataRequest:
    return DataRequest(
        "GOES-ABI",
        region_code,
        ["aod550"],
        pd.Timestamp("2026-05-01T16:00:00Z").to_pydatetime(),
        pd.Timestamp("2026-05-01T17:00:00Z").to_pydatetime(),
        {"temporary_directory": str(tmp_path / "staging")},
    )


def test_goes_acquisition_tries_satellites_in_configured_order(monkeypatch, tmp_path: Path) -> None:
    remote = _remote_tree(tmp_path)
    granule_directory = remote / "noaa-goes16/ABI-L2-AODC/2026/121/16"
    granule_directory.mkdir(parents=True)
    _write_granule(
        granule_directory / "OR_ABI-L2-AODC-M6_G16_s20261210160117.nc",
        time="2026-05-01T16:01:17Z",
        dqf_value=0,
    )
    _install_fake_s3(monkeypatch, remote)

    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path), _configuration(tmp_path))

    assert len(bundle.data) == 1
    assert bundle.metadata["selected_satellites"] == {"2026-05-01T16:00:00+00:00": "noaa-goes16"}
    assert "noaa-goes19/ABI-L2-AODC/2026/121" in _FakeS3.calls[0]
    assert "noaa-goes16/ABI-L2-AODC/2026/121" in _FakeS3.calls[1]


def test_goes_acquisition_stages_only_region_subset(monkeypatch, tmp_path: Path) -> None:
    remote = _remote_tree(tmp_path)
    granule_directory = remote / "noaa-goes19/ABI-L2-AODF/2026/121/16"
    granule_directory.mkdir(parents=True)
    _write_chile_granule(granule_directory / "OR_ABI-L2-AODF-M6_G19_s20261210160117.nc", time="2026-05-01T16:01:17Z")
    _install_fake_s3(monkeypatch, remote)
    configuration = _configuration(tmp_path)
    configuration["region"] = {"region_code": "SCL", "bounds": SCL_BOUNDS}
    configuration["input_data"]["datasets"]["GOES-ABI"]["access"]["satellite_order"] = ["noaa-goes19"]

    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path, "SCL"), configuration)

    assert len(bundle.data) == 1
    with Dataset(bundle.data[0]) as staged:
        assert staged.dimensions["x"].size < 200
        assert staged.dimensions["y"].size < 200
        assert staged.getncattr("time_coverage_start") == "2026-05-01T16:01:17Z"
    assert "noaa-goes19/ABI-L2-AODF/2026/121" in _FakeS3.calls[0]


def test_goes_acquisition_uses_full_disk_product_outside_conus_coverage(monkeypatch, tmp_path: Path) -> None:
    remote = _remote_tree(tmp_path)
    _install_fake_s3(monkeypatch, remote)
    configuration = _configuration(tmp_path)
    configuration["region"] = {"region_code": "SCL", "bounds": SCL_BOUNDS}
    access = configuration["input_data"]["datasets"]["GOES-ABI"]["access"]
    access["product_coverage"] = CONUS_COVERAGE
    access["fallback_product"] = "ABI-L2-AODF"

    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path, "SCL"), configuration)

    assert bundle.metadata["product"] == "ABI-L2-AODF"
    assert bundle.metadata["product_selection"]["region_within_primary_coverage"] is False
    assert all("ABI-L2-AODC" not in pattern for pattern in _FakeS3.calls)


def test_goes_acquisition_falls_back_when_region_straddles_coverage_edge(monkeypatch, tmp_path: Path) -> None:
    _install_fake_s3(monkeypatch, _remote_tree(tmp_path))
    configuration = _configuration(tmp_path)
    configuration["region"] = {
        "region_code": "EDG",
        "bounds": {"latitude": [40.0, 41.0], "longitude": [-54.0, -52.0]},
    }
    configuration["input_data"]["datasets"]["GOES-ABI"]["access"]["fallback_product"] = "ABI-L2-AODF"

    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path, "EDG"), configuration)

    assert bundle.metadata["product"] == "ABI-L2-AODF"
    assert all("ABI-L2-AODC" not in pattern for pattern in _FakeS3.calls)


def test_goes_acquisition_keeps_conus_product_inside_coverage(monkeypatch, tmp_path: Path) -> None:
    _install_fake_s3(monkeypatch, _remote_tree(tmp_path))

    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path), _configuration(tmp_path))

    assert bundle.metadata["product"] == "ABI-L2-AODC"
    assert bundle.metadata["product_selection"]["region_within_primary_coverage"] is True
    assert all("ABI-L2-AODF" not in pattern for pattern in _FakeS3.calls)


def test_goes_acquisition_returns_no_granules_when_region_not_in_granule(monkeypatch, tmp_path: Path) -> None:
    remote = _remote_tree(tmp_path)
    granule_directory = remote / "noaa-goes19/ABI-L2-AODF/2026/121/16"
    granule_directory.mkdir(parents=True)
    _write_granule(granule_directory / "OR_ABI-L2-AODF-M6_G19_s20261210160117.nc", time="2026-05-01T16:01:17Z", dqf_value=0)
    _install_fake_s3(monkeypatch, remote)
    configuration = _configuration(tmp_path)
    configuration["region"] = {"region_code": "SCL", "bounds": SCL_BOUNDS}
    configuration["input_data"]["datasets"]["GOES-ABI"]["access"]["satellite_order"] = ["noaa-goes19"]

    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path, "SCL"), configuration)

    assert len(bundle.data) == 0
    assert bundle.metadata["granules"] == 0
    assert bundle.metadata["files_by_satellite"] == {"noaa-goes19": []}


def test_field_of_regard_warns_when_region_is_outside_all_satellites(monkeypatch, tmp_path: Path) -> None:
    _install_fake_s3(monkeypatch, _remote_tree(tmp_path))
    configuration = _configuration(tmp_path)
    configuration["region"] = {
        "region_code": "EUR",
        "bounds": {"latitude": [49.0, 51.0], "longitude": [9.0, 11.0]},
    }

    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path, "EUR"), configuration)

    assert bundle.metadata["field_of_regard"] == {
        "noaa-goes19": 0.0,
        "noaa-goes16": 0.0,
        "noaa-goes18": 0.0,
        "noaa-goes17": 0.0,
    }
    assert bundle.metadata["warnings"][0]["kind"] == "field_of_regard"
    assert "outside" in bundle.metadata["warnings"][0]["message"]


def test_region_window_contains_every_region_pixel() -> None:
    from aqdatafusion.utils.goes_geometry import region_mask, region_window

    constants = satellite_constants("noaa-goes19")
    center_x, center_y = _scan_angles(-33.5, -71.0)
    x = np.linspace(center_x - 0.03, center_x + 0.03, 700)
    y = np.linspace(center_y + 0.03, center_y - 0.03, 700)
    latitude, longitude = fixed_grid_latlon(x, y, constants)
    inside = region_mask(latitude, longitude, SCL_BOUNDS)
    window = region_window(x, y, constants, SCL_BOUNDS)

    assert window is not None
    rows, columns = window
    window_mask = np.zeros_like(inside)
    window_mask[rows, columns] = True
    assert inside.any()
    assert np.all(window_mask[inside])
    assert window_mask.sum() < inside.size


def test_goes_subset_preprocesses_region_pixels(monkeypatch, tmp_path: Path) -> None:
    remote = _remote_tree(tmp_path)
    granule_directory = remote / "noaa-goes19/ABI-L2-AODF/2026/121/16"
    granule_directory.mkdir(parents=True)
    _write_chile_granule(granule_directory / "OR_ABI-L2-AODF-M6_G19_s20261210160117.nc", time="2026-05-01T16:01:17Z")
    _install_fake_s3(monkeypatch, remote)
    configuration = _configuration(tmp_path)
    configuration["region"] = {"region_code": "SCL", "bounds": SCL_BOUNDS}
    configuration["input_data"]["datasets"]["GOES-ABI"]["access"]["satellite_order"] = ["noaa-goes19"]
    bundle = GoesAbiAodDataSource().acquire(_request(tmp_path, "SCL"), configuration)

    result = GoesAbiAodPreprocessor().preprocess(bundle, configuration)

    assert result.data.sizes["time"] == 1
    assert int(result.data.aod550.notnull().sum()) > 0
    assert np.isclose(float(result.data.aod550.max()), 0.2)
    assert result.metadata["statistics"][0]["region_pixels"] > 0


def test_field_of_regard_has_no_warning_for_region_inside_goes_east_disk() -> None:
    fraction = visible_fraction(SCL_BOUNDS, satellite_constants("noaa-goes19"))
    assert fraction == 1.0


@pytest.mark.parametrize(
    "fractions, expected",
    [({"a": 0.0, "b": 0.0}, "outside"), ({"a": 0.4}, "partly"), ({"a": 1.0}, None), ({}, None)],
)
def test_field_of_regard_warning_levels(fractions, expected) -> None:
    from aqdatafusion.data_acquisition.goes_abi import _field_of_regard_warnings

    warnings = _field_of_regard_warnings(fractions)
    if expected is None:
        assert warnings == []
    else:
        assert expected in warnings[0]["message"]
