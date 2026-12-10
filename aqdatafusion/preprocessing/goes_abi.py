"""Quality control, geolocation, regridding, and hourly GOES ABI AOD."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

from aqdatafusion.contracts import DatasetBundle
from aqdatafusion.utils.goes_geometry import (
    fixed_grid_latlon,
    projection_constants,
    region_mask,
    region_window,
)
from aqdatafusion.utils.regridding import regrid_irregular_to_grid


VARIABLE = "aod550"


class GoesAbiAodPreprocessor:
    """Apply GOES AOD QC and return hourly, 0.02-degree gridded data."""

    source_key = "GOES-ABI"

    def preprocess(
        self, dataset: DatasetBundle, configuration: Mapping[str, Any]
    ) -> DatasetBundle:
        source = configuration.get("input_data", {}).get("datasets", {}).get(
            self.source_key, {}
        )
        quality = source.get("quality_control", {})
        files_by_satellite = dataset.metadata.get("files_by_satellite", {})
        if not files_by_satellite:
            files_by_satellite = {"unknown": [str(path) for path in dataset.data]}
        satellite_order = dataset.metadata.get(
            "satellite_order", list(files_by_satellite)
        )
        requested_start = _timestamp(dataset.metadata.get("requested_start_time"))
        requested_end = _timestamp(dataset.metadata.get("requested_end_time"))
        frames: list[pd.DataFrame] = []
        statistics: list[dict[str, Any]] = []
        for satellite in satellite_order:
            for file_name in files_by_satellite.get(satellite, []):
                frame, stats = _read_and_filter(
                    Path(file_name), quality, configuration, satellite
                )
                if requested_start is not None:
                    frame = frame[frame["time"] >= requested_start]
                if requested_end is not None:
                    frame = frame[frame["time"] < requested_end]
                statistics.append(stats)
                if not frame.empty:
                    frames.append(frame)

        if not frames:
            return DatasetBundle(
                self.source_key,
                _empty_dataset(configuration),
                {
                    **dataset.metadata,
                    "preprocessed": True,
                    "timestamps_utc": True,
                    "quality_control": quality,
                    "statistics": statistics,
                },
                list(dataset.errors),
            )

        combined = pd.concat(frames, ignore_index=True)
        combined["hour"] = combined["time"].dt.floor("h")
        # Prefer the configured satellite order for each hour. This permits a
        # later satellite to supply an hour when an earlier one has no valid
        # retrievals after QC.
        rank = {name: index for index, name in enumerate(satellite_order)}
        chosen = (
            combined.assign(__rank=combined["satellite"].map(rank).fillna(999))
            .sort_values(["hour", "__rank"])
            .groupby("hour", as_index=False, sort=True)
            .first()
        )
        # ``first`` above selects one row, not one satellite. Re-select all
        # observations belonging to the chosen satellite for each hour.
        selected = combined.merge(
            chosen[["hour", "satellite"]], on=["hour", "satellite"], how="inner"
        )
        selected["time"] = (
            selected["hour"] + pd.Timedelta(minutes=30)
        ).dt.tz_localize(None)
        gridded = regrid_irregular_to_grid(
            selected[["lat", "lon", "time", VARIABLE]],
            configuration,
            source_key=self.source_key,
        )
        grouped = gridded.groupby(["time", "lat", "lon"], as_index=False)[VARIABLE].mean()
        data = grouped.set_index(["time", "lat", "lon"])[VARIABLE].to_xarray()
        data = data.reindex(
            time=pd.DatetimeIndex(sorted(selected["time"].unique())).tz_localize(None),
            lat=_lat_centers(configuration),
            lon=_lon_centers(configuration),
        )
        result = xr.Dataset({VARIABLE: data})
        return DatasetBundle(
            self.source_key,
            result,
            {
                **dataset.metadata,
                "preprocessed": True,
                "timestamps_utc": True,
                "quality_control": quality,
                "statistics": statistics,
                "hourly_aggregation": "mean after quality control and spatial regridding",
                "timestamp_convention": "UTC center of hour",
                "satellite_fallback": "configured satellite order per UTC hour",
            },
            list(dataset.errors),
        )


def _read_and_filter(
    path: Path,
    quality: Mapping[str, Any],
    configuration: Mapping[str, Any],
    satellite: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    with Dataset(path) as root:
        x = np.asarray(root.variables["x"][:], dtype=float)
        y = np.asarray(root.variables["y"][:], dtype=float)
        projection = root.variables["goes_imager_projection"]
        constants = projection_constants(
            {name: projection.getncattr(name) for name in projection.ncattrs()}
        )
        timestamp = pd.to_datetime(
            root.getncattr("time_coverage_start"), utc=True, format="mixed"
        )
        window = region_window(x, y, constants, configuration["region"]["bounds"])
        if window is None:
            stats = {
                "file": path.name,
                "satellite": satellite,
                "time": timestamp.isoformat(),
                "region_pixels": 0,
                "qc_valid_pixels": 0,
            }
            return pd.DataFrame(columns=["lat", "lon", "time", VARIABLE, "satellite"]), stats
        rows, columns = window
        aod = _array(root.variables["AOD"][rows, columns])
        dqf = _array(root.variables["DQF"][rows, columns])
        latitude, longitude = fixed_grid_latlon(x[columns], y[rows], constants)
        region = region_mask(latitude, longitude, configuration["region"]["bounds"])
        dqf_max = int(quality.get("dqf_max", 1))
        aod_min = float(quality.get("aod_min", 0.0))
        aod_max = float(quality.get("aod_max", 5.0))
        mask = (
            region
            & np.isfinite(aod)
            & (dqf <= dqf_max)
            & np.isfinite(dqf)
            & (aod >= aod_min)
            & (aod <= aod_max)
        )
        stats = {
            "file": path.name,
            "satellite": satellite,
            "time": timestamp.isoformat(),
            "region_pixels": int(region.sum()),
            "qc_valid_pixels": int(mask.sum()),
        }
        if not mask.any():
            return pd.DataFrame(columns=["lat", "lon", "time", VARIABLE, "satellite"]), stats
        return pd.DataFrame(
            {
                "lat": latitude[mask],
                "lon": longitude[mask],
                "time": timestamp,
                VARIABLE: aod[mask],
                "satellite": satellite,
            }
        ), stats


def _array(variable: Any) -> np.ndarray:
    values = variable[:]
    if np.ma.isMaskedArray(values):
        values = values.astype(float).filled(np.nan)
    return np.asarray(values, dtype=float).squeeze()


def _timestamp(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _lat_centers(configuration: Mapping[str, Any]) -> np.ndarray:
    bounds = configuration["region"]["bounds"]["latitude"]
    resolution = float(configuration["input_data"]["datasets"]["GOES-ABI"]["regridding"]["latlon_resolution"])
    return bounds[0] + (np.arange(int(np.ceil((bounds[1] - bounds[0]) / resolution))) + 0.5) * resolution


def _lon_centers(configuration: Mapping[str, Any]) -> np.ndarray:
    bounds = configuration["region"]["bounds"]["longitude"]
    resolution = float(configuration["input_data"]["datasets"]["GOES-ABI"]["regridding"]["latlon_resolution"])
    return bounds[0] + (np.arange(int(np.ceil((bounds[1] - bounds[0]) / resolution))) + 0.5) * resolution


def _empty_dataset(configuration: Mapping[str, Any]) -> xr.Dataset:
    lat, lon = _lat_centers(configuration), _lon_centers(configuration)
    return xr.Dataset(
        {VARIABLE: (("time", "lat", "lon"), np.empty((0, len(lat), len(lon))))},
        coords={"time": [], "lat": lat, "lon": lon},
    )


__all__ = ["GoesAbiAodPreprocessor", "VARIABLE"]
