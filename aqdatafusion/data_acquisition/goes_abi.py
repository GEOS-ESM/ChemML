"""Public NOAA S3 acquisition for GOES ABI aerosol optical depth."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from aqdatafusion.contracts import DataRequest, DatasetBundle
from aqdatafusion.data_acquisition.base import AcquisitionError
from aqdatafusion.data_acquisition.generic import RemoteDataSource
from aqdatafusion.utils.goes_geometry import (
    projection_constants,
    region_window,
    satellite_constants,
    visible_fraction,
)


SATELLITE_ORDER = ("noaa-goes19", "noaa-goes16", "noaa-goes18", "noaa-goes17")
PRODUCT = "ABI-L2-AODC"
FALLBACK_PRODUCT = "ABI-L2-AODF"
# Approximate footprint of the CONUS-sector AODC product, measured from a
# GOES-19 granule and rounded inward so that borderline regions fall back.
PRODUCT_COVERAGE = {"latitude": (14.6, 56.6), "longitude": (-151.6, -53.0)}


class GoesAbiAodDataSource(RemoteDataSource):
    """Acquire GOES ABI AOD granules from the anonymous NOAA S3 bucket.

    The primary ``ABI-L2-AODC`` (CONUS sector) product is used when the region
    lies entirely within its footprint.  Otherwise the ``ABI-L2-AODF`` (full
    disk) product is acquired, which covers the region because it is a
    superset of the CONUS sector.

    Satellite selection is performed independently for each UTC hour.  The
    configured satellite order is used, so a satellite with no files for an
    hour does not prevent a later satellite from supplying that hour.
    """

    source_key = "GOES-ABI"

    def __init__(self, logger: Any = None) -> None:
        self.logger = logger
        super().__init__(self.source_key, self._download)

    def _download(
        self, request: DataRequest, configuration: Mapping[str, Any]
    ) -> DatasetBundle:
        try:
            import s3fs
        except ImportError as error:
            raise AcquisitionError(
                "s3fs is required for GOES-ABI acquisition", kind="dependency"
            ) from error

        if request.start_time is None or request.end_time is None:
            raise AcquisitionError(
                "GOES-ABI acquisition requires a UTC start and end time",
                kind="configuration",
            )
        source = configuration.get("input_data", {}).get("datasets", {}).get(
            self.source_key, {}
        )
        access = source.get("access", {})
        product, product_selection = _select_product(configuration, access)
        satellite_order = tuple(access.get("satellite_order", SATELLITE_ORDER))
        if not satellite_order:
            raise AcquisitionError(
                "GOES-ABI access.satellite_order cannot be empty",
                kind="configuration",
            )
        bounds = configuration["region"]["bounds"]
        field_of_regard = _field_of_regard(satellite_order, bounds)
        warnings = _field_of_regard_warnings(field_of_regard)
        start = _utc_timestamp(request.start_time)
        end = _utc_timestamp(request.end_time)
        hours = pd.date_range(start.floor("h"), end, freq="1h", inclusive="left")

        try:
            fs = s3fs.S3FileSystem(anon=True)
        except Exception as error:
            raise AcquisitionError(
                "Could not initialize anonymous NOAA S3 access for GOES-ABI",
                kind="access",
                retryable=True,
                details=str(error),
            ) from error

        remote_by_satellite: dict[str, list[str]] = {}
        selected_satellites: dict[str, str] = {}
        candidates_by_satellite_hour: dict[tuple[str, pd.Timestamp], list[str]] = {}
        days = pd.date_range(
            hours[0].normalize(), hours[-1].normalize(), freq="1D"
        ) if len(hours) else pd.DatetimeIndex([])
        for day in days:
            for satellite in satellite_order:
                prefix = f"{satellite}/{product}/{day.year}/{day.day_of_year:03d}"
                try:
                    candidates = [
                        str(path)
                        for path in fs.glob(f"{prefix}/*/*.nc")
                        if str(path).endswith(".nc")
                    ]
                except FileNotFoundError:
                    candidates = []
                except Exception as error:
                    raise AcquisitionError(
                        f"GOES-ABI S3 listing failed for {prefix}",
                        kind="search",
                        retryable=True,
                        details=str(error),
                    ) from error
                for hour in hours[hours.normalize() == day]:
                    hour_candidates = [
                        path for path in candidates if f"/{hour.hour:02d}/" in path
                    ]
                    if hour_candidates:
                        candidates_by_satellite_hour[(satellite, hour)] = sorted(
                            hour_candidates
                        )

        for hour in hours:
            selected = None
            for satellite in satellite_order:
                candidates = candidates_by_satellite_hour.get((satellite, hour), [])
                if candidates:
                    if selected is None:
                        selected = satellite
                    remote_by_satellite.setdefault(satellite, []).extend(candidates)
            if selected is not None:
                selected_satellites[hour.isoformat()] = selected

        for satellite, paths in remote_by_satellite.items():
            remote_by_satellite[satellite] = list(dict.fromkeys(paths))

        remotes = [path for paths in remote_by_satellite.values() for path in paths]
        if not remotes:
            return DatasetBundle(
                self.source_key,
                [],
                {
                    "product": product,
                    "product_selection": product_selection,
                    "field_of_regard": field_of_regard,
                    "warnings": warnings,
                    "satellite_order": list(satellite_order),
                    "selected_satellites": selected_satellites,
                    "granules": 0,
                    "requested_start_time": request.start_time.isoformat(),
                    "requested_end_time": request.end_time.isoformat(),
                },
                [],
            )

        temporary_directory = Path(
            request.metadata.get("temporary_directory")
            or access.get("temporary_directory", ".tmp")
        )
        temporary_directory.mkdir(parents=True, exist_ok=True)
        # Only the region's pixels are transferred: each granule is read
        # through byte-range requests and written as a small local subset.
        staged: dict[str, Path] = {}
        try:
            for remote in remotes:
                local = temporary_directory / Path(remote).name
                if _stage_region_subset(fs, remote, local, bounds):
                    staged[remote] = local
        except AcquisitionError:
            raise
        except Exception as error:
            raise AcquisitionError(
                "GOES-ABI S3 download failed",
                kind="download",
                retryable=True,
                details=str(error),
            ) from error
        paths = list(staged.values())

        # Retain the satellite grouping needed by the preprocessor's quality
        # fallback logic. All available satellites are staged so a preferred
        # satellite with no valid retrievals can fall through to the next one.
        files_by_satellite = {
            satellite: [
                str(staged[remote])
                for remote in remotes_for_satellite
                if remote in staged
            ]
            for satellite, remotes_for_satellite in remote_by_satellite.items()
        }
        return DatasetBundle(
            self.source_key,
            paths,
            {
                "product": product,
                "product_selection": product_selection,
                "field_of_regard": field_of_regard,
                "warnings": warnings,
                "satellite_order": list(satellite_order),
                "selected_satellites": selected_satellites,
                "files_by_satellite": files_by_satellite,
                "remote_files": list(staged),
                "granules": len(paths),
                "requested_start_time": request.start_time.isoformat(),
                "requested_end_time": request.end_time.isoformat(),
            },
            [],
        )


def _select_product(
    configuration: Mapping[str, Any], access: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    primary = str(access.get("product", PRODUCT))
    fallback = access.get("fallback_product", FALLBACK_PRODUCT)
    fallback = str(fallback) if fallback else None
    coverage = access.get("product_coverage")
    if coverage is None and primary == PRODUCT:
        coverage = PRODUCT_COVERAGE
    bounds = configuration["region"]["bounds"]
    within = coverage is None or _within_coverage(bounds, coverage)
    selected = primary if within or fallback is None else fallback
    return selected, {
        "primary_product": primary,
        "fallback_product": fallback,
        "region_within_primary_coverage": within,
        "selected_product": selected,
    }


def _within_coverage(bounds: Mapping[str, Any], coverage: Mapping[str, Any]) -> bool:
    latitude = [float(value) for value in bounds["latitude"]]
    longitude = [float(value) for value in bounds["longitude"]]
    coverage_latitude = [float(value) for value in coverage["latitude"]]
    coverage_longitude = [float(value) for value in coverage["longitude"]]
    return (
        min(latitude) >= coverage_latitude[0]
        and max(latitude) <= coverage_latitude[1]
        and min(longitude) >= coverage_longitude[0]
        and max(longitude) <= coverage_longitude[1]
    )


def _field_of_regard(
    satellite_order: tuple[str, ...], bounds: Mapping[str, Any]
) -> dict[str, float]:
    fractions: dict[str, float] = {}
    for satellite in satellite_order:
        constants = satellite_constants(satellite)
        if constants is not None:
            fractions[satellite] = round(visible_fraction(bounds, constants), 4)
    return fractions


def _field_of_regard_warnings(field_of_regard: Mapping[str, float]) -> list[dict[str, str]]:
    if not field_of_regard:
        return []
    best = max(field_of_regard.values())
    if best <= 0.0:
        return [
            {
                "kind": "field_of_regard",
                "message": "region is outside the GOES field of regard for all configured satellites",
            }
        ]
    if best < 1.0:
        return [
            {
                "kind": "field_of_regard",
                "message": (
                    "region is only partly inside the GOES field of regard "
                    f"(best visible fraction {best:.2f})"
                ),
            }
        ]
    return []


def _stage_region_subset(fs: Any, remote: str, local: Path, bounds: Mapping[str, Any]) -> bool:
    """Write a local subset of a remote granule covering the region.

    Returns ``False`` when no pixel of the granule falls inside the region.
    Raw values and CF attributes are copied unchanged so the preprocessor's
    decoding of scale factors and fill values is identical for subsets.
    """
    try:
        import h5py
    except ImportError as error:
        raise AcquisitionError(
            "h5py is required for GOES-ABI region subsetting", kind="dependency"
        ) from error
    with fs.open(remote, "rb") as handle, h5py.File(handle, "r") as root:
        x_variable = root["x"]
        y_variable = root["y"]
        projection = root["goes_imager_projection"]
        window = region_window(
            _scaled(x_variable),
            _scaled(y_variable),
            projection_constants(_attributes(projection)),
            bounds,
        )
        if window is None:
            return False
        rows, columns = window
        contents = [
            _variable_copy("x", x_variable, ("x",), x_variable[columns]),
            _variable_copy("y", y_variable, ("y",), y_variable[rows]),
            _variable_copy("goes_imager_projection", projection, (), projection[()]),
            _variable_copy("AOD", root["AOD"], ("y", "x"), root["AOD"][rows, columns]),
            _variable_copy("DQF", root["DQF"], ("y", "x"), root["DQF"][rows, columns]),
        ]
        time_coverage_start = _text(root.attrs["time_coverage_start"])
    _write_subset(local, contents, time_coverage_start, rows, columns)
    return True


def _variable_copy(
    name: str, source: Any, dimensions: tuple[str, ...], data: Any
) -> dict[str, Any]:
    return {
        "name": name,
        "dimensions": dimensions,
        "dtype": source.dtype,
        "attributes": _attributes(source),
        "data": data,
    }


def _write_subset(
    local: Path,
    contents: list[dict[str, Any]],
    time_coverage_start: str,
    rows: slice,
    columns: slice,
) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(local, "w") as output:
        output.createDimension("y", rows.stop - rows.start)
        output.createDimension("x", columns.stop - columns.start)
        for content in contents:
            attributes = dict(content["attributes"])
            fill_value = attributes.pop("_FillValue", None)
            variable = output.createVariable(
                content["name"],
                content["dtype"],
                content["dimensions"],
                fill_value=fill_value,
            )
            for key, value in attributes.items():
                variable.setncattr(key, value)
            # Raw values are written as stored; scale and offset are restored
            # from the copied attributes when the preprocessor reads them.
            variable.set_auto_maskandscale(False)
            if content["dimensions"]:
                variable[:] = content["data"]
            else:
                variable.assignValue(content["data"])
        output.setncattr("time_coverage_start", time_coverage_start)


_STRUCTURAL_ATTRIBUTES = {
    "CLASS",
    "NAME",
    "DIMENSION_LIST",
    "REFERENCE_LIST",
    "_Netcdf4Dimid",
    "_Netcdf4Coordinates",
}


def _attributes(source: Any) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    for key in source.attrs:
        if key in _STRUCTURAL_ATTRIBUTES:
            continue
        value = source.attrs[key]
        if isinstance(value, bytes):
            value = value.decode()
        array = np.asarray(value)
        if array.dtype.kind == "O":
            continue
        attributes[key] = array.item() if array.size == 1 else array
    return attributes


def _scaled(variable: Any) -> np.ndarray:
    values = np.asarray(variable[...], dtype=float)
    attributes = _attributes(variable)
    if "scale_factor" in attributes:
        values = values * float(attributes["scale_factor"])
    if "add_offset" in attributes:
        values = values + float(attributes["add_offset"])
    return values


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode()
    return str(np.asarray(value).item())


def _utc_timestamp(value: datetime) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(timezone.utc)
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp


__all__ = [
    "FALLBACK_PRODUCT",
    "PRODUCT",
    "PRODUCT_COVERAGE",
    "SATELLITE_ORDER",
    "GoesAbiAodDataSource",
]
