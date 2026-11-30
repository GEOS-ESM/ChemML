"""Grid normalization shared by the TEMPO preprocessors."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import xarray as xr


def normalize_tempo_grid(
    dataset: xr.Dataset,
    configuration: Mapping[str, Any],
    source_key: str,
    variables: Sequence[str],
) -> xr.Dataset:
    """Normalize a TEMPO subset to the configured region grid.

    TEMPO subsets from separate granules can contain the same nominal grid
    cell with slightly different coordinate arrays.  Letting xarray align
    those arrays during concatenation creates duplicate latitude/longitude
    labels and apparent missing stripes.  Map each source coordinate to its
    configured cell center first, combine duplicate labels with a NaN-aware
    mean, and explicitly restore the complete region grid.
    """

    source = configuration.get("input_data", {}).get("datasets", {}).get(
        source_key, {}
    )
    resolution = float(
        source.get("regridding", {}).get("latlon_resolution", 0.02)
    )
    bounds = configuration["region"]["bounds"]
    latitude = _grid_axis(bounds["latitude"], resolution)
    longitude = _grid_axis(bounds["longitude"], resolution)

    current = dataset[list(variables)]
    lat_indices = _nearest_indices(
        np.asarray(current["lat"].values), latitude, resolution
    )
    lon_indices = _nearest_indices(
        np.asarray(current["lon"].values), longitude, resolution
    )
    current = current.isel(
        lat=np.flatnonzero(lat_indices >= 0),
        lon=np.flatnonzero(lon_indices >= 0),
    )
    lat_indices = lat_indices[lat_indices >= 0]
    lon_indices = lon_indices[lon_indices >= 0]
    current = current.assign_coords(
        lat=("lat", latitude[lat_indices]),
        lon=("lon", longitude[lon_indices]),
    )

    # Grouping collapses duplicate labels produced by overlapping granules or
    # source coordinate rounding.  skipna=True retains a valid value when a
    # duplicate partner is missing after source QC.
    current = current.groupby("lat").mean(dim="lat", skipna=True)
    current = current.groupby("lon").mean(dim="lon", skipna=True)
    return current.reindex(lat=latitude, lon=longitude)


def _grid_axis(bounds: Sequence[float], resolution: float) -> np.ndarray:
    start, end = map(float, bounds)
    count = int(np.ceil((end - start) / resolution - 1.0e-9))
    return start + (np.arange(count, dtype=float) + 0.5) * resolution


def _nearest_indices(
    values: np.ndarray, target: np.ndarray, resolution: float
) -> np.ndarray:
    """Return nearest target indices, or -1 for coordinates outside tolerance."""

    values = np.asarray(values, dtype=float)
    indices = np.rint((values - target[0]) / resolution).astype(int)
    valid = (indices >= 0) & (indices < len(target))
    distance = np.full(values.shape, np.inf, dtype=float)
    distance[valid] = np.abs(values[valid] - target[indices[valid]])
    valid &= distance <= max(resolution * 0.25, 1.0e-6)
    return np.where(valid, indices, -1)


__all__ = ["normalize_tempo_grid"]
