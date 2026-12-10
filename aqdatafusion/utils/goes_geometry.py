"""GOES ABI fixed-grid geometry: geolocation, region windows, and field of regard."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


GRS80_SEMI_MAJOR_AXIS = 6378137.0
GRS80_SEMI_MINOR_AXIS = 6356752.31414
PERSPECTIVE_POINT_HEIGHT = 35786023.0
SATELLITE_LONGITUDE = {
    "noaa-goes19": -75.0,
    "noaa-goes16": -75.0,
    "noaa-goes18": -137.0,
    "noaa-goes17": -137.0,
}
WINDOW_STRIDE = 16


def projection_constants(attributes: Mapping[str, Any]) -> dict[str, float]:
    """Return the fixed-grid projection constants from a GOES projection variable."""
    return {
        "perspective_point_height": float(attributes["perspective_point_height"]),
        "semi_major_axis": float(attributes["semi_major_axis"]),
        "semi_minor_axis": float(attributes["semi_minor_axis"]),
        "longitude_of_projection_origin": float(attributes["longitude_of_projection_origin"]),
    }


def satellite_constants(satellite: str) -> dict[str, float] | None:
    """Return nominal projection constants for a configured GOES satellite."""
    longitude = SATELLITE_LONGITUDE.get(satellite)
    if longitude is None:
        return None
    return {
        "perspective_point_height": PERSPECTIVE_POINT_HEIGHT,
        "semi_major_axis": GRS80_SEMI_MAJOR_AXIS,
        "semi_minor_axis": GRS80_SEMI_MINOR_AXIS,
        "longitude_of_projection_origin": longitude,
    }


def fixed_grid_latlon(
    x: np.ndarray, y: np.ndarray, constants: Mapping[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Geolocate fixed-grid scan angles (radians) on the grid defined by ``y`` and ``x``."""
    height = constants["perspective_point_height"] + constants["semi_major_axis"]
    equatorial = constants["semi_major_axis"]
    polar = constants["semi_minor_axis"]
    origin = constants["longitude_of_projection_origin"]
    X, Y = np.meshgrid(x, y)
    coefficient_a = np.sin(X) ** 2 + np.cos(X) ** 2 * (
        np.cos(Y) ** 2 + (equatorial**2 / polar**2) * np.sin(Y) ** 2
    )
    coefficient_b = -2 * height * np.cos(X) * np.cos(Y)
    coefficient_c = height**2 - equatorial**2
    discriminant = coefficient_b**2 - 4 * coefficient_a * coefficient_c
    with np.errstate(invalid="ignore", divide="ignore"):
        radius = np.where(
            discriminant >= 0,
            (-coefficient_b - np.sqrt(np.maximum(discriminant, 0)))
            / (2 * coefficient_a),
            np.nan,
        )
        s_x = radius * np.cos(X) * np.cos(Y)
        s_y = -radius * np.sin(X)
        s_z = radius * np.cos(X) * np.sin(Y)
        latitude = np.degrees(
            np.arctan(
                (equatorial**2 / polar**2)
                * s_z
                / np.sqrt((height - s_x) ** 2 + s_y**2)
            )
        )
        longitude = origin - np.degrees(np.arctan2(s_y, height - s_x))
    return latitude, longitude


def region_mask(
    latitude: np.ndarray, longitude: np.ndarray, bounds: Mapping[str, Any]
) -> np.ndarray:
    """Return the half-open region mask used for GOES pixel selection."""
    return (
        np.isfinite(latitude)
        & np.isfinite(longitude)
        & (latitude >= float(bounds["latitude"][0]))
        & (latitude < float(bounds["latitude"][1]))
        & (longitude >= float(bounds["longitude"][0]))
        & (longitude < float(bounds["longitude"][1]))
    )


def region_window(
    x: np.ndarray,
    y: np.ndarray,
    constants: Mapping[str, float],
    bounds: Mapping[str, Any],
    stride: int = WINDOW_STRIDE,
) -> tuple[slice, slice] | None:
    """Return the ``(y, x)`` index slices covering the region, or ``None``.

    Geolocation is evaluated on a coarse sample of the grid to locate the
    region, then the window is padded by one stride so every pixel inside the
    region lies within it.  Only the window needs full-resolution geolocation.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return None
    sample_x = _sample_indices(len(x), stride)
    sample_y = _sample_indices(len(y), stride)
    latitude, longitude = fixed_grid_latlon(x[sample_x], y[sample_y], constants)
    inside = region_mask(latitude, longitude, bounds)
    if not inside.any():
        return None
    rows = np.flatnonzero(inside.any(axis=1))
    columns = np.flatnonzero(inside.any(axis=0))
    y_start = max(0, int(sample_y[rows[0]]) - stride)
    y_stop = min(len(y), int(sample_y[rows[-1]]) + stride + 1)
    x_start = max(0, int(sample_x[columns[0]]) - stride)
    x_stop = min(len(x), int(sample_x[columns[-1]]) + stride + 1)
    return slice(y_start, y_stop), slice(x_start, x_stop)


def visible_fraction(
    bounds: Mapping[str, Any], constants: Mapping[str, float], samples: int = 11
) -> float:
    """Return the fraction of sampled region points inside the satellite's field of regard.

    A point is visible when its outward ellipsoid normal points toward the
    satellite, which is the limit of the GOES Earth disk.
    """
    latitude = np.linspace(float(bounds["latitude"][0]), float(bounds["latitude"][1]), samples)
    longitude = np.linspace(float(bounds["longitude"][0]), float(bounds["longitude"][1]), samples)
    lat, lon = np.meshgrid(latitude, longitude)
    phi = np.radians(lat)
    lam = np.radians(lon - constants["longitude_of_projection_origin"])
    equatorial = constants["semi_major_axis"]
    polar = constants["semi_minor_axis"]
    eccentricity_squared = 1.0 - (polar / equatorial) ** 2
    radius_of_curvature = equatorial / np.sqrt(1.0 - eccentricity_squared * np.sin(phi) ** 2)
    satellite_distance = constants["perspective_point_height"] + equatorial
    satellite_dot_normal = satellite_distance * np.cos(phi) * np.cos(lam)
    point_dot_normal = radius_of_curvature * (
        np.cos(phi) ** 2 + (polar / equatorial) ** 2 * np.sin(phi) ** 2
    )
    return float(np.mean(satellite_dot_normal - point_dot_normal >= 0))


def _sample_indices(length: int, stride: int) -> np.ndarray:
    indices = np.arange(0, length, stride)
    if indices[-1] != length - 1:
        indices = np.append(indices, length - 1)
    return indices


__all__ = [
    "PERSPECTIVE_POINT_HEIGHT",
    "SATELLITE_LONGITUDE",
    "WINDOW_STRIDE",
    "fixed_grid_latlon",
    "projection_constants",
    "region_mask",
    "region_window",
    "satellite_constants",
    "visible_fraction",
]
