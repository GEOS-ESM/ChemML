"""Shared time-handling conventions for ChemML.

Canonical convention:

- Stored, NetCDF, xarray, and DeepSensor times are timezone-naive UTC with
  ``datetime64[ns]`` precision (``naive_utc_ns``).
- pandas computations and comparisons use timezone-aware UTC (``utc``).
- Naive inputs are interpreted as UTC; aware inputs are converted to UTC.
- Local time is used only for display, diurnal grouping, and day boundaries,
  via the configured region timezone.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

NS_UNIT = "ns"


def utc(value: Any) -> pd.Timestamp:
    """Return a single timezone-aware UTC ``Timestamp``."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def utc_index(values: Any) -> pd.DatetimeIndex:
    """Return a timezone-aware UTC ``DatetimeIndex`` from any time-like input.

    Strings and numeric values are parsed with ``utc=True`` semantics; naive
    values are interpreted as UTC. Unparseable values raise ``ValueError``.
    """

    return pd.DatetimeIndex(pd.to_datetime(values, utc=True, format="mixed"))


def naive_utc(value: Any) -> pd.Timestamp:
    """Return a timezone-naive UTC ``Timestamp`` at nanosecond precision."""

    return utc(value).tz_convert(None).as_unit(NS_UNIT)


def naive_utc_ns(values: Any) -> pd.DatetimeIndex:
    """Return timezone-naive UTC times at nanosecond precision.

    This is the canonical form for xarray coordinates, NetCDF partitions, and
    DeepSensor task times.
    """

    index = utc_index(values)
    return pd.DatetimeIndex(index.tz_convert(None).as_unit(NS_UNIT))


def naive_utc_ns_int(values: Any) -> np.ndarray:
    """Return naive UTC nanosecond integers, safe for comparisons and sorting."""

    return naive_utc_ns(values).asi8
