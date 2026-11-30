"""Apply configured source prefixes to model-facing variables."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
import xarray as xr


def apply_variable_prefix(
    data: Any,
    source_key: str,
    configuration: Mapping[str, Any],
) -> Any:
    """Prefix science variables without changing coordinates or site fields."""

    source = configuration.get("input_data", {}).get("datasets", {}).get(
        source_key, {}
    )
    prefix = str(source.get("variable_prefix", f"{source_key}_"))
    if isinstance(data, pd.DataFrame):
        coordinate_names = source.get("coordinate_names", {})
        protected = {
            source.get("site_id", "site_id"),
            coordinate_names.get("time", "time"),
            coordinate_names.get("latitude", "lat"),
            coordinate_names.get("longitude", "lon"),
        }
        rename = {
            name: name if name in protected or name.startswith(prefix) else prefix + name
            for name in data.columns
        }
        return data.rename(columns=rename)
    if isinstance(data, xr.Dataset):
        rename = {
            name: name if name.startswith(prefix) else prefix + name
            for name in data.data_vars
        }
        return data.rename(rename)
    raise TypeError("data must be a pandas DataFrame or xarray Dataset")


__all__ = ["apply_variable_prefix"]
