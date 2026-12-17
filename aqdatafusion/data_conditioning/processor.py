"""Optional DeepSensor DataProcessor lifecycle management."""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import numpy as np
import pandas as pd
import xarray as xr

_LOGGER = logging.getLogger(__name__)
_CANONICAL_DIMENSIONS = ("time", "lat", "lon")
_ALLOWED_DIMENSION_SETS = {frozenset(("time", "lat", "lon")), frozenset(("lat", "lon"))}


class DataProcessorManager:
    """Fit, reuse, and save one DeepSensor processor per experiment or fold.

    DeepSensor is imported only when a processor is requested. A factory can
    be injected for tests or for environments that provide a compatible
    processor implementation without importing the package here.
    """

    def __init__(self, configuration: Mapping[str, Any], factory: Any = None) -> None:
        self.configuration = configuration
        self.factory = factory
        self._passthrough_variables: dict[str, list[str]] = {}

    def processor_directory(self, fold_id: Any = None) -> Path:
        models = self.configuration.get("filepaths", {}).get("working", {}).get(
            "models_directory"
        )
        if not models:
            raise KeyError("filepaths.working.models_directory is required")
        name = "data_processor" if fold_id is None else f"data_processor_fold_{fold_id}"
        return Path(models).expanduser() / name

    def create(self) -> Any:
        factory = self._factory()
        settings = self.configuration.get("deepsensor", {}).get("data_processor", {})
        coordinate_names = settings.get("coordinate_names", ["lat", "lon"])
        if len(coordinate_names) != 2:
            raise ValueError("deepsensor.data_processor.coordinate_names must contain two names")
        kwargs = {
            "x1_name": coordinate_names[0],
            "x2_name": coordinate_names[1],
        }
        bounds = self.configuration.get("region", {}).get("bounds", {})
        latitude = bounds.get("latitude")
        longitude = bounds.get("longitude")
        if latitude and longitude:
            kwargs["x1_map"], kwargs["x2_map"] = _equal_span_coordinate_maps(
                latitude, longitude
            )
        return factory(**kwargs)

    def fit(
        self,
        datasets: Mapping[str, Any],
        *,
        processor: Any = None,
        methods: Optional[Mapping[str, str]] = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Fit a processor on training datasets and return transformed data."""

        processor = processor if processor is not None else self.create()
        configured = methods or self.configuration.get("deepsensor", {}).get(
            "data_processor", {}
        ).get("normalization_methods", {})
        processed: dict[str, Any] = {}
        for source_key, data in datasets.items():
            data = _prepare_processor_data(data)
            method = configured.get(source_key)
            passthrough = _degenerate_variables(data)
            self._passthrough_variables[source_key] = passthrough
            try:
                processed[source_key] = _process_with_passthrough(
                    processor, data, method, passthrough
                )
            except Exception as error:
                raise RuntimeError(
                    f"DeepSensor processing failed for source {source_key!r}"
                ) from error
        return processor, processed

    def transform(self, processor: Any, datasets: Mapping[str, Any]) -> dict[str, Any]:
        """Apply an already fitted processor without updating its statistics."""

        return {
            source_key: _process_with_passthrough(
                processor,
                _prepare_processor_data(data),
                self.configuration.get("deepsensor", {})
                .get("data_processor", {})
                .get("normalization_methods", {})
                .get(source_key),
                self._passthrough_variables.get(source_key, []),
            )
            for source_key, data in datasets.items()
        }

    def save(self, processor: Any, *, fold_id: Any = None) -> Path:
        directory = self.processor_directory(fold_id)
        directory.mkdir(parents=True, exist_ok=True)
        processor.save(str(directory))
        (directory / "processor_metadata.json").write_text(
            json.dumps({"passthrough_variables": self._passthrough_variables}, indent=2),
            encoding="utf-8",
        )
        return directory

    def load(self, *, fold_id: Any = None) -> Any:
        factory = self._factory()
        loader = getattr(factory, "load", None)
        directory = self.processor_directory(fold_id)
        if not directory.exists():
            raise FileNotFoundError(f"no saved DataProcessor exists at {directory}")
        metadata = directory / "processor_metadata.json"
        if metadata.exists():
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            self._passthrough_variables = saved.get("passthrough_variables", {})
        if loader is not None:
            return loader(str(directory))
        # DeepSensor restores its full saved configuration from the folder.
        return factory(str(directory))

    def unnormalise_values(
        self, processor: Any, var_id: str, values: Any, *, add_offset: bool = True
    ) -> Any:
        """Unnormalise prediction values for one variable.

        Set ``add_offset=False`` for scale-only quantities such as standard
        deviations, matching DeepSensor's own prediction unnormalisation.
        Variables passed through without normalisation (see
        ``_degenerate_variables``) have no DeepSensor normalisation parameters,
        so their values are already in original units and are returned as-is.
        """

        if any(var_id in names for names in self._passthrough_variables.values()):
            return np.asarray(values, dtype=float)
        return processor.map_array(values, var_id, unnorm=True, add_offset=add_offset)

    def fit_or_load(
        self,
        datasets: Mapping[str, Any],
        *,
        fold_id: Any = None,
        force_fit: bool = False,
        methods: Optional[Mapping[str, str]] = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reuse a saved processor or fit and save a new one."""

        directory = self.processor_directory(fold_id)
        if not force_fit and directory.exists():
            self._passthrough_variables = {
                source_key: _degenerate_variables(_prepare_processor_data(data))
                for source_key, data in datasets.items()
            }
            processor = self.load(fold_id=fold_id)
            return processor, self.transform(processor, datasets)
        processor, processed = self.fit(datasets, methods=methods)
        self.save(processor, fold_id=fold_id)
        return processor, processed

    def _factory(self) -> Any:
        if self.factory is not None:
            return self.factory
        try:
            from deepsensor.data import DataProcessor
        except ImportError as error:
            raise RuntimeError(
                "DeepSensor is required for DataProcessor operations; install it "
                "in the DeepSensor environment or inject a factory"
            ) from error
        return DataProcessor


def _equal_span_coordinate_maps(
    latitude: Any, longitude: Any
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return DeepSensor coordinate maps with equal latitude/longitude spans.

    DeepSensor requires x1 and x2 mappings of identical range.  The larger of
    the two spans is used for both, anchored at each axis's lower bound.
    """

    lat_min, lat_max = (float(value) for value in latitude)
    lon_min, lon_max = (float(value) for value in longitude)
    span = max(lat_max - lat_min, lon_max - lon_min)
    if span <= 0:
        raise ValueError("region bounds must have increasing latitude and longitude")
    return (lat_min, lat_min + span), (lon_min, lon_min + span)


def _prepare_processor_data(data: Any) -> Any:
    """Adapt monitor frames and gridded data to DeepSensor's data contract.

    Extra gridded dimensions, such as GEOS-CF ``forecast_lead_day``, are
    expanded into separate variables (``<name>_<dim>_<value>``) so every value
    remains available as a context channel.  Variables that still cannot be
    represented on a time/lat/lon grid are excluded with a warning.
    """

    if isinstance(data, xr.DataArray):
        extra = [dim for dim in data.dims if dim not in _CANONICAL_DIMENSIONS]
        if not extra:
            return data
        if data.name is None:
            raise ValueError("an unnamed DataArray with extra dimensions cannot be processed")
        data = data.to_dataset()
    if isinstance(data, xr.Dataset):
        return _prepare_dataset(data)
    if not isinstance(data, pd.DataFrame):
        return data
    if not isinstance(data, pd.DataFrame):
        return data
    required = [name for name in ("time", "lat", "lon") if name in data.columns]
    if len(required) != 3:
        return data
    frame = data.copy()
    # Site identity is used for splitting and remains in raw data, but is not
    # a science variable that DeepSensor should normalize.
    if "site_id" in frame.columns:
        frame = frame.drop(columns=["site_id"])
    return frame.set_index(required).sort_index()


def _prepare_dataset(dataset: xr.Dataset) -> xr.Dataset:
    """Expand extra dimensions into variables and drop unsupported variables."""

    extra_dims = sorted(
        {dim for variable in dataset.data_vars.values() for dim in variable.dims}
        - set(_CANONICAL_DIMENSIONS)
    )
    expanded = dataset.drop_dims(extra_dims, errors="ignore") if extra_dims else dataset
    for name, variable in dataset.data_vars.items():
        variable_extra = [dim for dim in variable.dims if dim in extra_dims]
        if not variable_extra:
            continue
        for new_name, selected in _expand_extra_dimensions(name, variable, variable_extra):
            if new_name in expanded.data_vars:
                raise ValueError(f"expanded variable name {new_name!r} already exists")
            expanded[new_name] = selected

    unsupported = [
        name
        for name, variable in expanded.data_vars.items()
        if frozenset(variable.dims) not in _ALLOWED_DIMENSION_SETS
    ]
    if unsupported:
        _LOGGER.warning(
            "excluding variables that cannot be represented on a time/lat/lon grid: %s",
            unsupported,
        )
        expanded = expanded.drop_vars(unsupported)
    # Source preprocessors may emit longitude before latitude.  DeepSensor's
    # gridded-data contract is order-sensitive, so normalize all supported
    # variables to the canonical dimension order before processing.
    for name, variable in expanded.data_vars.items():
        ordered_dims = tuple(
            dimension for dimension in _CANONICAL_DIMENSIONS if dimension in variable.dims
        )
        if variable.dims != ordered_dims:
            expanded[name] = variable.transpose(*ordered_dims)
    return expanded


def _expand_extra_dimensions(
    name: str, variable: xr.DataArray, dims: list[str]
) -> Iterator[tuple[str, xr.DataArray]]:
    """Yield one variable per combination of values along the extra dimensions."""

    labels = {
        dim: (
            variable[dim].values
            if dim in variable.coords
            else np.arange(variable.sizes[dim])
        )
        for dim in dims
    }
    for positions in itertools.product(*(range(len(labels[dim])) for dim in dims)):
        indexers = dict(zip(dims, positions))
        suffix = "".join(
            f"_{dim}_{labels[dim][position]}" for dim, position in indexers.items()
        )
        yield f"{name}{suffix}", variable.isel(indexers, drop=True)


def _degenerate_variables(data: Any) -> list[str]:
    """Find variables that cannot be normalized by a scale-based method."""

    if isinstance(data, xr.Dataset):
        result = []
        for name, variable in data.data_vars.items():
            count = variable.count()
            if hasattr(count.data, "compute"):
                count = count.compute()
            count_value = int(count.item())
            if count_value == 0:
                result.append(name)
                continue
            spread = variable.std(skipna=True)
            if hasattr(spread.data, "compute"):
                spread = spread.compute()
            if not np.isfinite(float(spread)) or float(spread) == 0.0:
                result.append(name)
        return result
    if isinstance(data, pd.DataFrame):
        return [
            name
            for name in data.columns
            if pd.api.types.is_numeric_dtype(data[name])
            and (
                data[name].notna().sum() == 0
                or not np.isfinite(float(data[name].std(skipna=True)))
                or float(data[name].std(skipna=True)) == 0.0
            )
        ]
    return []


def _process_with_passthrough(
    processor: Any,
    data: Any,
    method: Optional[str],
    passthrough_names: list[str],
) -> Any:
    """Normalize varying variables and coordinate-map degenerate variables."""

    if not passthrough_names:
        return processor(data, method=method) if method else processor(data)
    if isinstance(data, xr.Dataset):
        active_names = [name for name in data.data_vars if name not in passthrough_names]
        active = data[active_names] if active_names else None
        passthrough = data[passthrough_names]
        processed_active = (
            processor(active, method=method) if active is not None and active_names and method
            else processor(active) if active is not None and active_names else None
        )
        processed_passthrough = processor.map_coords(passthrough)
        if processed_active is None:
            return processed_passthrough
        return xr.merge([processed_active, processed_passthrough], compat="override")
    if isinstance(data, pd.DataFrame):
        active_names = [name for name in data.columns if name not in passthrough_names]
        active = data[active_names] if active_names else None
        passthrough = data[passthrough_names]
        processed_active = (
            processor(active, method=method) if active is not None and active_names and method
            else processor(active) if active is not None and active_names else None
        )
        processed_passthrough = processor.map_coords(passthrough)
        if processed_active is None:
            return processed_passthrough
        return pd.concat([processed_active, processed_passthrough], axis=1)
    return processor(data, method=method) if method else processor(data)


__all__ = ["DataProcessorManager"]
