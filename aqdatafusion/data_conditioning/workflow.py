"""High-level multi-source time conditioning and verification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd
import numpy as np
import xarray as xr

from .alignment import align_to_reference_times, build_reference_times, validate_evenly_spaced
from .features import (
    add_geos_cf_features,
    engineer_satellite_features,
    resampled_mean,
    select_geos_cf_analysis,
)
from .pipeline import load_conditioned_sources


@dataclass
class TrainingTestingData:
    """Raw and normalized train/test datasets for one experiment split."""

    training: dict[str, Any]
    testing: dict[str, Any]
    testing_context: dict[str, Any]
    processor: Any
    raw_training: dict[str, Any]
    raw_testing: dict[str, Any]
    raw_testing_context: dict[str, Any]
    metadata: dict[str, Any]


def prepare_training_testing_data(
    manager: Any,
    source_keys: Optional[Sequence[str]] = None,
    *,
    start_time: Any = None,
    end_time: Any = None,
    reference_time: Any = None,
    lookback: Any = None,
    lookahead: Any = None,
    target_frequency: str = "1h",
    mode: Optional[str] = None,
    temporal_split_time: Any = None,
    temporal_split: bool = False,
    train_before_split: bool = True,
    temporal_folds: Optional[int] = None,
    temporal_fold: Optional[int] = None,
    spatial_folds: Optional[int] = None,
    spatial_fold: Optional[int] = None,
    spatial_training_sites: Any = None,
    processor_manager: Any = None,
    force_fit: bool = False,
) -> TrainingTestingData:
    """Prepare normalized train/test data using deterministic CV splits.

    Temporal splitting supports either an explicit/default date split or an
    every-nth-timestamp fold. Spatial splitting uses sorted ground-monitor
    site IDs and assigns every ``n``-th site to the selected test fold. When
    no temporal or spatial split is requested, both partitions contain all
    aligned data. Processor fitting is always performed on the training
    partition only.
    """

    aligned = load_and_align_sources(
        manager,
        source_keys,
        start_time=start_time,
        end_time=end_time,
        reference_time=reference_time,
        lookback=lookback,
        lookahead=lookahead,
        target_frequency=target_frequency,
        mode=mode,
    )
    # ``None`` is the standard retrospective conditioning mode used by the
    # model-training entry point; only explicit forecasting retains all lead
    # channels for later lead-specific selection.
    if mode != "forecasting" and "GEOS-CF" in aligned:
        aligned["GEOS-CF"] = select_geos_cf_analysis(aligned["GEOS-CF"])
    reference = _common_reference_times(aligned, manager.configuration)
    temporal_train, temporal_test, temporal_metadata = _temporal_masks(
        reference,
        temporal_split_time=temporal_split_time,
        temporal_split=temporal_split,
        train_before_split=train_before_split,
        temporal_folds=temporal_folds,
        temporal_fold=temporal_fold,
    )
    spatial_train, spatial_test, spatial_metadata = _spatial_site_masks(
        aligned,
        manager.configuration,
        spatial_folds=spatial_folds,
        spatial_fold=spatial_fold,
        spatial_training_sites=spatial_training_sites,
    )
    raw_training = _subset_sources(
        aligned, manager.configuration, temporal_train, spatial_train
    )
    raw_testing = _subset_sources(
        aligned, manager.configuration, temporal_test, spatial_test
    )
    raw_testing_context = {}
    if _ground_monitors_are_context(manager.configuration) and "ground_monitors" in aligned:
        # DeepSensor's spatial-CV testing loader needs observations from the
        # training sites at testing times as context, while its target contains
        # the held-out sites at those same times.  This must be selected from
        # the aligned data before the processor is fitted, then transformed by
        # that processor below.
        raw_testing_context = {
            "ground_monitors": _subset_sources(
                aligned,
                manager.configuration,
                temporal_test,
                spatial_train,
            )["ground_monitors"]
        }
    feature_mode = mode or manager.configuration.get("aqdatafusion", {}).get(
        "workflow", {}
    ).get("mode", "retrospective")
    raw_training, raw_testing = engineer_satellite_features(
        raw_training,
        raw_testing,
        mode=feature_mode,
        time_names={
            source_key: manager.configuration.get("input_data", {})
            .get("datasets", {})
            .get(source_key, {})
            .get("coordinate_names", {})
            .get("time", "time")
            for source_key in raw_training
        },
    )

    if processor_manager is None:
        from .processor import DataProcessorManager

        processor_manager = DataProcessorManager(manager.configuration)
    processor_fold_id = _processor_fold_id(
        temporal_folds, temporal_fold, spatial_folds, spatial_fold
    )
    processor, training = processor_manager.fit_or_load(
        raw_training,
        fold_id=processor_fold_id,
        force_fit=force_fit,
    )
    testing = processor_manager.transform(processor, raw_testing)
    testing_context = processor_manager.transform(processor, raw_testing_context)
    return TrainingTestingData(
        training=training,
        testing=testing,
        testing_context=testing_context,
        processor=processor,
        raw_training=raw_training,
        raw_testing=raw_testing,
        raw_testing_context=raw_testing_context,
        metadata={
            "reference_times": reference,
            "temporal": temporal_metadata,
            "spatial": spatial_metadata,
            "processor_fold_id": processor_fold_id,
            "testing_context": {
                "source_keys": sorted(raw_testing_context),
                "site_selection": "training_sites",
                "time_selection": "testing_times",
            },
        },
    )


def _ground_monitors_are_context(configuration: Mapping[str, Any]) -> bool:
    """Return whether ground monitors are configured as model context."""

    inputs = configuration.get("aqdatafusion", {}).get("inputs", {})
    ground_settings = inputs.get("ground_monitors", {})
    return bool(
        ground_settings.get("enabled", True)
        and ground_settings.get("use_as_context", False)
    )


def load_and_align_sources(
    manager: Any,
    source_keys: Optional[Sequence[str]] = None,
    *,
    start_time: Any = None,
    end_time: Any = None,
    reference_time: Any = None,
    lookback: Any = None,
    lookahead: Any = None,
    target_frequency: str = "1h",
    mode: Optional[str] = None,
    return_source_times: bool = False,
) -> dict[str, Any]:
    """Load, prefix, aggregate, and align sources in one workflow call."""

    datasets = load_conditioned_sources(
        manager,
        source_keys,
        start_time=start_time,
        end_time=end_time,
        reference_time=reference_time,
        lookback=lookback,
        lookahead=lookahead,
    )
    if "GEOS-CF" in datasets and isinstance(datasets["GEOS-CF"], xr.Dataset):
        datasets["GEOS-CF"] = add_geos_cf_features(datasets["GEOS-CF"])
    if start_time is None and end_time is None and (
        lookback is not None or lookahead is not None
    ):
        reference = pd.Timestamp(reference_time or pd.Timestamp.now(tz="UTC"))
        if reference.tzinfo is None:
            reference = reference.tz_localize("UTC")
        start_time = reference - pd.Timedelta(lookback or 0)
        end_time = reference + pd.Timedelta(lookahead or 0)
    return align_sources_to_reference_times(
        datasets,
        manager.configuration,
        start_time=start_time,
        end_time=end_time,
        target_frequency=target_frequency,
        mode=mode,
        return_source_times=return_source_times,
    )


def align_sources_to_reference_times(
    datasets: Mapping[str, Any],
    configuration: Mapping[str, Any],
    *,
    start_time: Any = None,
    end_time: Any = None,
    reference_times: Optional[Iterable[Any]] = None,
    target_frequency: str = "1h",
    mode: Optional[str] = None,
    return_source_times: bool = False,
) -> dict[str, Any]:
    """Aggregate and align source datasets to one common reference timeline.

    When ``reference_times`` is omitted, the loading-operation window is used
    to create a half-hour-centered timeline. If the window is omitted, bounds
    are inferred from the supplied datasets as a convenience for all-data
    conditioning.
    """

    target_delta = pd.Timedelta(target_frequency)
    if reference_times is None:
        if start_time is None or end_time is None:
            start_time, end_time = _dataset_bounds(datasets, target_delta)
        reference_times = build_reference_times(
            start_time, end_time, frequency=target_frequency, timestamp_convention="center"
        )
    reference = pd.DatetimeIndex(pd.to_datetime(list(reference_times), utc=True))
    validate_evenly_spaced(reference)
    alignment_mode = mode or configuration.get("aqdatafusion", {}).get(
        "workflow", {}
    ).get("mode", "retrospective")
    if alignment_mode not in {"retrospective", "forecasting"}:
        raise ValueError("workflow mode must be 'retrospective' or 'forecasting'")

    aligned: dict[str, Any] = {}
    for source_key, data in datasets.items():
        source = configuration.get("input_data", {}).get("datasets", {}).get(
            source_key, {}
        )
        source_frequency = source.get("time", {}).get("frequency", target_frequency)
        source_delta = _frequency_delta(source_frequency)
        prepared = data
        time_config = source.get("time", {})
        is_yearly = str(
            time_config.get("frequency", time_config.get("type", source_frequency))
        ).lower() in {"year", "yearly", "1y"}
        if is_yearly:
            prepared = _broadcast_yearly_source(prepared, reference, time_name=source.get("coordinate_names", {}).get("time", "time"))
        elif source_delta is not None and source_delta < target_delta:
            prepared = resampled_mean(
                prepared,
                target_frequency,
                time_name=source.get("coordinate_names", {}).get("time", "time"),
                centered=True,
            )
        tolerance = source_delta / 2 if source_delta is not None else target_delta / 2
        aligned[source_key] = align_to_reference_times(
            prepared,
            reference,
            mode=alignment_mode,
            method="nearest",
            tolerance=tolerance,
            time_name=source.get("coordinate_names", {}).get("time", "time"),
            return_source_times=return_source_times,
        )
    return aligned


def _broadcast_yearly_source(
    data: Any,
    reference: pd.DatetimeIndex,
    *,
    time_name: str,
) -> Any:
    """Broadcast the applicable yearly record across a reference timeline."""

    if not isinstance(data, xr.Dataset):
        return data
    if time_name not in data.coords or data.sizes.get(time_name, 0) == 0:
        return data
    source_times = pd.DatetimeIndex(pd.to_datetime(data[time_name].values, utc=True))
    records = []
    for year in sorted(set(reference.year)):
        candidates = np.flatnonzero(source_times.year <= year)
        index = int(candidates[-1] if candidates.size else 0)
        years_reference = reference[reference.year == year]
        record = data.isel({time_name: index}, drop=True).expand_dims(
            {time_name: years_reference.tz_localize(None)}
        )
        records.append(record)
    return xr.concat(records, dim=time_name)


def verify_timestamp_alignment(
    datasets: Mapping[str, Any],
    reference_times: Iterable[Any],
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify structural DeepSensor compatibility for aligned source data.

    Missing science values are allowed. The check validates the time index,
    source object type, and spatial dimensions/coordinates for gridded data.
    """

    reference = pd.DatetimeIndex(pd.to_datetime(list(reference_times), utc=True))
    interval = validate_evenly_spaced(reference)
    results: dict[str, Any] = {
        "valid": True,
        "reference_time_count": len(reference),
        "reference_frequency": str(interval) if interval else None,
        "sources": {},
    }
    for source_key, data in datasets.items():
        source = configuration.get("input_data", {}).get("datasets", {}).get(
            source_key, {}
        )
        time_name = source.get("coordinate_names", {}).get("time", "time")
        report = {"valid": True, "type": type(data).__name__}
        if isinstance(data, xr.Dataset):
            if time_name not in data.coords and time_name not in data.dims:
                report.update(valid=False, error=f"missing time coordinate {time_name!r}")
            else:
                actual = pd.DatetimeIndex(pd.to_datetime(data[time_name].values, utc=True))
                if not actual.equals(reference):
                    report.update(valid=False, error="time coordinate does not match reference timeline")
                for axis in (
                    source.get("coordinate_names", {}).get("latitude", "lat"),
                    source.get("coordinate_names", {}).get("longitude", "lon"),
                ):
                    if axis not in data.coords or data.sizes.get(axis, 0) == 0:
                        report.update(valid=False, error=f"missing or empty spatial axis {axis!r}")
                report["time_count"] = int(data.sizes.get(time_name, 0))
        elif isinstance(data, pd.DataFrame):
            if time_name not in data.columns:
                report.update(valid=False, error=f"missing time column {time_name!r}")
            else:
                site_name = source.get("site_id")
                if site_name and site_name in data.columns:
                    missing_by_site = {
                        str(site_id): sorted(
                            set(reference).difference(
                                pd.DatetimeIndex(
                                    pd.to_datetime(site_data[time_name], utc=True).unique()
                                )
                            )
                        )
                        for site_id, site_data in data.groupby(site_name, dropna=False)
                    }
                    missing_by_site = {
                        site_id: missing
                        for site_id, missing in missing_by_site.items()
                        if missing
                    }
                    if missing_by_site:
                        report.update(
                            valid=False,
                            error="one or more sites do not contain every reference timestamp",
                            missing_timestamps_by_site=missing_by_site,
                        )
                    actual = pd.DatetimeIndex(
                        pd.to_datetime(data[time_name], utc=True).unique()
                    ).sort_values()
                else:
                    actual = pd.DatetimeIndex(
                        pd.to_datetime(data[time_name], utc=True).unique()
                    ).sort_values()
                    if not actual.equals(reference):
                        report.update(valid=False, error="time values do not match reference timeline")
                report["time_count"] = int(len(actual))
        else:
            report.update(valid=False, error="unsupported aligned data type")
        results["sources"][source_key] = report
        results["valid"] &= report["valid"]
    return results


def _common_reference_times(
    datasets: Mapping[str, Any], configuration: Mapping[str, Any]
) -> pd.DatetimeIndex:
    for data in datasets.values():
        if isinstance(data, xr.Dataset) and "time" in data.coords:
            return pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True))
        if isinstance(data, pd.DataFrame) and "time" in data.columns:
            return pd.DatetimeIndex(pd.to_datetime(data.time.unique(), utc=True)).sort_values()
    raise ValueError("aligned datasets do not contain a common time coordinate")


def _temporal_masks(
    reference: pd.DatetimeIndex,
    *,
    temporal_split_time: Any,
    temporal_split: bool,
    train_before_split: bool,
    temporal_folds: Optional[int],
    temporal_fold: Optional[int],
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    if temporal_folds is not None:
        _validate_fold(temporal_folds, temporal_fold, "temporal")
        test = pd.Series(np.arange(len(reference)) % temporal_folds == temporal_fold)
        return ~test, test, {
            "strategy": "every_nth_timestamp",
            "folds": temporal_folds,
            "fold": temporal_fold,
        }
    if temporal_fold is not None:
        raise ValueError("temporal_fold requires temporal_folds")
    if not temporal_split and temporal_split_time is None:
        all_times = pd.Series(True, index=range(len(reference)))
        return all_times, all_times.copy(), {"strategy": "none"}
    if temporal_split_time is None:
        split_index = min(max(int(len(reference) * 0.7), 1), len(reference) - 1)
        split = reference[split_index]
        split_strategy = "default_70_percent"
    else:
        split = pd.Timestamp(temporal_split_time)
        if split.tzinfo is None:
            split = split.tz_localize("UTC")
        else:
            split = split.tz_convert("UTC")
        split_strategy = "explicit_timestamp"
    before = pd.Series(reference < split)
    after = pd.Series(reference >= split)
    if train_before_split:
        return before, after, {
            "strategy": split_strategy,
            "split_time": split,
            "training_side": "before",
        }
    return after, before, {
        "strategy": split_strategy,
        "split_time": split,
        "training_side": "after",
    }


def _spatial_site_masks(
    datasets: Mapping[str, Any],
    configuration: Mapping[str, Any],
    *,
    spatial_folds: Optional[int],
    spatial_fold: Optional[int],
    spatial_training_sites: Any,
) -> tuple[Optional[set[str]], Optional[set[str]], dict[str, Any]]:
    if (
        spatial_folds is None
        and spatial_fold is None
        and spatial_training_sites is None
    ):
        return None, None, {"strategy": "none"}
    ground = datasets.get("ground_monitors")
    if not isinstance(ground, pd.DataFrame):
        raise ValueError("spatial cross-validation requires ground_monitors data")
    source = configuration.get("input_data", {}).get("datasets", {}).get(
        "ground_monitors", {}
    )
    site_name = source.get("site_id", "site_id")
    if site_name not in ground.columns:
        raise ValueError(f"ground monitors do not contain site ID column {site_name!r}")
    sites = sorted({str(value) for value in ground[site_name].dropna()})
    if len(sites) < 2:
        raise ValueError("spatial cross-validation requires at least two sites")

    if spatial_training_sites is None:
        _validate_fold(spatial_folds, spatial_fold, "spatial")
        test_sites = {
            site for index, site in enumerate(sites) if index % spatial_folds == spatial_fold
        }
        strategy = "every_nth_site"
        training_count = len(sites) - len(test_sites)
    else:
        training_count = _training_site_count(spatial_training_sites, len(sites))
        test_count = len(sites) - training_count
        if spatial_folds is None:
            spatial_folds = int(math.ceil(len(sites) / test_count))
        if spatial_fold is None:
            spatial_fold = 0
        _validate_fold(spatial_folds, spatial_fold, "spatial")
        if spatial_folds * test_count < len(sites):
            raise ValueError(
                "spatial_folds is too small to test every site at least once; "
                f"use at least {math.ceil(len(sites) / test_count)} folds"
            )
        # Consecutive cyclic assignments give every fold the requested test
        # size and make the test-use counts differ by at most one.
        sequence = [sites[index % len(sites)] for index in range(spatial_folds * test_count)]
        begin = spatial_fold * test_count
        test_sites = set(sequence[begin : begin + test_count])
        strategy = "balanced_training_site_count"

    training_sites = set(sites).difference(test_sites)
    return training_sites, test_sites, {
        "strategy": strategy,
        "folds": spatial_folds,
        "fold": spatial_fold,
        "all_sites": sites,
        "training_site_count": training_count,
        "testing_site_count": len(test_sites),
        "training_sites": sorted(training_sites),
        "testing_sites": sorted(test_sites),
    }


def _training_site_count(value: Any, site_count: int) -> int:
    """Resolve an integer count or fraction/percentage into a site count."""

    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            try:
                value = float(text[:-1]) / 100.0
            except ValueError as error:
                raise ValueError("spatial_training_sites percentage is invalid") from error
        else:
            try:
                value = int(text)
            except ValueError as error:
                raise ValueError(
                    "spatial_training_sites must be an integer, fraction, or percentage"
                ) from error
    if isinstance(value, bool):
        raise ValueError("spatial_training_sites must not be boolean")
    if isinstance(value, int):
        count = value
    elif isinstance(value, float):
        if not 0.0 < value < 1.0:
            raise ValueError("spatial_training_sites fractions must be between 0 and 1")
        count = int(round(site_count * value))
    else:
        raise ValueError("spatial_training_sites must be an integer, fraction, or percentage")
    if count < 1 or count >= site_count:
        raise ValueError(
            f"spatial training site count must be between 1 and {site_count - 1}"
        )
    return count


def _subset_sources(
    datasets: Mapping[str, Any],
    configuration: Mapping[str, Any],
    time_mask: pd.Series,
    site_ids: Optional[set[str]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for source_key, data in datasets.items():
        source = configuration.get("input_data", {}).get("datasets", {}).get(
            source_key, {}
        )
        time_name = source.get("coordinate_names", {}).get("time", "time")
        if isinstance(data, xr.Dataset):
            result[source_key] = data.isel({time_name: time_mask.to_numpy()})
        elif isinstance(data, pd.DataFrame):
            timestamps = pd.DatetimeIndex(pd.to_datetime(data[time_name], utc=True))
            allowed_times = pd.DatetimeIndex(
                pd.to_datetime(datasets_time_from_mask(datasets, time_mask), utc=True)
            )
            selected = data[timestamps.isin(allowed_times)].copy()
            if site_ids is not None and source_key == "ground_monitors":
                site_name = source.get("site_id", "site_id")
                selected = selected[
                    selected[site_name].astype("string").isin(site_ids)
                ]
            result[source_key] = selected.reset_index(drop=True)
        else:
            raise TypeError(f"unsupported aligned data type for {source_key!r}")
    return result


def datasets_time_from_mask(
    datasets: Mapping[str, Any], mask: pd.Series
) -> pd.DatetimeIndex:
    """Return the reference timestamps selected by a shared boolean mask."""

    for data in datasets.values():
        if isinstance(data, xr.Dataset) and "time" in data.coords:
            return pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True))[mask.to_numpy()]
        if isinstance(data, pd.DataFrame) and "time" in data.columns:
            return pd.DatetimeIndex(pd.to_datetime(data.time.unique(), utc=True)).sort_values()[mask.to_numpy()]
    raise ValueError("cannot derive selected timestamps from empty datasets")


def _validate_fold(folds: Optional[int], fold: Optional[int], label: str) -> None:
    if folds is None or folds < 2:
        raise ValueError(f"{label}_folds must be at least 2")
    if fold is None or fold < 0 or fold >= folds:
        raise ValueError(f"{label}_fold must be between 0 and {folds - 1}")


def _processor_fold_id(
    temporal_folds: Optional[int],
    temporal_fold: Optional[int],
    spatial_folds: Optional[int],
    spatial_fold: Optional[int],
) -> Optional[str]:
    values = []
    if temporal_folds is not None:
        values.append(f"temporal_{temporal_folds}_{temporal_fold}")
    if spatial_folds is not None:
        values.append(f"spatial_{spatial_folds}_{spatial_fold}")
    return "__".join(values) if values else None


def _dataset_bounds(
    datasets: Mapping[str, Any], target_delta: pd.Timedelta
) -> tuple[pd.Timestamp, pd.Timestamp]:
    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []
    for data in datasets.values():
        if isinstance(data, xr.Dataset):
            if "time" not in data.coords or not data.time.size:
                continue
            times = pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True))
        elif isinstance(data, pd.DataFrame):
            if "time" not in data.columns or data.empty:
                continue
            times = pd.DatetimeIndex(pd.to_datetime(data["time"], utc=True).dropna().unique())
        else:
            continue
        starts.append(times.min())
        ends.append(times.max())
    if not starts:
        raise ValueError("cannot generate a reference timeline from empty datasets")
    return min(starts), max(ends) + target_delta


def _frequency_delta(value: Any) -> Optional[pd.Timedelta]:
    text = str(value).lower()
    if text in {"year", "yearly", "1y"}:
        return pd.Timedelta(days=365)
    if text in {"month", "monthly", "1m"}:
        return pd.Timedelta(days=30)
    try:
        return pd.Timedelta(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "align_sources_to_reference_times",
    "load_and_align_sources",
    "prepare_training_testing_data",
    "TrainingTestingData",
    "verify_timestamp_alignment",
]
