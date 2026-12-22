"""Retrospective model-training orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd
import xarray as xr

from aqdatafusion.data_conditioning import build_task_loaders, run_conditioning
from aqdatafusion.forecasting import ConvNPTrainingResult, ConvNPWrapper
from aqdatafusion.utils.time import utc_index


def run_model_training(
    configuration: Mapping[str, Any],
    start_time: Any,
    end_time: Any,
    *,
    source_keys: Optional[Sequence[str]] = None,
    cv_strategy: Optional[Mapping[str, Any]] = None,
    manager: Any = None,
    force_fit: bool = False,
    training_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Condition data and train one retrospective ConvNP model fold."""

    split_options = _cv_options(cv_strategy)
    conditioned = run_conditioning(
        configuration,
        source_keys=source_keys,
        manager=manager,
        start_time=start_time,
        end_time=end_time,
        force_fit=force_fit,
        **split_options,
    )
    task_loaders = build_task_loaders(conditioned, configuration)
    training_dates = _partition_times(conditioned.training["ground_monitors"])
    testing_dates = _partition_times(conditioned.testing["ground_monitors"])
    if not training_dates:
        raise ValueError("the selected split produced no training timestamps")
    if not testing_dates:
        raise ValueError("the selected split produced no testing timestamps")

    fold_id = conditioned.metadata.get("processor_fold_id")
    model_directory = _model_directory(configuration, fold_id)
    runner = ConvNPWrapper(conditioned.processor, task_loaders, configuration)
    options = dict(training_options or {})
    training: ConvNPTrainingResult = runner.train(
        training_dates,
        validation_dates=testing_dates,
        model_directory=model_directory,
        **options,
    )
    return {
        "status": "model_trained",
        "conditioning": conditioned,
        "task_loaders": task_loaders,
        "training": training,
        "model_directory": model_directory,
        "training_dates": training_dates,
        "testing_dates": testing_dates,
        "cv_strategy": dict(cv_strategy or {}),
    }


def _cv_options(strategy: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Translate the public CV strategy description to conditioning options."""

    if strategy is None:
        return {}
    if not isinstance(strategy, Mapping):
        raise ValueError("cv_strategy must be a mapping")
    allowed = {"temporal", "spatial"}
    unknown = set(strategy).difference(allowed)
    if unknown:
        raise ValueError(f"cv_strategy contains unknown dimensions: {sorted(unknown)}")

    options: dict[str, Any] = {}
    temporal = strategy.get("temporal")
    if temporal is not None:
        if not isinstance(temporal, Mapping):
            raise ValueError("cv_strategy.temporal must be a mapping")
        temporal_type = temporal.get("type")
        if temporal_type == "explicit_split":
            if temporal.get("split_time") is None:
                raise ValueError(
                    "cv_strategy.temporal.split_time is required for explicit_split"
                )
            options.update(
                temporal_split=True,
                temporal_split_time=temporal["split_time"],
                train_before_split=bool(temporal.get("train_before", True)),
            )
        elif temporal_type == "kfold":
            options.update(
                temporal_folds=_required_positive_int(temporal, "folds", "temporal"),
                temporal_fold=_required_fold(temporal, "temporal"),
            )
        else:
            raise ValueError(
                "cv_strategy.temporal.type must be 'explicit_split' or 'kfold'"
            )

    spatial = strategy.get("spatial")
    if spatial is not None:
        if not isinstance(spatial, Mapping):
            raise ValueError("cv_strategy.spatial must be a mapping")
        spatial_type = spatial.get("type")
        if spatial_type == "kfold":
            options.update(
                spatial_folds=_required_positive_int(spatial, "folds", "spatial"),
                spatial_fold=_required_fold(spatial, "spatial"),
            )
        elif spatial_type in {"training_sites", "site_count"}:
            if spatial.get("training_sites") is None:
                raise ValueError(
                    "cv_strategy.spatial.training_sites is required for this strategy"
                )
            options["spatial_training_sites"] = spatial["training_sites"]
            if spatial.get("folds") is not None:
                options["spatial_folds"] = _required_positive_int(
                    spatial, "folds", "spatial"
                )
            if spatial.get("fold") is not None:
                options["spatial_fold"] = _required_fold(spatial, "spatial")
        else:
            raise ValueError(
                "cv_strategy.spatial.type must be 'kfold' or 'training_sites'"
            )
    return options


def _required_positive_int(settings: Mapping[str, Any], key: str, dimension: str) -> int:
    value = settings.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError(f"cv_strategy.{dimension}.{key} must be an integer >= 2")
    return value


def _required_fold(settings: Mapping[str, Any], dimension: str) -> int:
    value = settings.get("fold")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"cv_strategy.{dimension}.fold must be a non-negative integer")
    folds = settings.get("folds")
    if isinstance(folds, int) and value >= folds:
        raise ValueError(
            f"cv_strategy.{dimension}.fold must be less than the number of folds"
        )
    return value


def _partition_times(data: Any) -> list[pd.Timestamp]:
    if isinstance(data, xr.Dataset):
        values = utc_index(data.time.to_index())
    elif isinstance(data, pd.DataFrame):
        if isinstance(data.index, pd.MultiIndex) and "time" in data.index.names:
            values = pd.DatetimeIndex(
                pd.to_datetime(data.index.get_level_values("time"), utc=True)
            )
        elif "time" in data.columns:
            values = pd.DatetimeIndex(pd.to_datetime(data["time"], utc=True))
        else:
            raise ValueError("partition data does not contain a time coordinate")
    else:
        raise TypeError(f"unsupported partition type {type(data)!r}")
    return list(values.unique().sort_values())


def _model_directory(configuration: Mapping[str, Any], fold_id: Any) -> Path:
    models = configuration.get("filepaths", {}).get("working", {}).get(
        "models_directory"
    )
    if not models:
        raise KeyError("filepaths.working.models_directory is required")
    name = "convnp" if fold_id is None else f"convnp_fold_{fold_id}"
    return Path(str(models)).expanduser() / name


__all__ = ["run_model_training"]
