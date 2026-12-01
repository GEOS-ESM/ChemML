"""Reusable in-memory entry point for retrospective data conditioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from aqdatafusion.config_management.configuration import load_configuration
from aqdatafusion.data_management import DatabaseManager

from .workflow import TrainingTestingData, prepare_training_testing_data


def run_conditioning(
    configuration: Union[Mapping[str, Any], str, Path],
    source_keys: Optional[Sequence[str]] = None,
    *,
    manager: Any = None,
    require_credentials: bool = False,
    **options: Any,
) -> TrainingTestingData:
    """Load, condition, split, and normalize data in memory.

    ``configuration`` may be a resolved configuration mapping or a master
    configuration path. The returned object contains raw and normalized
    training/testing data; conditioned datasets are not written to disk. The
    fitted processor is saved or reused through the configured experiment model
    directory, including fold-specific processor directories when CV options
    are supplied in ``options``.
    """

    if isinstance(configuration, (str, Path)):
        resolved = load_configuration(
            configuration, require_credentials=require_credentials
        )
    else:
        resolved = configuration
    if manager is None:
        manager = DatabaseManager(resolved)
    return prepare_training_testing_data(
        manager,
        source_keys,
        **options,
    )


__all__ = ["run_conditioning"]
