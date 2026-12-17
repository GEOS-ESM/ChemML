"""Shared paths for lead-specific forecast models."""

from pathlib import Path
from typing import Any, Mapping

from .model_training import _model_directory


def forecast_model_directory(configuration: Mapping[str, Any], fold_id: Any, lead: int) -> Path:
    base = _model_directory(configuration, fold_id)
    return base.parent / f"{base.name}_lead_{lead}h"


__all__ = ["forecast_model_directory"]
