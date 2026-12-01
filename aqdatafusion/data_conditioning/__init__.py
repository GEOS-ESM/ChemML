"""Phase 3 data loading and conditioning utilities."""

from .alignment import align_to_reference_times, build_reference_times, validate_evenly_spaced
from .entrypoint import run_conditioning
from .features import (
    add_geos_cf_features,
    apply_periodic_features,
    engineer_satellite_features,
    fit_periodic_features,
    grouped_time_mean,
    resampled_mean,
    rolling_mean,
)
from .pipeline import load_conditioned_sources
from .prefixes import apply_variable_prefix
from .processor import DataProcessorManager
from .workflow import (
    align_sources_to_reference_times,
    load_and_align_sources,
    prepare_training_testing_data,
    TrainingTestingData,
    verify_timestamp_alignment,
)

__all__ = [
    "align_to_reference_times",
    "align_sources_to_reference_times",
    "apply_variable_prefix",
    "add_geos_cf_features",
    "apply_periodic_features",
    "build_reference_times",
    "grouped_time_mean",
    "engineer_satellite_features",
    "fit_periodic_features",
    "load_conditioned_sources",
    "load_and_align_sources",
    "prepare_training_testing_data",
    "resampled_mean",
    "rolling_mean",
    "run_conditioning",
    "DataProcessorManager",
    "validate_evenly_spaced",
    "TrainingTestingData",
    "verify_timestamp_alignment",
]
