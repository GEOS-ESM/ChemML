"""ChemML air-quality data-fusion workflow."""

from .utils.openmp import configure_openmp_environment

# Must run before any module imports PyTorch (via DeepSensor).
configure_openmp_environment()

from .aqdatafusion import run_aqdatafusion  # noqa: E402
from .contracts import (
    DataRequest,
    DatasetBundle,
    ForecastRequest,
    ForecastResult,
    ValidationResult,
    WorkflowContext,
)

__all__ = [
    "run_aqdatafusion",
    "DataRequest",
    "DatasetBundle",
    "ForecastRequest",
    "ForecastResult",
    "ValidationResult",
    "WorkflowContext",
]
