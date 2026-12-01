"""Test saving and reusing a DeepSensor DataProcessor for ATL."""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from aqdatafusion.config_management.configuration import load_configuration
from aqdatafusion.data_conditioning import prepare_training_testing_data
from aqdatafusion.data_conditioning.processor import DataProcessorManager
from aqdatafusion.data_management import DatabaseManager
from scripts.test_atl_conditioning import (
    END_TIME,
    SOURCE_KEYS,
    SPLIT_TIME,
    START_TIME,
)


class _ReuseOnlyProcessorManager(DataProcessorManager):
    """Fail if the second run attempts to fit instead of loading."""

    def fit(self, datasets, *, processor=None, methods=None):
        raise AssertionError("processor reuse test unexpectedly fitted a processor")


def _configuration(models_directory: str) -> dict:
    configuration = load_configuration("config/testing_config.yaml")
    configuration["filepaths"]["working"]["models_directory"] = models_directory
    return configuration


def _run(configuration: dict, processor_manager: DataProcessorManager, force_fit: bool):
    return prepare_training_testing_data(
        DatabaseManager(configuration),
        SOURCE_KEYS,
        start_time=START_TIME,
        end_time=END_TIME,
        temporal_split=True,
        temporal_split_time=SPLIT_TIME,
        train_before_split=True,
        processor_manager=processor_manager,
        force_fit=force_fit,
    )


def main() -> None:
    models_directory = tempfile.mkdtemp(prefix="chemml_atl_processor_reuse_")
    first_configuration = _configuration(models_directory)
    first_manager = DataProcessorManager(first_configuration)
    first = _run(first_configuration, first_manager, force_fit=True)
    processor_directory = first_manager.processor_directory()

    second_configuration = _configuration(models_directory)
    second_manager = _ReuseOnlyProcessorManager(second_configuration)
    second = _run(second_configuration, second_manager, force_fit=False)

    print(f"Processor directory: {processor_directory}")
    print(f"Directory exists: {processor_directory.is_dir()}")
    print(f"Saved files: {sorted(path.name for path in Path(processor_directory).iterdir())}")
    print(f"First run sources: {sorted(first.training)}")
    print(f"Reused run sources: {sorted(second.training)}")
    print(f"Loaded passthrough metadata: {second_manager._passthrough_variables}")
    print("Processor save/reuse test: PASSED")


if __name__ == "__main__":
    main()
