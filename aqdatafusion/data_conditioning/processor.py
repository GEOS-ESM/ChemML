"""Optional DeepSensor DataProcessor lifecycle management."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional


class DataProcessorManager:
    """Fit, reuse, and save one DeepSensor processor per experiment or fold.

    DeepSensor is imported only when a processor is requested. A factory can
    be injected for tests or for environments that provide a compatible
    processor implementation without importing the package here.
    """

    def __init__(self, configuration: Mapping[str, Any], factory: Any = None) -> None:
        self.configuration = configuration
        self.factory = factory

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
        return factory(x1_name=coordinate_names[0], x2_name=coordinate_names[1])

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
            method = configured.get(source_key)
            processed[source_key] = (
                processor(data, method=method) if method else processor(data)
            )
        return processor, processed

    def transform(self, processor: Any, datasets: Mapping[str, Any]) -> dict[str, Any]:
        """Apply an already fitted processor without updating its statistics."""

        return {source_key: processor(data) for source_key, data in datasets.items()}

    def save(self, processor: Any, *, fold_id: Any = None) -> Path:
        directory = self.processor_directory(fold_id)
        directory.mkdir(parents=True, exist_ok=True)
        processor.save(str(directory))
        return directory

    def load(self, *, fold_id: Any = None) -> Any:
        factory = self._factory()
        loader = getattr(factory, "load", None)
        if loader is None:
            raise RuntimeError(
                "the configured DataProcessor implementation does not provide load()"
            )
        directory = self.processor_directory(fold_id)
        if not directory.exists():
            raise FileNotFoundError(f"no saved DataProcessor exists at {directory}")
        return loader(str(directory))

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


__all__ = ["DataProcessorManager"]
