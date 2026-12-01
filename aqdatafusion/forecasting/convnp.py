"""DeepSensor ConvNP wrapper and retrospective training interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from aqdatafusion.data_conditioning.task_loaders import TaskLoaderBundle


@dataclass
class ConvNPTrainingResult:
    """Outputs from one retrospective ConvNP training run."""

    model: Any
    losses: list[float] = field(default_factory=list)
    validation_losses: list[float] = field(default_factory=list)
    best_epoch: int | None = None
    model_directory: Path | None = None


class ConvNPWrapper:
    """Construct, save, and train a DeepSensor ConvNP model.

    DeepSensor and its backend are imported only when a model or trainer is
    requested. Factories can be injected to test workflow behavior without
    requiring a neural-network backend.
    """

    def __init__(
        self,
        processor: Any,
        task_loaders: TaskLoaderBundle,
        configuration: Mapping[str, Any],
        *,
        model_factory: Callable[..., Any] | None = None,
        trainer_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.processor = processor
        self.task_loaders = task_loaders
        self.configuration = configuration
        self.model_factory = model_factory
        self.trainer_factory = trainer_factory
        self.model: Any = None

    def create(self, *, model_directory: str | Path | None = None) -> Any:
        """Create a new ConvNP using the configured model settings."""

        factory = self.model_factory or _convnp_factory()
        settings = dict(self.configuration.get("deepsensor", {}).get("model", {}))
        settings.pop("architecture", None)
        settings["unet_channels"] = tuple(settings.get("unet_channels", (32,) * 5))
        self.model = factory(
            self.processor,
            self.task_loaders.training,
            **settings,
        )
        if model_directory is not None:
            self.save(model_directory)
        return self.model

    def load(self, model_directory: str | Path) -> Any:
        """Load a saved ConvNP while retaining the current processor/loaders."""

        factory = self.model_factory or _convnp_factory()
        self.model = factory(
            self.processor,
            self.task_loaders.training,
            str(model_directory),
        )
        return self.model

    def save(self, model_directory: str | Path) -> Path:
        """Save the model and return its model directory."""

        if self.model is None:
            raise RuntimeError("cannot save ConvNP before create() or load()")
        directory = Path(model_directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        _make_model_config_json_safe(self.model)
        self.model.save(str(directory))
        return directory

    def predict(self, task: Any, **kwargs: Any) -> Any:
        """Apply the wrapped model to a DeepSensor task."""

        self._require_model()
        return self.model.predict(task, **kwargs)

    def mean(self, task: Any) -> Any:
        """Return the model mean for a DeepSensor task."""

        self._require_model()
        return self.model.mean(task)

    def training_tasks(
        self,
        dates: Iterable[Any],
        *,
        split_fraction: float | None = None,
    ) -> list[Any]:
        """Generate training tasks using the configured sampling strategies."""

        split_fraction = (
            split_fraction
            if split_fraction is not None
            else self._ground_monitor_training_fraction()
        )
        loader = self.task_loaders.training
        _load_dask_if_available(loader)
        return [
            loader(
                _task_date(date),
                context_sampling=self.task_loaders.training_context_sampling,
                target_sampling=self.task_loaders.training_target_sampling,
                split_frac=split_fraction,
            )
            for date in dates
        ]

    def testing_tasks(self, dates: Iterable[Any]) -> list[Any]:
        """Generate testing tasks with all configured observations selected."""

        loader = self.task_loaders.testing
        _load_dask_if_available(loader)
        return [
            loader(
                _task_date(date),
                context_sampling=self.task_loaders.testing_context_sampling,
                target_sampling=self.task_loaders.testing_target_sampling,
            )
            for date in dates
        ]

    def train(
        self,
        training_dates: Iterable[Any],
        *,
        validation_dates: Iterable[Any] | None = None,
        model_directory: str | Path | None = None,
        epochs: int | None = None,
        task_stride: int | None = None,
        split_fraction: float | None = None,
        save_best_model: bool | None = None,
    ) -> ConvNPTrainingResult:
        """Train for the configured number of epochs on generated tasks.

        ``task_stride`` follows the legacy runner: epoch ``n`` trains on
        ``tasks[n % stride::stride]``. This spreads the complete training task
        set across epochs without discarding tasks over a full cycle.
        """

        if self.model is None:
            self.create(model_directory=model_directory)
        if self.model is None:  # pragma: no cover - defensive for custom factories
            raise RuntimeError("model factory did not return a model")
        train_tasks = self.training_tasks(training_dates, split_fraction=split_fraction)
        validation_tasks = (
            self.testing_tasks(validation_dates)
            if validation_dates is not None
            else train_tasks
        )
        training_config = self.configuration.get("deepsensor", {}).get("training", {})
        maximum_epochs = int(epochs if epochs is not None else training_config.get("maximum_epochs", 200))
        stride = int(task_stride if task_stride is not None else training_config.get("training_task_stride", 7))
        if maximum_epochs < 1:
            raise ValueError("epochs must be positive")
        if stride < 1:
            raise ValueError("task_stride must be positive")
        if not train_tasks:
            raise ValueError("at least one training task is required")

        trainer = self._trainer()
        result = ConvNPTrainingResult(model=self.model)
        best = float("inf")
        should_save = (
            bool(save_best_model)
            if save_best_model is not None
            else bool(training_config.get("save_best_model", True))
        )
        for epoch in range(maximum_epochs):
            batch = train_tasks[epoch % stride :: stride]
            if not batch:
                batch = train_tasks
            losses = trainer(batch)
            loss = float(np.nanmean(np.asarray(losses, dtype=float)))
            validation_loss = self._validation_loss(validation_tasks)
            result.losses.append(loss)
            result.validation_losses.append(validation_loss)
            if validation_loss < best:
                best = validation_loss
                result.best_epoch = epoch
                if should_save and model_directory is not None:
                    self.save(model_directory)
        result.model_directory = Path(model_directory).expanduser() if model_directory else None
        return result

    def _trainer(self) -> Any:
        factory = self.trainer_factory or _trainer_factory()
        learning_rate = float(
            self.configuration.get("deepsensor", {}).get("training", {}).get(
                "learning_rate", 5.0e-5
            )
        )
        return factory(self.model, lr=learning_rate)

    def _require_model(self) -> None:
        if self.model is None:
            raise RuntimeError("create() or load() must be called before model application")

    def _validation_loss(self, tasks: Sequence[Any]) -> float:
        values = []
        for task in tasks:
            value = self.model.loss_fn(task)
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            values.append(float(np.asarray(value)))
        return float(np.nanmean(values)) if values else float("nan")

    def _ground_monitor_training_fraction(self) -> float:
        return float(
            self.configuration.get("aqdatafusion", {})
            .get("inputs", {})
            .get("ground_monitors", {})
            .get("training_fraction", 0.8)
        )


def _convnp_factory() -> Callable[..., Any]:
    try:
        # DeepSensor's backend is selected by importing the backend module.
        # The project training workflow uses PyTorch, matching the example
        # runner and the chemml environment.
        import deepsensor.torch  # noqa: F401
        from deepsensor.model import ConvNP
    except ImportError as error:
        raise RuntimeError(
            "DeepSensor is required for ConvNP model construction; install it "
            "in the runtime environment or inject model_factory"
        ) from error
    return ConvNP


def _trainer_factory() -> Callable[..., Any]:
    try:
        from deepsensor.train import Trainer
    except ImportError as error:
        raise RuntimeError(
            "DeepSensor is required for ConvNP training; install it in the "
            "runtime environment or inject trainer_factory"
        ) from error
    return Trainer


def _load_dask_if_available(loader: Any) -> None:
    load_dask = getattr(loader, "load_dask", None)
    if load_dask is not None:
        load_dask()


def _task_date(value: Any) -> Any:
    """Match DeepSensor's naive-UTC xarray timestamp convention."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _make_model_config_json_safe(model: Any) -> None:
    config = getattr(model, "config", None)
    if not isinstance(config, dict):
        return
    for key, value in list(config.items()):
        config[key] = _json_safe(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


__all__ = ["ConvNPTrainingResult", "ConvNPWrapper"]
