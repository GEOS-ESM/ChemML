import pandas as pd

from aqdatafusion.data_conditioning.task_loaders import TaskLoaderBundle
from aqdatafusion.forecasting import ConvNPTrainingResult, ConvNPWrapper


class _Loader:
    def __init__(self):
        self.calls = []
        self.dask_loaded = False

    def load_dask(self):
        self.dask_loaded = True

    def __call__(self, date, **kwargs):
        self.calls.append((date, kwargs))
        return {"date": date, "kwargs": kwargs}


class _Model:
    instances = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.config = {"encoder_scales": [1.0, 2.0]}
        self.saved = []
        self.__class__.instances.append(self)

    def save(self, directory):
        self.saved.append(directory)

    def loss_fn(self, task):
        return float(task["date"].hour + 1)


class _Trainer:
    instances = []

    def __init__(self, model, lr):
        self.model = model
        self.lr = lr
        self.batches = []
        self.__class__.instances.append(self)

    def __call__(self, tasks):
        self.batches.append(tasks)
        return [1.0, 3.0]


def _bundle():
    return TaskLoaderBundle(
        training=_Loader(),
        testing=_Loader(),
        training_context_sampling=["split", "all"],
        testing_context_sampling=["all", "all"],
        training_target_sampling="split",
        testing_target_sampling="all",
        links=[(0, 0)],
        training_aux_at_targets=None,
        testing_aux_at_targets=None,
        context_source_keys=["ground_monitors", "GEOS-CF"],
    )


def _configuration():
    return {
        "aqdatafusion": {"inputs": {"ground_monitors": {"training_fraction": 0.75}}},
        "deepsensor": {
            "model": {"architecture": "ConvNP", "unet_channels": [32, 32]},
            "training": {
                "learning_rate": 1e-4,
                "maximum_epochs": 3,
                "training_task_stride": 2,
                "save_best_model": True,
            },
        },
    }


def test_convnp_wrapper_creates_and_trains_with_stride_and_sampling(tmp_path):
    _Model.instances = []
    _Trainer.instances = []
    bundle = _bundle()
    wrapper = ConvNPWrapper(
        processor=object(),
        task_loaders=bundle,
        configuration=_configuration(),
        model_factory=_Model,
        trainer_factory=_Trainer,
    )
    dates = pd.date_range("2026-01-01", periods=4, freq="1h")

    result = wrapper.train(dates, epochs=3, model_directory=tmp_path / "model")

    assert isinstance(result, ConvNPTrainingResult)
    assert result.losses == [2.0, 2.0, 2.0]
    assert result.validation_losses == [2.5, 2.5, 2.5]
    assert result.best_epoch == 0
    assert _Trainer.instances[0].lr == 1e-4
    assert [len(batch) for batch in _Trainer.instances[0].batches] == [2, 2, 2]
    assert bundle.training.dask_loaded is True
    assert bundle.training.calls[0][1]["split_frac"] == 0.75
    assert bundle.training.calls[0][1]["context_sampling"] == ["split", "all"]
    assert _Model.instances[0].saved


def test_convnp_wrapper_passes_explicit_model_defaults_without_architecture():
    bundle = _bundle()
    wrapper = ConvNPWrapper(
        processor="processor",
        task_loaders=bundle,
        configuration=_configuration(),
        model_factory=_Model,
    )

    model = wrapper.create()

    assert model.args[:2] == ("processor", bundle.training)
    assert "architecture" not in model.kwargs
    assert model.kwargs["unet_channels"] == (32, 32)
