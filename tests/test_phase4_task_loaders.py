import numpy as np
import pandas as pd
import xarray as xr

from aqdatafusion.data_conditioning import (
    TaskLoaderBundle,
    build_forecast_task_loaders,
    build_task_loaders,
)
from aqdatafusion.data_conditioning.workflow import TrainingTestingData


class _FakeTaskLoader:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.__class__.instances.append(self)


def _monitor_frame(sites, times):
    index = pd.MultiIndex.from_tuples(
        [
            (time, 33.0 + site_index / 10.0, -84.0)
            for time in times
            for site_index, _ in enumerate(sites)
        ],
        names=["time", "lat", "lon"],
    )
    return pd.DataFrame(
        {
            "ground_monitors_PM2.5": np.arange(len(index), dtype=float),
            "ground_monitors_O3": np.arange(len(index), dtype=float) + 10,
            "ground_monitors_NO2": np.arange(len(index), dtype=float) + 20,
        },
        index=index,
    )


def _configuration(use_as_context=True):
    return {
        "aqdatafusion": {
            "inputs": {"ground_monitors": {"enabled": True, "use_as_context": use_as_context}},
            "forecast": {"output_variables": ["pm25", "o3", "no2"]},
            "feature_engineering": {"additional_features": ["time_of_day", "day_of_week"]},
        },
        "input_data": {
            "datasets": {
                "ground_monitors": {"variable_prefix": "ground_monitors_"},
            }
        },
    }


def _conditioned(use_as_context=True):
    times = pd.date_range("2026-01-05T00:00Z", periods=2, freq="1h")
    training_ground = _monitor_frame(["A", "B"], times)
    testing_ground = _monitor_frame(["B"], times)
    testing_context = _monitor_frame(["A"], times)
    grid = xr.Dataset(
        {"GEOS-CF_value": (("time", "lat", "lon"), np.ones((2, 1, 1)))},
        coords={"time": times.tz_localize(None), "lat": [33.0], "lon": [-84.0]},
    )
    return TrainingTestingData(
        training={"ground_monitors": training_ground, "GEOS-CF": grid},
        testing={"ground_monitors": testing_ground, "GEOS-CF": grid},
        testing_context={"ground_monitors": testing_context},
        processor=object(),
        raw_training={},
        raw_testing={},
        raw_testing_context={},
        metadata={},
    )


def test_build_task_loaders_links_one_multi_pollutant_target_and_adds_auxiliary_data():
    _FakeTaskLoader.instances = []
    result = build_task_loaders(
        _conditioned(), _configuration(), task_loader_factory=_FakeTaskLoader
    )

    assert isinstance(result, TaskLoaderBundle)
    assert result.context_source_keys == ["ground_monitors", "GEOS-CF"]
    assert result.training_context_sampling == ["split", "all"]
    assert result.testing_context_sampling == ["all", "all"]
    assert result.training_target_sampling == "split"
    assert result.links == [(0, 0)]

    training_kwargs = _FakeTaskLoader.instances[0].kwargs
    testing_kwargs = _FakeTaskLoader.instances[1].kwargs
    assert list(training_kwargs["target"].columns) == [
        "ground_monitors_PM2.5",
        "ground_monitors_O3",
        "ground_monitors_NO2",
    ]
    assert training_kwargs["links"] == [(0, 0)]
    assert testing_kwargs.get("links") is None
    assert set(result.training_aux_at_targets.data_vars) == {
        "time_of_day_sin",
        "time_of_day_cos",
        "day_of_week_sin",
        "day_of_week_cos",
    }
    assert result.training_aux_at_targets.sizes == {"time": 2, "x1": 1, "x2": 1}


def test_build_task_loaders_can_omit_ground_monitor_context():
    _FakeTaskLoader.instances = []
    result = build_task_loaders(
        _conditioned(use_as_context=False),
        _configuration(use_as_context=False),
        task_loader_factory=_FakeTaskLoader,
    )

    assert result.context_source_keys == ["GEOS-CF"]
    assert result.training_context_sampling == ["all"]
    assert result.links is None
    assert len(_FakeTaskLoader.instances[0].kwargs["context"]) == 1


def test_build_task_loaders_reports_only_context_sources_actually_used():
    _FakeTaskLoader.instances = []
    conditioned = _conditioned(use_as_context=False)
    conditioned.testing.pop("GEOS-CF")
    result = build_task_loaders(
        conditioned, _configuration(use_as_context=False), task_loader_factory=_FakeTaskLoader
    )

    assert result.context_source_keys == []
    assert len(_FakeTaskLoader.instances[0].kwargs["context"]) == 0


def test_build_task_loaders_uses_configured_time_frequency_and_keeps_missing_targets():
    _FakeTaskLoader.instances = []
    configuration = _configuration()
    configuration["deepsensor"] = {"task_loader": {"time_freq": "h"}}
    conditioned = _conditioned()
    conditioned.testing["ground_monitors"].iloc[0, 0] = np.nan
    build_task_loaders(conditioned, configuration, task_loader_factory=_FakeTaskLoader)

    assert all(instance.kwargs["time_freq"] == "h" for instance in _FakeTaskLoader.instances)
    testing_target = _FakeTaskLoader.instances[1].kwargs["target"]
    assert testing_target.isna().any().any()


def test_build_forecast_task_loaders_uses_causal_offsets_and_geos_lead() -> None:
    _FakeTaskLoader.instances = []
    conditioned = _conditioned()
    geos = conditioned.training["GEOS-CF"]
    values = np.ones((2, 1, 1))
    conditioned.training["GEOS-CF"] = xr.Dataset(
        {
            "GEOS-CF_value_forecast_lead_day_0": (("time", "lat", "lon"), values),
            "GEOS-CF_value_forecast_lead_day_1": (("time", "lat", "lon"), values + 1),
            "GEOS-CF_value_forecast_lead_day_2": (("time", "lat", "lon"), values + 2),
        },
        coords=geos.coords,
    )
    conditioned.testing["GEOS-CF"] = conditioned.training["GEOS-CF"]
    configuration = _configuration()
    configuration["aqdatafusion"]["forecast"].update({"lead_times_hours": [30], "n_latest": -3})

    result = build_forecast_task_loaders(
        conditioned, configuration, task_loader_factory=_FakeTaskLoader
    )

    assert result.n_latest == -3
    kwargs = _FakeTaskLoader.instances[0].kwargs
    assert kwargs["target_delta_t"] == 30
    assert kwargs["context_delta_t"] == [-18, -3, -18, -3, 30]
    assert list(kwargs["context"][2].data_vars) == ["GEOS-CF_value"]
    assert list(kwargs["context"][3].data_vars) == ["GEOS-CF_value"]
    assert list(kwargs["context"][4].data_vars) == ["GEOS-CF_value"]
    assert kwargs["context"][4]["GEOS-CF_value"].values[0, 0, 0] == 3
