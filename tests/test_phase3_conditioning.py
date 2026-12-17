"""Tests for generic Phase 3 conditioning utilities."""

import numpy as np
import pandas as pd
import xarray as xr

from aqdatafusion.data_conditioning import (
    DataProcessorManager,
    add_geos_cf_features,
    align_to_reference_times,
    align_sources_to_reference_times,
    apply_variable_prefix,
    build_reference_times,
    resampled_mean,
    rolling_mean,
    engineer_satellite_features,
    prepare_training_testing_data,
    verify_timestamp_alignment,
    validate_evenly_spaced,
)
from aqdatafusion.data_conditioning.processor import _prepare_processor_data


def test_geos_cf_derived_features_use_prefixed_components() -> None:
    coords = {"time": pd.date_range("2026-01-01", periods=1), "lat": [33.0], "lon": [-84.0]}
    names = (
        "aod550_bc", "aod550_dust", "aod550_oc", "aod550_psc",
        "aod550_sla", "aod550_sna", "aod550_ss",
    )
    data = xr.Dataset(
        {f"GEOS-CF_{name}": (("time", "lat", "lon"), [[[float(index + 1)]]])
         for index, name in enumerate(names)},
        coords=coords,
    )
    data["GEOS-CF_u2m"] = (("time", "lat", "lon"), [[[3.0]]])
    data["GEOS-CF_v2m"] = (("time", "lat", "lon"), [[[4.0]]])

    result = add_geos_cf_features(data)

    assert result["GEOS-CF_aod550"].item() == 28.0
    assert result["GEOS-CF_windspeed"].item() == 5.0


def test_processor_adapter_supports_monitor_frames_and_auxiliary_xarray_dims() -> None:
    frame = pd.DataFrame(
        {
            "site_id": ["A"],
            "time": ["2026-01-01T00:00:00Z"],
            "lat": [33.0],
            "lon": [-84.0],
            "value": [1.0],
        }
    )
    prepared_frame = _prepare_processor_data(frame)
    assert prepared_frame.index.names == ["time", "lat", "lon"]
    assert "site_id" not in prepared_frame.columns

    dataset = xr.Dataset(
        {
            "value": (("time", "forecast_lead_day", "lat", "lon"), np.ones((1, 2, 1, 1))),
            "quality_count": (("time",), [1]),
        },
        coords={
            "time": pd.date_range("2026-01-01", periods=1),
            "forecast_lead_day": [0, 1],
            "lat": [33.0],
            "lon": [-84.0],
        },
    )
    prepared_dataset = _prepare_processor_data(dataset)
    assert list(prepared_dataset.data_vars) == [
        "value_forecast_lead_day_0",
        "value_forecast_lead_day_1",
    ]
    assert prepared_dataset["value_forecast_lead_day_1"].dims == ("time", "lat", "lon")
    assert float(prepared_dataset["value_forecast_lead_day_1"].max()) == 1.0


def test_satellite_features_fit_on_training_and_support_missing_hour_slots() -> None:
    train_times = pd.date_range("2026-01-01", periods=7 * 24, freq="1h")
    test_times = pd.to_datetime(["2026-01-08T00:00", "2026-01-08T02:00"])
    train = xr.Dataset(
        {"TEMPO_NO2_value": (("time", "lat", "lon"), np.ones((len(train_times), 1, 1)))},
        coords={"time": train_times, "lat": [33.0], "lon": [-84.0]},
    )
    train = train.sel(time=train.time.dt.hour != 2)
    test = xr.Dataset(
        {"TEMPO_NO2_value": (("time", "lat", "lon"), np.ones((len(test_times), 1, 1)))},
        coords={"time": test_times, "lat": [33.0], "lon": [-84.0]},
    )

    training, testing = engineer_satellite_features(
        {"TEMPO_NO2": train}, {"TEMPO_NO2": test}, mode="forecasting"
    )

    assert "TEMPO_NO2_value_dayofweek_hour_mean" in training["TEMPO_NO2"]
    assert "TEMPO_NO2_value_weekly_mean" in testing["TEMPO_NO2"]
    # The second target hour has no corresponding training observations in
    # the prior week and therefore remains all-NaN.
    assert np.isnan(testing["TEMPO_NO2"]["TEMPO_NO2_value_weekly_mean"].isel(time=1)).all()


def test_forecasting_rolling_features_use_prior_testing_observations() -> None:
    train_times = pd.date_range("2026-01-01", periods=7 * 24, freq="1h")
    test_times = pd.date_range("2026-01-08", periods=8 * 24, freq="1h")
    train = xr.Dataset(
        {"TEMPO_NO2_value": ("time", np.ones(len(train_times)))},
        coords={"time": train_times},
    )
    test = xr.Dataset(
        {"TEMPO_NO2_value": ("time", 3 * np.ones(len(test_times)))},
        coords={"time": test_times},
    )

    _, testing = engineer_satellite_features(
        {"TEMPO_NO2": train}, {"TEMPO_NO2": test}, mode="forecasting"
    )

    target_index = 7 * 24 + 2  # 2026-01-15 02:00 UTC
    target = testing["TEMPO_NO2"].isel(time=target_index)
    assert float(target["TEMPO_NO2_value_weekly_mean"]) == 3.0
    # Calendar means remain fitted on training data only.
    assert float(target["TEMPO_NO2_value_dayofweek_hour_mean"]) == 1.0


def _configuration() -> dict:
    return {
        "input_data": {
            "datasets": {
                "ground_monitors": {
                    "variable_prefix": "ground_monitors_",
                    "site_id": "site_id",
                    "coordinate_names": {"latitude": "lat", "longitude": "lon", "time": "time"},
                },
                "grid": {
                    "variable_prefix": "grid_",
                    "coordinate_names": {"latitude": "lat", "longitude": "lon", "time": "time"},
                },
            }
        }
    }


def test_apply_variable_prefix_preserves_coordinates_and_prefixes_science() -> None:
    configuration = _configuration()
    frame = pd.DataFrame(
        {"site_id": ["A"], "lat": [33.0], "lon": [-84.0], "time": ["2026-01-01"], "NO2": [1.0]}
    )
    prefixed = apply_variable_prefix(frame, "ground_monitors", configuration)
    assert list(prefixed.columns) == ["site_id", "lat", "lon", "time", "ground_monitors_NO2"]

    dataset = xr.Dataset(
        {"value": (("time", "lat", "lon"), np.ones((1, 1, 1)))},
        coords={"time": [np.datetime64("2026-01-01")], "lat": [33.0], "lon": [-84.0]},
    )
    prefixed_dataset = apply_variable_prefix(dataset, "grid", configuration)
    assert list(prefixed_dataset.data_vars) == ["grid_value"]
    assert list(prefixed_dataset.coords) == ["time", "lat", "lon"]


def test_alignment_supports_retrospective_and_forecasting_modes() -> None:
    source = xr.Dataset(
        {"value": (("time", "lat", "lon"), np.array([[[1.0]], [[2.0]]]))},
        coords={
            "time": pd.to_datetime(["2026-01-01T00:00", "2026-01-01T02:00"]),
            "lat": [33.0],
            "lon": [-84.0],
        },
    )
    reference = build_reference_times("2026-01-01", "2026-01-01T03:00")
    retrospective = align_to_reference_times(
        source, reference, mode="retrospective", method="nearest", tolerance="2h"
    )
    forecasting = align_to_reference_times(
        source, reference, mode="forecasting", method="nearest", tolerance="2h"
    )
    assert retrospective.value.values[:, 0, 0].tolist() == [1.0, 2.0, 2.0]
    assert forecasting.value.values[:, 0, 0].tolist() == [1.0, 1.0, 2.0]
    assert validate_evenly_spaced(reference) == pd.Timedelta(hours=1)


def test_alignment_can_return_source_timestamp_provenance() -> None:
    source = xr.Dataset(
        {"value": (("time", "lat", "lon"), np.array([[[1.0]], [[2.0]]]))},
        coords={
            "time": pd.to_datetime(["2026-01-01T00:30", "2026-01-01T02:30"]),
            "lat": [33.0],
            "lon": [-84.0],
        },
    )
    reference = build_reference_times("2026-01-01", "2026-01-01T03:00")
    aligned, provenance = align_to_reference_times(
        source,
        reference,
        tolerance="1h",
        return_source_times=True,
    )
    assert aligned.sizes["time"] == 3
    assert provenance.values.astype("datetime64[m]").tolist() == [
        np.datetime64("2026-01-01T00:30"),
        np.datetime64("2026-01-01T02:30"),
        np.datetime64("2026-01-01T02:30"),
    ]


def test_workflow_aggregates_finer_data_and_verifies_structure() -> None:
    reference = build_reference_times("2026-01-01", "2026-01-01T03:00")
    fine_times = pd.date_range("2026-01-01", periods=9, freq="15min")
    datasets = {
        "fine": xr.Dataset(
            {"value": (("time", "lat", "lon"), np.arange(9.0).reshape(9, 1, 1))},
            coords={"time": fine_times, "lat": [33.0], "lon": [-84.0]},
        ),
        "daily": xr.Dataset(
            {"value": (("time", "lat", "lon"), np.array([[[10.0]]]))},
            coords={
                "time": pd.to_datetime(["2025-12-31T23:30"]),
                "lat": [33.0],
                "lon": [-84.0],
            },
        ),
    }
    configuration = {
        "aqdatafusion": {"workflow": {"mode": "forecasting"}},
        "input_data": {
            "datasets": {
                "fine": {"time": {"frequency": "15min"}},
                "daily": {"time": {"frequency": "1D"}},
            }
        },
    }
    aligned = align_sources_to_reference_times(
        datasets,
        configuration,
        reference_times=reference,
    )
    assert aligned["fine"].value.values[:, 0, 0].tolist() == [1.5, 5.5, 8.0]
    assert aligned["daily"].value.values[:, 0, 0].tolist() == [10.0, 10.0, 10.0]
    report = verify_timestamp_alignment(aligned, reference, configuration)
    assert report["valid"] is True


def test_constructed_features_are_in_memory_operations() -> None:
    data = xr.Dataset(
        {"value": (("time", "lat", "lon"), np.arange(4.0).reshape(4, 1, 1))},
        coords={
            "time": pd.date_range("2026-01-01", periods=4, freq="1D"),
            "lat": [33.0],
            "lon": [-84.0],
        },
    )
    rolling = rolling_mean(data, 3, center=True, min_periods=1)
    weekly = resampled_mean(data, "2D")
    assert rolling.value.values[:, 0, 0].tolist() == [0.5, 1.0, 2.0, 2.5]
    assert weekly.value.values[:, 0, 0].tolist() == [0.5, 2.5]


class _FakeProcessor:
    loaded_from = None

    def __init__(self, x1_name: str, x2_name: str) -> None:
        self.coordinates = (x1_name, x2_name)
        self.calls = []

    def __call__(self, data, method=None):
        self.calls.append(method)
        return data

    def save(self, directory: str) -> None:
        self.saved_to = directory
        with open(f"{directory}/processor.marker", "w", encoding="utf-8") as stream:
            stream.write("saved")

    @classmethod
    def load(cls, directory: str):
        processor = cls("lat", "lon")
        processor.loaded_from = directory
        return processor


def test_data_processor_manager_supports_experiment_and_fold_lifecycles(tmp_path) -> None:
    configuration = {
        "filepaths": {"working": {"models_directory": str(tmp_path / "models")}},
        "deepsensor": {
            "data_processor": {
                "coordinate_names": ["lat", "lon"],
                "normalization_methods": {"source": "mean_std"},
            }
        },
    }
    manager = DataProcessorManager(configuration, factory=_FakeProcessor)
    processor, processed = manager.fit_or_load(
        {"source": xr.Dataset()}, fold_id=2
    )
    assert processor.coordinates == ("lat", "lon")
    assert processor.calls == ["mean_std"]
    assert "source" in processed
    assert manager.processor_directory(2).name == "data_processor_fold_2"

    loaded, transformed = manager.fit_or_load(
        {"source": xr.Dataset()}, fold_id=2
    )
    assert loaded.loaded_from == str(manager.processor_directory(2))
    assert "source" in transformed


class _IdentityProcessorManager:
    def fit_or_load(self, datasets, *, fold_id=None, force_fit=False):
        return object(), datasets

    def transform(self, processor, datasets):
        return datasets


class _ConditioningManager:
    configuration = {
        "aqdatafusion": {
            "workflow": {"mode": "retrospective"},
            "inputs": {"ground_monitors": {"enabled": True, "use_as_context": True}},
        },
        "input_data": {
            "datasets": {
                "ground_monitors": {
                    "variable_prefix": "ground_monitors_",
                    "site_id": "site_id",
                    "coordinate_names": {"latitude": "lat", "longitude": "lon", "time": "time"},
                    "time": {"frequency": "1h"},
                },
                "grid": {
                    "variable_prefix": "grid_",
                    "coordinate_names": {"latitude": "lat", "longitude": "lon", "time": "time"},
                    "time": {"frequency": "1h"},
                },
            }
        },
    }

    def __init__(self, datasets):
        self.datasets = datasets

    def read_databases(self, source_keys=None, **selection):
        return self.datasets


def test_prepare_training_testing_data_handles_no_split_and_combined_folds() -> None:
    times = pd.date_range("2026-01-01T00:30", periods=4, freq="1h", tz="UTC")
    monitors = pd.DataFrame(
        {
            "site_id": [site for site in ("A", "B") for _ in times],
            "lat": [33.0 if site == "A" else 33.1 for site in ("A", "B") for _ in times],
            "lon": [-84.0] * 8,
            "time": list(times) * 2,
            "NO2": np.arange(8.0),
        }
    )
    grid = xr.Dataset(
        {"value": (("time", "lat", "lon"), np.ones((4, 1, 1)))},
        coords={"time": times, "lat": [33.0], "lon": [-84.0]},
    )
    manager = _ConditioningManager({"ground_monitors": monitors, "grid": grid})
    processor_manager = _IdentityProcessorManager()

    no_split = prepare_training_testing_data(
        manager, processor_manager=processor_manager
    )
    assert len(no_split.raw_training["ground_monitors"]) == 8
    assert len(no_split.raw_testing["ground_monitors"]) == 8
    assert no_split.metadata["processor_fold_id"] is None

    folded = prepare_training_testing_data(
        manager,
        temporal_folds=2,
        temporal_fold=0,
        spatial_folds=2,
        spatial_fold=0,
        processor_manager=processor_manager,
    )
    assert set(folded.raw_testing["ground_monitors"]["site_id"]) == {"A"}
    assert len(folded.raw_testing["ground_monitors"]["time"].unique()) == 2
    assert set(folded.raw_testing_context["ground_monitors"]["site_id"]) == {"B"}
    assert len(folded.raw_testing_context["ground_monitors"]["time"].unique()) == 2
    assert set(folded.testing_context["ground_monitors"]["site_id"]) == {"B"}
    assert folded.metadata["processor_fold_id"] == "temporal_2_0__spatial_2_0"


def test_spatial_training_site_count_balances_test_reuse() -> None:
    times = pd.date_range("2026-01-01T00:30", periods=2, freq="1h", tz="UTC")
    sites = list("ABCDE")
    monitors = pd.DataFrame(
        {
            "site_id": [site for site in sites for _ in times],
            "lat": [33.0 + index / 10 for index, site in enumerate(sites) for _ in times],
            "lon": [-84.0] * (len(sites) * len(times)),
            "time": list(times) * len(sites),
            "NO2": np.arange(len(sites) * len(times), dtype=float),
        }
    )
    grid = xr.Dataset(
        {"value": (("time", "lat", "lon"), np.ones((2, 1, 1)))},
        coords={"time": times, "lat": [33.0], "lon": [-84.0]},
    )
    manager = _ConditioningManager({"ground_monitors": monitors, "grid": grid})
    processor_manager = _IdentityProcessorManager()
    tested = []
    for fold in range(3):
        result = prepare_training_testing_data(
            manager,
            spatial_training_sites=3,
            spatial_folds=3,
            spatial_fold=fold,
            processor_manager=processor_manager,
        )
        assert len(set(result.raw_training["ground_monitors"]["site_id"])) == 3
        assert len(set(result.raw_testing["ground_monitors"]["site_id"])) == 2
        tested.extend(result.metadata["spatial"]["testing_sites"])

    counts = pd.Series(tested).value_counts()
    assert set(counts.index) == set(sites)
    assert counts.max() - counts.min() <= 1


def test_data_processor_manager_uses_equal_coordinate_spans(tmp_path) -> None:
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return _FakeProcessor("lat", "lon")

    configuration = {
        "filepaths": {"working": {"models_directory": str(tmp_path)}},
        "region": {"bounds": {"latitude": [33.0, 35.0], "longitude": [-85.0, -82.0]}},
    }
    DataProcessorManager(configuration, factory=factory).create()

    assert captured["x1_map"] == (33.0, 36.0)
    assert captured["x2_map"] == (-85.0, -82.0)


def test_unnormalise_values_can_scale_standard_deviation_without_offset() -> None:
    class _Processor:
        def map_array(self, values, var_id, unnorm=False, add_offset=True):
            return values * 2.0 + (10.0 if add_offset else 0.0)

    manager = DataProcessorManager({})
    processor = _Processor()
    assert manager.unnormalise_values(processor, "var", np.array([1.0]))[0] == 12.0
    assert manager.unnormalise_values(processor, "var", np.array([1.0]), add_offset=False)[0] == 2.0
