"""Regression tests for NaN-masked testing targets in model evaluation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from aqdatafusion.orchestration import model_evaluation as evaluation


def _testing_target() -> pd.DataFrame:
    # Two sites, two times; no time has every pollutant observed at once.
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-12-05 12:00", "2026-12-05 13:00"]), [1.0, 2.0], [10.0]],
        names=["time", "x1", "x2"],
    )
    return pd.DataFrame(
        {
            "ground_monitors_PM2.5": [1.0, np.nan, np.nan, 4.0],
            "ground_monitors_NO2": [np.nan, 2.0, 3.0, np.nan],
        },
        index=index,
    )


def test_masked_testing_loader_keeps_all_rows_and_records_observed_mask(monkeypatch):
    target = _testing_target()
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return lambda *args, **kwargs: None

    monkeypatch.setattr(evaluation, "_task_loader_factory", lambda: factory)
    monkeypatch.setattr(evaluation, "_remove_redundant_zero_delta_ids", lambda loader: None)
    testing = SimpleNamespace(target=[target], context=[], aux_at_targets=None)
    processor = SimpleNamespace(
        map_coord_array=lambda coords, unnorm: (coords[0], coords[1])
    )
    _, mask = evaluation._masked_testing_loader(
        testing, {}, ["ground_monitors_PM2.5", "ground_monitors_NO2"], processor
    )

    filled = captured["target"]
    assert len(filled) == len(target)
    assert not filled.isna().any().any()
    assert bool(mask.loc[(pd.Timestamp("2026-12-05 12:00"), 1.0, 10.0), "ground_monitors_PM2.5"])
    assert not bool(mask.loc[(pd.Timestamp("2026-12-05 12:00"), 1.0, 10.0), "ground_monitors_NO2"])
    assert list(mask.index.names) == ["time", "lat", "lon"]


def test_observed_rows_maps_prediction_locations_to_nearest_site():
    target = _testing_target()
    mask = target.notna()
    mask.index = mask.index.set_names(["time", "lat", "lon"])
    date = pd.Timestamp("2026-12-05 12:00")
    coordinates = (np.array([1.05, 1.95]), np.array([10.0, 10.0]))

    pm25 = evaluation._observed_rows(mask, date, coordinates, "ground_monitors_PM2.5")
    no2 = evaluation._observed_rows(mask, date, coordinates, "ground_monitors_NO2")

    assert pm25.tolist() == [True, False]
    assert no2.tolist() == [False, True]


def test_observed_rows_returns_all_false_for_unknown_target():
    mask = _testing_target().notna()
    mask.index = mask.index.set_names(["time", "lat", "lon"])
    flags = evaluation._observed_rows(
        mask, pd.Timestamp("2026-12-05 12:00"), (np.array([1.0]), np.array([10.0])), "missing"
    )
    assert flags.tolist() == [False]
