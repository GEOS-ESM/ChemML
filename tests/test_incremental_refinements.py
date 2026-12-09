"""Offline tests for missing-date requests, per-source windows, and attempt settling."""

from pathlib import Path

import pandas as pd
import xarray as xr

from aqdatafusion.contracts import DatasetBundle
from aqdatafusion.data_management import DatabaseManager
from aqdatafusion.data_management import manager as manager_module
from tests.test_database_integration import SyntheticAdapter, _configuration


class NoDataAdapter:
    """Return no bundle, as an adapter does when the source publishes nothing."""

    def __init__(self) -> None:
        self.calls: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def acquire(self, request, configuration):
        self.calls.append((pd.Timestamp(request.start_time), pd.Timestamp(request.end_time)))
        return None


def _grid_configuration(root: Path, latency_days: float | None = None):
    configuration = _configuration(root)
    settings = {"enabled": True}
    if latency_days is not None:
        settings["incremental_update"] = {"publication_latency_days": latency_days}
    configuration["aqdatafusion"]["inputs"]["grid"] = settings
    return configuration


def test_request_runs_group_contiguous_missing_times(tmp_path):
    manager = DatabaseManager(_grid_configuration(tmp_path), data_sources={}, preprocessors={})
    source = _grid_configuration(tmp_path)["input_data"]["datasets"]["grid"]
    missing = pd.DatetimeIndex(
        [
            "2026-01-01T03:00Z",
            "2026-01-01T04:00Z",
            "2026-01-01T05:00Z",
            "2026-01-01T09:00Z",
        ]
    )

    runs = manager._request_runs(missing, source)

    assert [(start.isoformat(), end.isoformat()) for start, end, _ in runs] == [
        ("2026-01-01T03:00:00+00:00", "2026-01-01T06:00:00+00:00"),
        ("2026-01-01T09:00:00+00:00", "2026-01-01T10:00:00+00:00"),
    ]


def test_update_requests_only_the_missing_run(tmp_path):
    configuration = _grid_configuration(tmp_path)
    grid = SyntheticAdapter("grid")
    manager = DatabaseManager(configuration, data_sources={"grid": grid})
    manager.update("2026-01-01T00:00Z", "2026-01-01T03:00Z", source_keys=["grid"])
    manager.update("2026-01-01T06:00Z", "2026-01-02T00:00Z", source_keys=["grid"])
    grid.calls.clear()

    report = manager.update("2026-01-01T00:00Z", "2026-01-02T00:00Z", source_keys=["grid"])

    assert grid.calls == [
        (pd.Timestamp("2026-01-01T03:00Z"), pd.Timestamp("2026-01-01T06:00Z"))
    ]
    assert report.sources["grid"]["status"] == "updated"
    assert report.sources["grid"]["integrity"]["valid"]


def test_source_windows_override_the_shared_interval(tmp_path):
    configuration = _grid_configuration(tmp_path)
    points = SyntheticAdapter("points")
    grid = SyntheticAdapter("grid")
    manager = DatabaseManager(configuration, data_sources={"points": points, "grid": grid})

    report = manager.update(
        "2026-01-01T00:00Z",
        "2026-01-01T06:00Z",
        source_keys=["points", "grid"],
        source_windows={"grid": ("2026-01-01T02:00Z", "2026-01-01T04:00Z")},
    )

    assert points.calls == [
        (pd.Timestamp("2026-01-01T00:00Z"), pd.Timestamp("2026-01-01T06:00Z"))
    ]
    assert grid.calls == [
        (pd.Timestamp("2026-01-01T02:00Z"), pd.Timestamp("2026-01-01T04:00Z"))
    ]
    assert report.sources["grid"]["window"]["end_time"] == "2026-01-01T04:00:00+00:00"


def test_unpublished_times_are_retried_until_latency_has_elapsed(tmp_path, monkeypatch):
    configuration = _grid_configuration(tmp_path, latency_days=1)
    adapter = NoDataAdapter()
    manager = DatabaseManager(configuration, data_sources={"grid": adapter})
    clock = {"now": pd.Timestamp("2026-01-01T12:00Z")}
    monkeypatch.setattr(manager_module, "_now_utc", lambda: clock["now"])

    manager.update("2026-01-01T00:00Z", "2026-01-01T06:00Z", source_keys=["grid"])
    assert len(adapter.calls) == 1
    assert (tmp_path / "grid" / ".acquisition_attempts.json").exists()

    clock["now"] = pd.Timestamp("2026-01-01T20:00Z")
    report = manager.update("2026-01-01T00:00Z", "2026-01-01T06:00Z", source_keys=["grid"])
    assert len(adapter.calls) == 2
    assert report.sources["grid"]["settled_unavailable_timestamps"] == []

    clock["now"] = pd.Timestamp("2026-01-02T12:00Z")
    report = manager.update("2026-01-01T00:00Z", "2026-01-01T06:00Z", source_keys=["grid"])
    assert len(adapter.calls) == 3
    assert report.sources["grid"]["settled_unavailable_timestamps"] == []

    clock["now"] = pd.Timestamp("2026-01-02T13:00Z")
    report = manager.update("2026-01-01T00:00Z", "2026-01-01T06:00Z", source_keys=["grid"])
    assert len(adapter.calls) == 3
    assert report.sources["grid"]["missing_timestamps"] == []
    assert len(report.sources["grid"]["settled_unavailable_timestamps"]) == 6
    assert report.sources["grid"]["status"] == "checked"


def test_sources_without_latency_do_not_record_attempts(tmp_path):
    configuration = _grid_configuration(tmp_path)
    adapter = NoDataAdapter()
    manager = DatabaseManager(configuration, data_sources={"grid": adapter})

    manager.update("2026-01-01T00:00Z", "2026-01-01T03:00Z", source_keys=["grid"])

    assert not (tmp_path / "grid" / ".acquisition_attempts.json").exists()
