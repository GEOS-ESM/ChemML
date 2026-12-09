"""Tests for the rolling database-update orchestration helper."""

import pandas as pd
import pytest

from aqdatafusion.orchestration import run_incremental_database_update
from aqdatafusion.orchestration.database_update import _incremental_update_window


class RecordingManager:
    def __init__(self, configuration, *, data_sources=None, preprocessors=None):
        self.calls = []

    def update(self, start_time, end_time, **kwargs):
        self.calls.append((start_time, end_time, kwargs))

        class Report:
            def as_dict(self):
                return {"start_time": str(start_time), "end_time": str(end_time), "sources": {}, "warnings": []}

        return Report()


def _configuration(tmp_path=None):
    configuration = {
        "aqdatafusion": {
            "database": {
                "default_conflict_policy": "preserve_existing",
                "incremental_update": {
                    "lookback_days": 2,
                    "lookahead_days": 0,
                    "max_window_days": 14,
                    "timezone": "UTC",
                    "time_alignment": "hour",
                },
                "operational_logging": {"retain_days": 365},
            },
            "inputs": {
                "GEOS-CF": {"enabled": True, "incremental_update": {"lookahead_days": 5}},
            },
        }
    }
    if tmp_path is not None:
        configuration["filepaths"] = {"working": {"logs_directory": str(tmp_path)}}
    return configuration


def test_incremental_update_uses_aligned_rolling_window(monkeypatch, tmp_path):
    manager = RecordingManager(_configuration(tmp_path))
    monkeypatch.setattr(
        "aqdatafusion.orchestration.database_update.DatabaseManager",
        lambda configuration, **kwargs: manager,
    )

    result = run_incremental_database_update(
        _configuration(tmp_path),
        now="2026-11-18T14:37:42-05:00",
        source_keys=["GEOS-CF"],
    )

    start, end, options = manager.calls[0]
    assert start == pd.Timestamp("2026-11-16T19:00:00Z").to_pydatetime()
    assert end == pd.Timestamp("2026-11-23T19:00:00Z").to_pydatetime()
    assert options["source_keys"] == ["GEOS-CF"]
    assert options["conflict_policy"] == "preserve_existing"
    assert result["incremental_update"]["anchor_time"] == "2026-11-18T19:00:00+00:00"
    assert result["operational_report_path"].endswith(".txt")


def test_incremental_update_applies_per_source_lookback(monkeypatch, tmp_path):
    configuration = _configuration(tmp_path)
    configuration["aqdatafusion"]["inputs"] = {
        "VIIRS": {
            "enabled": True,
            "incremental_update": {"lookback_days": 21, "max_window_days": 21},
        },
        "GEOS-CF": {"enabled": True, "incremental_update": {"lookahead_days": 5}},
    }
    manager = RecordingManager(configuration)
    monkeypatch.setattr(
        "aqdatafusion.orchestration.database_update.DatabaseManager",
        lambda configuration, **kwargs: manager,
    )

    result = run_incremental_database_update(
        configuration,
        now="2026-11-18T19:00:00Z",
        source_keys=["GEOS-CF", "VIIRS"],
    )

    start, end, options = manager.calls[0]
    windows = options["source_windows"]
    assert start == pd.Timestamp("2026-10-28T19:00:00Z").to_pydatetime()
    assert end == pd.Timestamp("2026-11-23T19:00:00Z").to_pydatetime()
    assert windows["VIIRS"] == (
        pd.Timestamp("2026-10-28T19:00:00Z"),
        pd.Timestamp("2026-11-18T19:00:00Z"),
    )
    assert windows["GEOS-CF"][0] == pd.Timestamp("2026-11-16T19:00:00Z")
    assert result["incremental_update"]["sources"]["VIIRS"]["lookback_days"] == 21


def test_observation_sources_do_not_look_ahead_by_default():
    configuration = _configuration()

    start, end, metadata = _incremental_update_window(configuration, "2026-11-18T14:37:42-05:00")

    assert end == pd.Timestamp("2026-11-18T19:00:00Z")
    assert metadata["lookahead_days"] == 0


def test_incremental_update_rejects_window_over_maximum():
    configuration = _configuration()
    configuration["aqdatafusion"]["database"]["incremental_update"]["max_window_days"] = 6
    configuration["aqdatafusion"]["database"]["incremental_update"]["lookahead_days"] = 5

    with pytest.raises(ValueError, match="exceeds max_window_days"):
        run_incremental_database_update(configuration, now="2026-11-18T00:00:00Z")


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("lookback_days", -1, "lookback_days"),
        ("lookahead_days", -1, "lookahead_days"),
        ("timezone", "America/New_York", "timezone"),
        ("time_alignment", "day", "time_alignment"),
    ],
)
def test_incremental_update_rejects_invalid_settings(setting, value, message):
    configuration = _configuration()
    configuration["aqdatafusion"]["database"]["incremental_update"][setting] = value

    with pytest.raises(ValueError, match=message):
        run_incremental_database_update(configuration, now="2026-11-18T00:00:00Z")
