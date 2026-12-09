"""Database-update workflow stage and public orchestration helper."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from aqdatafusion.contracts import WorkflowContext
from aqdatafusion.data_management import DatabaseManager
from aqdatafusion.data_management.manager import source_incremental_settings
from aqdatafusion.utils.operational_logging import write_database_update_report


class DatabaseUpdateStage:
    """Run an incremental input-data database update for a workflow context."""

    name = "database_update"

    def __init__(self, start_time: Any, end_time: Any, *, source_keys: Optional[Sequence[str]] = None, conflict_policy: str = "fill_missing", override: bool = False, manager: Optional[DatabaseManager] = None):
        self.start_time = start_time
        self.end_time = end_time
        self.source_keys = source_keys
        self.conflict_policy = conflict_policy
        self.override = override
        self.manager = manager

    def run(self, context: WorkflowContext) -> WorkflowContext:
        manager = self.manager or DatabaseManager(context.configuration)
        report = manager.update(self.start_time, self.end_time, source_keys=self.source_keys, conflict_policy=self.conflict_policy, override=self.override)
        context.features["database_update"] = report.as_dict()
        context.warnings.extend(report.warnings)
        return context


def run_database_update(configuration: Mapping[str, Any], start_time: Any, end_time: Any, *, source_keys: Optional[Sequence[str]] = None, conflict_policy: str = "fill_missing", override: bool = False, data_sources: Optional[Mapping[str, Any]] = None, preprocessors: Optional[Mapping[str, Any]] = None, operation_name: str = "database_update", source_windows: Optional[Mapping[str, Sequence[Any]]] = None) -> dict[str, Any]:
    """Execute database-update mode without invoking forecasting stages.

    ``source_windows`` optionally maps a source key to its own ``(start, end)``
    interval, overriding ``start_time`` and ``end_time`` for that source only.
    """
    started_at = datetime.now(timezone.utc)
    manager = DatabaseManager(configuration, data_sources=data_sources, preprocessors=preprocessors)
    options: dict[str, Any] = {}
    if source_windows is not None:
        options["source_windows"] = source_windows
    try:
        result = manager.update(start_time, end_time, source_keys=source_keys, conflict_policy=conflict_policy, override=override, **options).as_dict()
    except Exception as error:
        failure = {
            "start_time": str(start_time),
            "end_time": str(end_time),
            "sources": {},
            "warnings": [],
            "error": {"type": type(error).__name__, "message": str(error)},
        }
        write_database_update_report(configuration, operation_name, started_at, failure)
        raise
    report_path, report_warnings = write_database_update_report(
        configuration, operation_name, started_at, result
    )
    result["operational_report_path"] = str(report_path)
    if report_warnings:
        result.setdefault("warnings", []).extend(report_warnings)
    return result


def _anchor_time(now: Any = None) -> pd.Timestamp:
    """Return the current (or injected) time aligned to the UTC hour."""

    anchor = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if anchor.tzinfo is None:
        anchor = anchor.tz_localize("UTC")
    else:
        anchor = anchor.tz_convert("UTC")
    return anchor.floor("h")


def _window_from_settings(
    settings: Mapping[str, Any], anchor: pd.Timestamp
) -> tuple[pd.Timestamp, pd.Timestamp, dict[str, Any]]:
    """Calculate a UTC-aligned rolling window from resolved incremental settings."""

    timezone_name = str(settings.get("timezone", "UTC"))
    if timezone_name != "UTC":
        raise ValueError("incremental_update.timezone must be UTC")
    if str(settings.get("time_alignment", "hour")) != "hour":
        raise ValueError("incremental_update.time_alignment must be 'hour'")
    try:
        lookback_days = float(settings.get("lookback_days", 2))
        lookahead_days = float(settings.get("lookahead_days", 0))
        max_window_days = float(settings.get("max_window_days", 14))
    except (TypeError, ValueError) as error:
        raise ValueError(
            "incremental update day settings must be numeric"
        ) from error
    if lookback_days < 0 or lookahead_days < 0:
        raise ValueError("lookback_days and lookahead_days must be non-negative")
    window_days = lookback_days + lookahead_days
    if max_window_days <= 0 or window_days > max_window_days:
        raise ValueError(
            "incremental update window exceeds max_window_days: "
            f"{window_days:g} > {max_window_days:g}"
        )
    start = anchor - pd.Timedelta(days=lookback_days)
    end = anchor + pd.Timedelta(days=lookahead_days)
    metadata = {
        "anchor_time": anchor.isoformat(),
        "lookback_days": lookback_days,
        "lookahead_days": lookahead_days,
        "max_window_days": max_window_days,
        "timezone": timezone_name,
        "time_alignment": "hour",
    }
    return start, end, metadata


def _incremental_update_window(
    configuration: Mapping[str, Any], now: Any = None, source_key: Optional[str] = None
) -> tuple[pd.Timestamp, pd.Timestamp, dict[str, Any]]:
    """Calculate the UTC-aligned rolling window for an incremental update."""

    settings = source_incremental_settings(configuration, source_key)
    return _window_from_settings(settings, _anchor_time(now))


def _enabled_input_keys(configuration: Mapping[str, Any]) -> list[str]:
    inputs = configuration.get("aqdatafusion", {}).get("inputs", {})
    return [
        key
        for key, settings in inputs.items()
        if isinstance(settings, Mapping) and settings.get("enabled")
    ]


def run_incremental_database_update(
    configuration: Mapping[str, Any],
    *,
    now: Any = None,
    source_keys: Optional[Sequence[str]] = None,
    conflict_policy: Optional[str] = None,
    override: bool = False,
    data_sources: Optional[Mapping[str, Any]] = None,
    preprocessors: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Update databases over rolling windows ending in the future.

    Each source uses the global ``database.incremental_update`` settings unless
    ``aqdatafusion.inputs.<source>.incremental_update`` overrides them, for
    example to look further back for a source with slow publication, or to
    look ahead for a forecast source such as GEOS-CF. The global look-ahead is
    zero, so observation sources never request future timestamps.

    ``now`` is injectable for deterministic tests; production callers should
    omit it so the system UTC time is used. Scheduling this explicit function
    is intentionally left to cron or an NCCS batch wrapper.
    """

    anchor = _anchor_time(now)
    global_start, global_end, global_metadata = _window_from_settings(
        source_incremental_settings(configuration), anchor
    )
    selected = list(source_keys) if source_keys is not None else _enabled_input_keys(configuration)
    source_windows: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    source_metadata: dict[str, Any] = {}
    for source_key in selected:
        start, end, metadata = _window_from_settings(
            source_incremental_settings(configuration, source_key), anchor
        )
        source_windows[source_key] = (start, end)
        source_metadata[source_key] = metadata
    starts = [global_start, *(window[0] for window in source_windows.values())]
    ends = [global_end, *(window[1] for window in source_windows.values())]

    database_settings = configuration.get("aqdatafusion", {}).get("database", {})
    selected_policy = conflict_policy or database_settings.get(
        "default_conflict_policy", "fill_missing"
    )
    result = run_database_update(
        configuration,
        min(starts),
        max(ends),
        source_keys=source_keys,
        conflict_policy=selected_policy,
        override=override,
        data_sources=data_sources,
        preprocessors=preprocessors,
        operation_name="incremental_database_update",
        source_windows=source_windows,
    )
    result["incremental_update"] = {**global_metadata, "sources": source_metadata}
    return result


__all__ = [
    "DatabaseUpdateStage",
    "run_database_update",
    "run_incremental_database_update",
]
