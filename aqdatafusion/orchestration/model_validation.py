"""Cross-fold retrospective validation orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from aqdatafusion.validation.retrospective_metrics import (
    compute_confidence_coverage,
    compute_hourly_metrics,
    compute_metrics,
    compute_site_metrics,
    load_prediction_files,
)


def run_model_validation(
    configuration: Mapping[str, Any],
    *,
    start_time: Any = None,
    end_time: Any = None,
    validation_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Discover fold predictions, calculate metrics, and save validation plots."""

    settings = _settings(configuration, validation_options)
    directory = _validation_directory(configuration, settings)
    frame = load_prediction_files(directory.parent)
    frame = _filter_interval(frame, start_time, end_time)
    if frame.empty:
        raise ValueError("no prediction rows remain after validation filtering")

    minimum = float(settings["minimum_completeness"])
    if not 0 <= minimum <= 1:
        raise ValueError("minimum_completeness must be between 0 and 1")
    confidence_levels = [float(value) for value in settings["confidence_levels"]]
    pooled = compute_metrics(frame, minimum_completeness=minimum)
    pooled["reporting"] = "pooled"
    pooled_path = directory / "metrics_pooled.csv"
    directory.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(pooled_path, index=False)

    fold_metrics = []
    for fold, fold_frame in frame.groupby("fold", sort=True):
        metrics = compute_metrics(fold_frame, minimum_completeness=minimum)
        metrics.insert(0, "fold", fold)
        fold_metrics.append(metrics)
    by_fold = pd.concat(fold_metrics, ignore_index=True) if fold_metrics else pd.DataFrame()
    by_fold.to_csv(directory / "metrics_by_fold.csv", index=False)
    summary = _summarize_folds(by_fold)
    summary.to_csv(directory / "metrics_fold_summary.csv", index=False)

    coverage = compute_confidence_coverage(
        frame,
        confidence_levels=confidence_levels,
        minimum_completeness=minimum,
    )
    coverage.to_csv(directory / "confidence_interval_coverage.csv", index=False)
    hourly = compute_hourly_metrics(
        frame,
        timezone=str(configuration.get("region", {}).get("timezone", "UTC")),
        minimum_completeness=minimum,
    )
    hourly.to_csv(directory / "metrics_by_local_hour.csv", index=False)
    site = compute_site_metrics(frame, minimum_completeness=minimum)
    site.to_csv(directory / "metrics_by_monitor.csv", index=False)

    plot_paths = _make_plots(
        directory,
        hourly,
        site,
        coverage,
        frame,
        configuration,
    )
    reporting = str(settings["fold_reporting"])
    if reporting not in {"pooled", "fold_aggregate"}:
        raise ValueError("fold_reporting must be 'pooled' or 'fold_aggregate'")
    primary = pooled if reporting == "pooled" else summary
    primary_path = pooled_path if reporting == "pooled" else directory / "metrics_fold_summary.csv"
    return {
        "status": "model_validated",
        "metrics": primary,
        "pooled_metrics": pooled,
        "fold_metrics": by_fold,
        "fold_summary": summary,
        "coverage": coverage,
        "hourly_metrics": hourly,
        "site_metrics": site,
        "prediction_rows": len(frame),
        "metrics_path": primary_path,
        "output_directory": directory,
        "plot_paths": plot_paths,
        "reporting": reporting,
    }


def _settings(
    configuration: Mapping[str, Any], options: Optional[Mapping[str, Any]]
) -> dict[str, Any]:
    settings = dict(
        configuration.get("validation", {}).get("retrospective", {})
    )
    settings.update(dict(options or {}))
    settings.setdefault("minimum_completeness", 0.8)
    settings.setdefault("fold_reporting", "pooled")
    settings.setdefault("confidence_levels", [0.5, 0.8, 0.9, 0.95, 0.99])
    settings.setdefault("output_directory", "model_validation")
    return settings


def _validation_directory(configuration: Mapping[str, Any], settings: Mapping[str, Any]) -> Path:
    base = configuration.get("filepaths", {}).get("working", {}).get("validation_directory")
    if not base:
        raise KeyError("filepaths.working.validation_directory is required")
    return Path(str(base)).expanduser() / str(settings["output_directory"])


def _filter_interval(frame: pd.DataFrame, start_time: Any, end_time: Any) -> pd.DataFrame:
    result = frame
    if start_time is not None:
        result = result[result["time"] >= _utc(start_time)]
    if end_time is not None:
        result = result[result["time"] < _utc(end_time)]
    return result


def _utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _summarize_folds(by_fold: pd.DataFrame) -> pd.DataFrame:
    if by_fold.empty:
        return by_fold
    metric_columns = [
        column for column in by_fold.columns
        if column not in {"fold", "pollutant", "method", "valid_metric"}
        and pd.api.types.is_numeric_dtype(by_fold[column])
    ]
    rows = []
    for (pollutant, method), group in by_fold.groupby(["pollutant", "method"], sort=True):
        row: dict[str, Any] = {
            "pollutant": pollutant,
            "method": method,
            "n_folds": int(group["fold"].nunique()),
            "valid_folds": int(group["valid_metric"].fillna(False).sum()),
        }
        for metric in metric_columns:
            values = pd.to_numeric(group.loc[group["valid_metric"] == True, metric], errors="coerce").dropna()
            row[f"{metric}_min"] = values.min() if len(values) else np.nan
            row[f"{metric}_max"] = values.max() if len(values) else np.nan
            row[f"{metric}_mean"] = values.mean() if len(values) else np.nan
            row[f"{metric}_median"] = values.median() if len(values) else np.nan
            row[f"{metric}_std"] = values.std(ddof=0) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _make_plots(
    directory: Path,
    hourly: pd.DataFrame,
    site: pd.DataFrame,
    coverage: pd.DataFrame,
    frame: pd.DataFrame,
    configuration: Mapping[str, Any],
) -> list[Path]:
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    for pollutant in sorted(frame["variable"].dropna().unique()):
        subset = hourly[hourly["pollutant"] == pollutant]
        if not subset.empty:
            figure, axis = plt.subplots(figsize=(9, 5))
            for method, values in subset.groupby("method"):
                values = values.sort_values("local_hour")
                axis.plot(values["local_hour"], values["rmse"], marker="o", label=method)
            axis.set(
                xlabel=f"Hour of day ({configuration.get('region', {}).get('timezone', 'UTC')})",
                ylabel="RMSE",
                title=f"{pollutant}: RMSE by local hour",
                xlim=(0, 23),
            )
            axis.grid(alpha=0.3)
            axis.legend()
            path = directory / f"rmse_by_local_hour_{_safe_name(pollutant)}.png"
            figure.tight_layout(); figure.savefig(path, dpi=150); plt.close(figure)
            paths.append(path)

        site_subset = site[(site["pollutant"] == pollutant) & (site["valid_metric"] == True)]
        if not site_subset.empty:
            figure = plt.figure(figsize=(7, 6))
            axis = figure.add_subplot(111, projection="polar")
            truth = pd.to_numeric(
                frame.loc[frame["variable"] == pollutant, "truth"], errors="coerce"
            ).dropna()
            reference_std = float(truth.std(ddof=0)) if len(truth) else np.nan
            if np.isfinite(reference_std):
                theta = np.linspace(0.0, np.pi / 2.0, 256)
                axis.plot(
                    theta,
                    np.full_like(theta, reference_std),
                    "k--",
                    linewidth=1.0,
                    label="Truth standard deviation",
                )
            styles = {
                "ConvNP": {"color": "tab:blue", "marker": "o"},
                "GEOS-CF": {"color": "tab:red", "marker": "s"},
                "Nearest Monitor": {"color": "black", "marker": "^"},
            }
            for method, values in site_subset.groupby("method"):
                correlation = values["pearson_correlation"].clip(-1, 1)
                axis.scatter(
                    np.arccos(correlation), values["rmse"], label=method,
                    alpha=0.8, s=28, **styles.get(method, {}),
                )
            axis.set_title(f"{pollutant}: monitor-level Taylor diagram")
            axis.set_thetamin(0)
            axis.set_thetamax(90)
            correlations = np.array([1.0, 0.9, 0.8, 0.6, 0.4, 0.2, 0.0])
            axis.set_thetagrids(
                np.degrees(np.arccos(correlations)),
                labels=[f"{value:g}" for value in correlations],
            )
            axis.set_xlabel("Correlation (1 at 0°, 0 at 90°); radial axis = RMSE")
            axis.legend(loc="best")
            path = directory / f"taylor_by_monitor_{_safe_name(pollutant)}.png"
            figure.tight_layout(); figure.savefig(path, dpi=150); plt.close(figure)
            paths.append(path)

        coverage_subset = coverage[coverage["pollutant"] == pollutant]
        if not coverage_subset.empty:
            figure, axis = plt.subplots(figsize=(7, 5))
            axis.plot([0, 1], [0, 1], "k--", label="nominal")
            axis.plot(
                coverage_subset["confidence_level"],
                coverage_subset["actual_coverage"],
                marker="o",
                label="actual",
            )
            axis.set(
                xlabel="Nominal confidence level",
                ylabel="Actual coverage",
                title=f"{pollutant}: confidence-interval coverage",
                xlim=(0, 1), ylim=(0, 1),
            )
            axis.grid(alpha=0.3); axis.legend()
            path = directory / f"confidence_coverage_{_safe_name(pollutant)}.png"
            figure.tight_layout(); figure.savefig(path, dpi=150); plt.close(figure)
            paths.append(path)
    return paths


def _safe_name(value: Any) -> str:
    return str(value).lower().replace(".", "p").replace(" ", "_")


__all__ = ["run_model_validation"]
