"""Metrics and plots for retrospective fold prediction files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


METHOD_COLUMNS = {
    "ConvNP": "model_mean",
    "GEOS-CF": "baseline_geos_cf",
    "Nearest Monitor": "baseline_nearest_monitor",
}


def load_prediction_files(validation_directory: str | Path) -> pd.DataFrame:
    """Load all root and fold-specific prediction CSVs under a directory."""

    root = Path(validation_directory).expanduser()
    paths = sorted(root.glob("predictions.csv"))
    paths += sorted(root.glob("predictions_fold_*/predictions.csv"))
    if not paths:
        raise FileNotFoundError(f"no prediction CSVs found under {root}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        frame["fold"] = (
            path.parent.name.removeprefix("predictions_fold_")
            if path.parent != root
            else "unsplit"
        )
        frame["prediction_file"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def compute_metrics(
    frame: pd.DataFrame,
    *,
    minimum_completeness: float = 0.8,
    methods: Mapping[str, str] = METHOD_COLUMNS,
) -> pd.DataFrame:
    """Compute pollutant-specific metrics for one pooled or fold subset."""

    rows: list[dict[str, Any]] = []
    for pollutant, pollutant_frame in frame.groupby("variable", sort=True):
        for method, column in methods.items():
            if column not in pollutant_frame:
                continue
            truth = pd.to_numeric(pollutant_frame["truth"], errors="coerce")
            prediction = pd.to_numeric(pollutant_frame[column], errors="coerce")
            eligible_sites = _eligible_site_mask(pollutant_frame, truth)
            valid = eligible_sites & truth.notna() & prediction.notna()
            n_total = int(eligible_sites.sum())
            n_valid = int(valid.sum())
            completeness = n_valid / n_total if n_total else 0.0
            result: dict[str, Any] = {
                "pollutant": pollutant,
                "method": method,
                "n_total": n_total,
                "n_valid": n_valid,
                "completeness": completeness,
            }
            if n_total == 0 or completeness < minimum_completeness:
                result["valid_metric"] = False
                for metric in (
                    "bias", "mae", "rmse", "pearson_correlation", "r_squared",
                    "r_squared_spatial_median", "r_squared_temporal_median",
                    "normalized_residual_mean", "normalized_residual_standard_deviation",
                    "normalized_residual_skewness", "normalized_residual_kurtosis",
                ):
                    result[metric] = np.nan
                rows.append(result)
                continue
            y_true = truth[valid].to_numpy(float)
            y_pred = prediction[valid].to_numpy(float)
            error = y_pred - y_true
            result.update(
                valid_metric=True,
                bias=float(np.mean(error)),
                mae=float(np.mean(np.abs(error))),
                rmse=float(np.sqrt(np.mean(error**2))),
                pearson_correlation=_pearson(y_true, y_pred),
                r_squared=_r_squared(y_true, y_pred),
                r_squared_spatial_median=_grouped_r_squared(
                    pollutant_frame.loc[valid], y_true, y_pred, ["lat", "lon"]
                ),
                r_squared_temporal_median=_grouped_r_squared(
                    pollutant_frame.loc[valid], y_true, y_pred, ["time"]
                ),
            )
            if method == "ConvNP":
                normalized = _normalized_residuals(pollutant_frame.loc[valid], error)
                result["normalized_residual_mean"] = _safe_mean(normalized)
                result["normalized_residual_standard_deviation"] = _safe_std(normalized)
                result["normalized_residual_skewness"] = _skew(normalized)
                result["normalized_residual_kurtosis"] = _kurtosis(normalized)
            rows.append(result)
    return pd.DataFrame(rows)


def compute_confidence_coverage(
    frame: pd.DataFrame,
    *,
    confidence_levels: Sequence[float],
    minimum_completeness: float = 0.8,
) -> pd.DataFrame:
    """Compute empirical posterior or Gaussian confidence-interval coverage."""

    rows: list[dict[str, Any]] = []
    sample_columns = sorted(
        [column for column in frame.columns if column.startswith("model_sample_")],
        key=lambda value: int(value.rsplit("_", 1)[1]),
    )
    for pollutant, group in frame.groupby("variable", sort=True):
        truth = pd.to_numeric(group["truth"], errors="coerce")
        mean = pd.to_numeric(group["model_mean"], errors="coerce")
        std = pd.to_numeric(group.get("model_std"), errors="coerce")
        eligible_sites = _eligible_site_mask(group, truth)
        base_valid = eligible_sites & truth.notna() & mean.notna()
        n_expected = int(eligible_sites.sum())
        for confidence in confidence_levels:
            alpha = (1.0 - float(confidence)) / 2.0
            if sample_columns:
                samples = group[sample_columns].apply(pd.to_numeric, errors="coerce")
                lower = samples.quantile(alpha, axis=1)
                upper = samples.quantile(1.0 - alpha, axis=1)
                interval_method = "posterior_samples"
                valid = base_valid & lower.notna() & upper.notna()
            else:
                z = _normal_quantile((1.0 + float(confidence)) / 2.0)
                lower = mean - z * std
                upper = mean + z * std
                interval_method = "gaussian_mean_std"
                valid = base_valid & std.notna() & np.isfinite(std)
            n_valid = int(valid.sum())
            completeness = n_valid / n_expected if n_expected else 0.0
            row: dict[str, Any] = {
                "pollutant": pollutant,
                "confidence_level": float(confidence),
                "interval_method": interval_method,
                "n_total": n_expected,
                "n_valid": n_valid,
                "completeness": completeness,
                "valid_metric": completeness >= minimum_completeness and n_valid > 0,
            }
            row["actual_coverage"] = (
                float(((truth[valid] >= lower[valid]) & (truth[valid] <= upper[valid])).mean())
                if row["valid_metric"]
                else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)


def compute_hourly_metrics(
    frame: pd.DataFrame,
    *,
    timezone: str,
    minimum_completeness: float,
) -> pd.DataFrame:
    """Compute pollutant/method metrics grouped by local display hour."""

    local = frame.copy()
    local["local_hour"] = local["time"].dt.tz_convert(timezone).dt.hour
    results = []
    for hour, group in local.groupby("local_hour", sort=True):
        metrics = compute_metrics(group, minimum_completeness=minimum_completeness)
        metrics.insert(0, "local_hour", int(hour))
        results.append(metrics)
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def compute_site_metrics(
    frame: pd.DataFrame,
    *,
    minimum_completeness: float,
) -> pd.DataFrame:
    """Compute pollutant/method metrics independently at each monitor location."""

    results = []
    for (pollutant, lat, lon), group in frame.groupby(
        ["variable", "lat", "lon"], dropna=False, sort=True
    ):
        metrics = compute_metrics(group, minimum_completeness=minimum_completeness)
        metrics.insert(0, "lon", lon)
        metrics.insert(0, "lat", lat)
        results.append(metrics)
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def _pearson(true: np.ndarray, predicted: np.ndarray) -> float:
    if len(true) < 2 or np.std(true) == 0 or np.std(predicted) == 0:
        return np.nan
    return float(np.corrcoef(true, predicted)[0, 1])


def _r_squared(true: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.sum((true - np.mean(true)) ** 2)
    return float(1.0 - np.sum((predicted - true) ** 2) / denominator) if denominator else np.nan


def _grouped_r_squared(
    group: pd.DataFrame,
    true: np.ndarray,
    predicted: np.ndarray,
    levels: Sequence[str],
) -> float:
    values = []
    temporary = group.copy()
    temporary["_true"] = true
    temporary["_predicted"] = predicted
    for _, subset in temporary.groupby(list(levels), dropna=False):
        values.append(_r_squared(subset["_true"].to_numpy(), subset["_predicted"].to_numpy()))
    values = np.asarray(values, dtype=float)
    return float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan


def _normalized_residuals(group: pd.DataFrame, error: np.ndarray) -> np.ndarray:
    std = pd.to_numeric(group["model_std"], errors="coerce").to_numpy(float)
    valid = np.isfinite(std) & (std > 0)
    return error[valid] / std[valid]


def _eligible_site_mask(group: pd.DataFrame, truth: pd.Series) -> pd.Series:
    """Mark rows at sites that ever provide truth for this pollutant."""

    site_columns = [column for column in ("lat", "lon") if column in group.columns]
    if len(site_columns) < 2:
        return pd.Series(True, index=group.index)
    site_has_truth = truth.notna().groupby(
        [group[column] for column in site_columns], dropna=False
    ).transform("any")
    return site_has_truth.astype(bool)


def _safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else np.nan


def _safe_std(values: np.ndarray) -> float:
    return float(np.std(values)) if len(values) else np.nan


def _skew(values: np.ndarray) -> float:
    if len(values) < 3:
        return np.nan
    centered = values - np.mean(values)
    std = np.std(values)
    return float(np.mean(centered**3) / std**3) if std else np.nan


def _kurtosis(values: np.ndarray) -> float:
    if len(values) < 4:
        return np.nan
    centered = values - np.mean(values)
    std = np.std(values)
    return float(np.mean(centered**4) / std**4 - 3.0) if std else np.nan


def _normal_quantile(probability: float) -> float:
    from statistics import NormalDist

    return float(NormalDist().inv_cdf(probability))


__all__ = [
    "METHOD_COLUMNS",
    "compute_confidence_coverage",
    "compute_hourly_metrics",
    "compute_metrics",
    "compute_site_metrics",
    "load_prediction_files",
]
