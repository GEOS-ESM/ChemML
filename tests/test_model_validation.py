import numpy as np
import pandas as pd

from aqdatafusion.validation.retrospective_metrics import (
    compute_confidence_coverage,
    compute_metrics,
    load_prediction_files,
)


def _predictions():
    return pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC"),
            "lat": [1.0] * 5,
            "lon": [2.0] * 5,
            "variable": ["NO2"] * 5,
            "truth": [1.0, 2.0, 3.0, 4.0, np.nan],
            "model_mean": [1.1, 1.9, 3.2, 3.8, 5.0],
            "model_std": [0.2] * 5,
            "baseline_geos_cf": [1.0] * 5,
            "baseline_nearest_monitor": [1.2, 2.2, 2.8, 4.1, 5.0],
            "model_sample_0": [1.0, 1.8, 3.0, 3.9, 5.0],
            "model_sample_1": [1.2, 2.0, 3.4, 4.1, 5.0],
        }
    )


def test_metrics_enforce_completeness_and_report_methods():
    metrics = compute_metrics(_predictions(), minimum_completeness=0.8)
    model = metrics[metrics.method == "ConvNP"].iloc[0]
    assert model.valid_metric
    assert model.n_valid == 4
    assert np.isfinite(model.rmse)


def test_confidence_coverage_prefers_posterior_samples():
    coverage = compute_confidence_coverage(
        _predictions(), confidence_levels=[0.8], minimum_completeness=0.8
    )
    assert coverage.iloc[0].interval_method == "posterior_samples"
    assert np.isfinite(coverage.iloc[0].actual_coverage)


def test_completeness_excludes_sites_without_any_pollutant_truth():
    frame = _predictions()
    extra = frame.copy()
    extra["lat"] = 9.0
    extra["lon"] = 9.0
    extra["truth"] = np.nan
    combined = pd.concat([frame, extra], ignore_index=True)
    metrics = compute_metrics(combined, minimum_completeness=0.8)
    model = metrics[metrics.method == "ConvNP"].iloc[0]
    assert model.n_total == 5
    assert model.n_valid == 4
    assert model.valid_metric


def test_prediction_discovery_loads_root_and_fold_files(tmp_path):
    frame = _predictions()
    frame.to_csv(tmp_path / "predictions.csv", index=False)
    fold = tmp_path / "predictions_fold_spatial_2_0"
    fold.mkdir()
    frame.to_csv(fold / "predictions.csv", index=False)
    loaded = load_prediction_files(tmp_path)
    assert set(loaded.fold) == {"unsplit", "spatial_2_0"}
    assert len(loaded) == 10
