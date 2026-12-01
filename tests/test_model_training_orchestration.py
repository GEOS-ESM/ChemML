from pathlib import Path

import pytest

from aqdatafusion.orchestration.model_training import _cv_options, _model_directory


def test_cv_strategy_translates_explicit_temporal_and_spatial_folds():
    options = _cv_options(
        {
            "temporal": {
                "type": "explicit_split",
                "split_time": "2026-10-01T00:00:00Z",
                "train_before": True,
            },
            "spatial": {"type": "kfold", "folds": 4, "fold": 0},
        }
    )

    assert options == {
        "temporal_split": True,
        "temporal_split_time": "2026-10-01T00:00:00Z",
        "train_before_split": True,
        "spatial_folds": 4,
        "spatial_fold": 0,
    }


def test_empty_cv_strategy_leaves_both_partitions_unsplit():
    assert _cv_options(None) == {}
    assert _cv_options({}) == {}


def test_cv_strategy_rejects_missing_or_invalid_fold():
    with pytest.raises(ValueError, match="split_time"):
        _cv_options({"temporal": {"type": "explicit_split"}})
    with pytest.raises(ValueError, match="fold must be less"):
        _cv_options({"spatial": {"type": "kfold", "folds": 2, "fold": 2}})


def test_model_directory_is_fold_specific():
    configuration = {"filepaths": {"working": {"models_directory": "/tmp/models"}}}
    assert _model_directory(configuration, None) == Path("/tmp/models/convnp")
    assert _model_directory(configuration, "spatial_4_0") == Path(
        "/tmp/models/convnp_fold_spatial_4_0"
    )
