"""Regression tests for posterior samples in forecast grid application."""

from __future__ import annotations

import numpy as np
import pytest

from aqdatafusion.orchestration import model_forecasting as forecasting


class _FakeSampler:
    """Stand-in for DeepSensor's ``model.sample``: Gaussian draws over targets."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = mean
        self.std = std

    def sample(self, task, n_samples=1, *args, **kwargs):
        # DeepSensor draws through torch (via lab), so the fake must too; this
        # makes the reproducibility test sensitive to torch seeding.
        import torch

        draws = torch.randn((n_samples,) + self.mean.shape, dtype=torch.float64).numpy()
        return self.mean + self.std * draws


class _FakeRunner:
    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.model = _FakeSampler(mean, std)


def test_draw_grid_samples_returns_requested_shape() -> None:
    mean = np.zeros((2, 5))
    std = np.ones((2, 5))
    samples = forecasting._draw_grid_samples(_FakeRunner(mean, std), task=None, n_samples=4, seed=0)
    assert samples.shape == (4, 2, 5)


def test_draw_grid_samples_is_reproducible_for_same_seed() -> None:
    runner = _FakeRunner(np.zeros((3, 10)), np.ones((3, 10)))
    first = forecasting._draw_grid_samples(runner, task=None, n_samples=6, seed=11)
    second = forecasting._draw_grid_samples(runner, task=None, n_samples=6, seed=11)
    other = forecasting._draw_grid_samples(runner, task=None, n_samples=6, seed=12)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_draw_grid_samples_returns_empty_without_calling_model() -> None:
    class _NoSampling:
        def sample(self, *args, **kwargs):
            raise AssertionError("model must not be sampled when no samples are requested")

    runner = type("Runner", (), {"model": _NoSampling()})()
    samples = forecasting._draw_grid_samples(runner, task=None, n_samples=0, seed=0)
    assert samples.size == 0


def test_sample_statistics_converge_to_model_mean_and_std() -> None:
    mean = np.array([[1.0, -2.0, 0.5]])
    std = np.array([[0.8, 0.8, 0.8]])
    runner = _FakeRunner(mean, std)
    samples = forecasting._draw_grid_samples(runner, task=None, n_samples=20000, seed=3)
    assert samples.shape == (20000, 1, 3)
    np.testing.assert_allclose(samples.mean(axis=0), mean, atol=0.03)
    np.testing.assert_allclose(samples.std(axis=0, ddof=1), std, atol=0.03)


def _identity(target_id, values, add_offset=True):
    return np.asarray(values, dtype=float)


def test_grid_fields_writes_sample_variables_on_lat_lon_grid() -> None:
    latitude = np.array([10.0, 11.0])
    longitude = np.array([20.0, 21.0, 22.0])
    n_points = latitude.size * longitude.size
    target_ids = ["ground_monitors_PM2.5"]
    raw_mean = np.arange(n_points, dtype=float).reshape(1, n_points)
    raw_std = np.ones((1, n_points))
    raw_samples = np.stack([raw_mean + 100.0, raw_mean + 200.0])

    fields = forecasting._grid_fields(
        target_ids, raw_mean, raw_std, raw_samples, _identity, latitude, longitude
    )

    assert set(fields) == {"PM2.5_mean", "PM2.5_std", "PM2.5_sample_0", "PM2.5_sample_1"}
    for name, field in fields.items():
        assert field.dims == ("lat", "lon")
        assert field.shape == (2, 3)
        np.testing.assert_array_equal(field["lat"].values, latitude)
    np.testing.assert_array_equal(fields["PM2.5_mean"].values, raw_mean.reshape(2, 3))
    np.testing.assert_array_equal(fields["PM2.5_sample_1"].values, (raw_mean + 200.0).reshape(2, 3))


def test_grid_fields_omits_sample_variables_when_not_requested() -> None:
    latitude = np.array([0.0, 1.0])
    longitude = np.array([0.0, 1.0])
    raw = np.zeros((1, 4))
    fields = forecasting._grid_fields(
        ["ground_monitors_NO2"], raw, raw, np.empty((0,)), _identity, latitude, longitude
    )
    assert set(fields) == {"NO2_mean", "NO2_std"}


def test_grid_fields_does_not_apply_offset_to_std() -> None:
    latitude = np.array([0.0])
    longitude = np.array([0.0, 1.0])
    raw_mean = np.array([[1.0, 2.0]])
    raw_std = np.array([[0.5, 0.5]])
    offsets: dict[str, bool] = {}

    def recording_unnormalise(target_id, values, add_offset=True):
        offsets.setdefault("mean" if np.array_equal(values, raw_mean[0]) else "std", add_offset)
        return np.asarray(values, dtype=float)

    forecasting._grid_fields(
        ["ground_monitors_O3"], raw_mean, raw_std, np.empty((0,)),
        recording_unnormalise, latitude, longitude,
    )
    assert offsets == {"mean": True, "std": False}


@pytest.mark.parametrize("n_samples", [0, 1, 3])
def test_grid_fields_sample_count_matches_request(n_samples: int) -> None:
    latitude = np.array([0.0, 1.0])
    longitude = np.array([0.0, 1.0])
    raw = np.zeros((1, 4))
    samples = np.zeros((n_samples, 1, 4))
    fields = forecasting._grid_fields(
        ["ground_monitors_PM2.5"], raw, raw, samples, _identity, latitude, longitude
    )
    sample_names = [name for name in fields if "_sample_" in name]
    assert len(sample_names) == n_samples
