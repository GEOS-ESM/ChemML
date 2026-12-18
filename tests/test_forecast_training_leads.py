import pandas as pd

from aqdatafusion.orchestration import forecast_training


def test_run_forecast_training_passes_requested_leads_to_loader_builder(monkeypatch) -> None:
    requested = []

    def fake_conditioning(*args, **kwargs):
        return type("Conditioned", (), {"metadata": {}, "processor": None})()

    def fake_builder(conditioned, configuration, *, lead_times_hours=None, **kwargs):
        requested.append(lead_times_hours)
        return {}

    monkeypatch.setattr(forecast_training, "run_conditioning", fake_conditioning)
    monkeypatch.setattr(forecast_training, "build_forecast_task_loaders", fake_builder)

    configuration = {"aqdatafusion": {"forecast": {"lead_times_hours": [1], "n_latest": -3}}}
    try:
        forecast_training.run_forecast_training(
            configuration,
            "2026-12-02T00:00:00Z",
            "2026-12-03T00:00:00Z",
            training_options={"lead_times_hours": [1, 6, 40]},
        )
    except (ValueError, KeyError, AttributeError, TypeError):
        pass

    assert requested == [[1, 6, 40]]
