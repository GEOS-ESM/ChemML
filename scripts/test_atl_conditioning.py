"""Run a short end-to-end ATL Phase 3 conditioning test."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import xarray as xr


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from aqdatafusion.config_management.configuration import load_configuration  # noqa: E402
from aqdatafusion.data_conditioning import run_conditioning  # noqa: E402
from aqdatafusion.data_management import DatabaseManager  # noqa: E402


SOURCE_KEYS = [
    "ground_monitors",
    "GEOS-CF",
    "TROPOMI",
    "VIIRS",
    "PACE",
    "TEMPO_NO2",
    "TEMPO_O3",
    "land_cover",
    "GOES-ABI",
]
START_TIME = "2026-09-30T12:00:00Z"
END_TIME = "2026-10-01T12:00:00Z"
SPLIT_TIME = "2026-10-01T00:00:00Z"


def _summary(source_key: str, data: object) -> None:
    if isinstance(data, xr.Dataset):
        time = pd.DatetimeIndex(pd.to_datetime(data.time.values, utc=True))
        variables = list(data.data_vars)
        finite = {}
        for name in variables:
            count = data[name].notnull().sum()
            if hasattr(count.data, "compute"):
                count = count.compute()
            finite[name] = int(count.item())
        print(
            f"{source_key:16} xarray  time={len(time):2d} "
            f"range={time.min().isoformat()}..{time.max().isoformat()} "
            f"sizes={dict(data.sizes)}"
        )
        print(f"{'':16} variables={variables}")
        print(f"{'':16} non-NaN counts={finite}")
    elif isinstance(data, pd.DataFrame):
        if "time" in data.columns:
            time_values = data["time"]
        elif "time" in data.index.names:
            time_values = data.index.get_level_values("time")
        else:
            time_values = pd.DatetimeIndex([])
        time = pd.DatetimeIndex(pd.to_datetime(time_values, utc=True))
        values = [column for column in data.columns if column not in {"time", "site_id", "lat", "lon"}]
        finite = {name: int(data[name].notna().sum()) for name in values}
        time_range = (
            f"{time.min().isoformat()}..{time.max().isoformat()}" if len(time) else "none"
        )
        print(
            f"{source_key:16} pandas  rows={len(data):5d} "
            f"sites={data['site_id'].nunique() if 'site_id' in data else '-':>3} "
            f"time={time_range}"
        )
        print(f"{'':16} variables={values}")
        print(f"{'':16} non-NaN counts={finite}")
    else:
        print(f"{source_key:16} {type(data).__name__}")


def main() -> None:
    configuration = load_configuration(REPOSITORY_ROOT / "config/testing_config.yaml")
    configuration["filepaths"]["working"]["models_directory"] = tempfile.mkdtemp(
        prefix="chemml_atl_processor_"
    )
    manager = DatabaseManager(configuration)
    result = run_conditioning(
        configuration,
        SOURCE_KEYS,
        manager=manager,
        start_time=START_TIME,
        end_time=END_TIME,
        temporal_split_time=SPLIT_TIME,
        temporal_split=True,
        train_before_split=True,
        force_fit=True,
    )

    print("DeepSensor normalization: completed.")
    print(f"Conditioning interval: {START_TIME} <= time < {END_TIME}")
    print(f"Training/testing split: {SPLIT_TIME}")
    print("\nRaw training data:")
    for source_key, data in result.raw_training.items():
        _summary(source_key, data)
    print("\nRaw testing data:")
    for source_key, data in result.raw_testing.items():
        _summary(source_key, data)
    print("\nNormalized training data:")
    for source_key, data in result.training.items():
        _summary(source_key, data)
    print("\nMetadata:")
    print({key: value for key, value in result.metadata.items() if key != "reference_times"})


if __name__ == "__main__":
    main()
