#!/usr/bin/env python
"""Run retrospective ChemML conditioning and print an in-memory summary."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import xarray as xr

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from aqdatafusion.data_conditioning import TrainingTestingData  # noqa: E402
from aqdatafusion.data_conditioning.entrypoint import run_conditioning  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--source-keys", nargs="+", default=None)
    parser.add_argument("--start-time")
    parser.add_argument("--end-time")
    parser.add_argument("--reference-time")
    parser.add_argument("--lookback")
    parser.add_argument("--lookahead")
    parser.add_argument("--target-frequency", default="1h")
    parser.add_argument("--mode", choices=("retrospective", "forecasting"), default="retrospective")
    parser.add_argument("--temporal-split-time")
    parser.add_argument("--temporal-split", action="store_true")
    parser.add_argument("--train-after-split", action="store_true")
    parser.add_argument("--temporal-folds", type=int)
    parser.add_argument("--temporal-fold", type=int)
    parser.add_argument("--spatial-folds", type=int)
    parser.add_argument("--spatial-fold", type=int)
    parser.add_argument("--spatial-training-sites")
    parser.add_argument("--force-fit", action="store_true")
    parser.add_argument("--require-credentials", action="store_true")
    return parser


def _summary(label: str, data: object) -> None:
    if isinstance(data, xr.Dataset):
        print(f"{label}: xarray sizes={dict(data.sizes)} variables={list(data.data_vars)}")
    elif isinstance(data, pd.DataFrame):
        print(f"{label}: pandas shape={data.shape} index={list(data.index.names)}")
    else:
        print(f"{label}: {type(data).__name__}")


def _print_summary(result: TrainingTestingData) -> None:
    print("Conditioned data remain in memory; no conditioned dataset files were written.")
    for partition_name, partition in (
        ("raw_training", result.raw_training),
        ("raw_testing", result.raw_testing),
        ("training", result.training),
        ("testing", result.testing),
    ):
        print(f"\n{partition_name}:")
        for source_key, data in partition.items():
            _summary(source_key, data)
    print(f"\nmetadata: {result.metadata}")


def main() -> None:
    args = _parser().parse_args()
    result = run_conditioning(
        args.config,
        args.source_keys,
        require_credentials=args.require_credentials,
        start_time=args.start_time,
        end_time=args.end_time,
        reference_time=args.reference_time,
        lookback=args.lookback,
        lookahead=args.lookahead,
        target_frequency=args.target_frequency,
        mode=args.mode,
        temporal_split_time=args.temporal_split_time,
        temporal_split=args.temporal_split,
        train_before_split=not args.train_after_split,
        temporal_folds=args.temporal_folds,
        temporal_fold=args.temporal_fold,
        spatial_folds=args.spatial_folds,
        spatial_fold=args.spatial_fold,
        spatial_training_sites=args.spatial_training_sites,
        force_fit=args.force_fit,
    )
    _print_summary(result)


if __name__ == "__main__":
    main()
