"""OpenAQ-aligned SINAICA timestamps and validated-first normalization."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from aqdatafusion.contracts import DatasetBundle
from aqdatafusion.data_acquisition.sinaica import (
    POLLUTANTS,
    RAW_COLUMNS,
    dataset_settings,
)


class SinaicaPreprocessor:
    source_key = "ground_monitors"

    def preprocess(
        self, dataset: DatasetBundle, configuration: Mapping[str, Any]
    ) -> DatasetBundle:
        if not isinstance(dataset.data, pd.DataFrame):
            raise TypeError("SINAICA preprocessing requires a DataFrame")
        missing = set(RAW_COLUMNS).difference(dataset.data.columns)
        if missing:
            raise ValueError(f"SINAICA output missing columns: {sorted(missing)}")
        settings = dataset_settings(configuration)
        rules = settings.get("sinaica", {}).get("timestamp_rules", {})
        bounds = settings.get("quality_control", {}).get("bounds", {})
        data = dataset.data.copy()
        data["site_id"] = data.site_id.astype("string")
        data["network_id"] = data.network_id.astype(str)
        if (
            not data.pollutant.isin(POLLUTANTS).all()
            or not data.stream.isin(["crude", "validated"]).all()
        ):
            raise ValueError("Unsupported SINAICA pollutant or stream")
        hours = pd.to_numeric(data.hora, errors="raise")
        if not ((hours >= 0) & (hours <= 23) & (hours % 1 == 0)).all():
            raise ValueError("SINAICA source hours must be integers from 0 to 23")
        label = pd.to_datetime(
            data.fecha, format="%Y-%m-%d", utc=True, errors="raise"
        ) + pd.to_timedelta(hours, unit="h")
        offsets = []
        for row in data.itertuples():
            if row.network_id not in rules:
                raise ValueError(
                    f"No SINAICA timestamp rule for network {row.network_id}"
                )
            field = (
                "crude_midpoint_minutes"
                if row.stream == "crude"
                else (
                    "validated_particle_midpoint_minutes"
                    if row.pollutant.startswith("PM")
                    else "validated_gas_midpoint_minutes"
                )
            )
            offsets.append(float(rules[row.network_id][field]))
        if not np.isfinite(offsets).all():
            raise ValueError("SINAICA timestamp offsets must be finite")
        data["time"] = label + pd.to_timedelta(offsets, unit="m")
        interval = dataset.metadata.get("request_interval")
        if interval:
            data = data[
                (data.time >= pd.Timestamp(interval["start"]))
                & (data.time < pd.Timestamp(interval["end"]))
            ].copy()
        values = pd.to_numeric(data.valor, errors="coerce")
        values = values.where(data.pollutant.str.startswith("PM"), values * 1000)
        invalid = ~np.isfinite(values) | (values < 0)
        for pollutant in POLLUTANTS:
            limits = bounds.get(pollutant, [0, None])
            selected = data.pollutant == pollutant
            if limits[0] is not None:
                invalid |= selected & (values < limits[0])
            if len(limits) > 1 and limits[1] is not None:
                invalid |= selected & (values > limits[1])
        data["value"] = values.mask(invalid)
        identity = ["site_id", "lat", "lon", "time", "pollutant"]
        conflicts = (
            data.dropna(subset=["value"]).groupby(identity + ["stream"]).value.nunique()
        )
        if (conflicts > 1).any():
            raise ValueError(
                "Conflicting SINAICA values within the same station/hour/stream"
            )
        usable = data.dropna(subset=["value"]).copy()
        usable["priority"] = usable.stream.map({"validated": 0, "crude": 1})
        chosen = usable.sort_values("priority").drop_duplicates(identity)
        base = ["site_id", "lat", "lon", "time"]
        if chosen.empty:
            wide = pd.DataFrame(columns=base + list(POLLUTANTS))
        else:
            wide = chosen.pivot(
                index=base, columns="pollutant", values="value"
            ).reset_index()
            wide.columns.name = None
            wide = (
                wide.reindex(columns=base + list(POLLUTANTS))
                .sort_values(["site_id", "time"])
                .reset_index(drop=True)
            )
        flags = data.groupby(["stream", "val", "bandO"], dropna=False).size()
        metadata = {
            **dataset.metadata,
            "preprocessed": True,
            "timestamps_utc": True,
            "site_column": "site_id",
            "timestamp_reference": "OpenAQ",
            "timestamp_rules": rules,
            "timestamp_convention": "center",
            "canonical_units": {
                p: "ug/m3" if p.startswith("PM") else "ppb" for p in POLLUTANTS
            },
            "selected_stream_counts": chosen.stream.value_counts().to_dict(),
            "invalid_value_count": int(invalid.sum()),
            "source_flag_counts": [
                {
                    "stream": str(key[0]),
                    "val": str(key[1]),
                    "bandO": str(key[2]),
                    "count": int(count),
                }
                for key, count in flags.items()
            ],
            "warnings": [
                {
                    "kind": "unmapped_quality_flags",
                    "message": "SINAICA flags retained in metadata counts; numeric QC used. Missing or QC-rejected validated readings may be filled from crude data.",
                }
            ],
        }
        return DatasetBundle(self.source_key, wide, metadata, list(dataset.errors))
