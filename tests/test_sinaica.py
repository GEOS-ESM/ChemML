"""SINAICA stream alignment and bounded acquisition regressions."""

import json

import pandas as pd
import pytest

from aqdatafusion.contracts import DataRequest, DatasetBundle
from aqdatafusion.data_acquisition.sinaica import RAW_COLUMNS, SinaicaDataSource
from aqdatafusion.preprocessing.sinaica import SinaicaPreprocessor
from aqdatafusion.data_management.registry import default_source_registry

CONFIG = {
    "region": {
        "ground_monitoring": {"provider": "SINAICA"},
        "bounds": {"latitude": [19, 20], "longitude": [-100, -98]},
    },
    "input_data": {
        "datasets": {
            "ground_monitors": {
                "sinaica": {
                    "request_pause_seconds": 0,
                    "timestamp_rules": {
                        "119": {
                            "crude_midpoint_minutes": 330,
                            "validated_gas_midpoint_minutes": 390,
                            "validated_particle_midpoint_minutes": 450,
                        }
                    },
                }
            }
        }
    },
}


def row(stream="crude", pollutant="O3", hour=4, value=0.039, date="2025-12-01"):
    return dict(
        site_id="242",
        lat=19.27,
        lon=-99.20,
        network_id="119",
        pollutant=pollutant,
        stream=stream,
        fecha=date,
        hora=hour,
        valor=value,
        val=1,
        bandO="",
    )


def process(rows, interval=None):
    return SinaicaPreprocessor().preprocess(
        DatasetBundle(
            "ground_monitors",
            pd.DataFrame(rows, columns=RAW_COLUMNS),
            {"request_interval": interval} if interval else {},
        ),
        CONFIG,
    )


@pytest.mark.parametrize(
    "stream,pollutant,hour,expected",
    [
        ("crude", "O3", 4, "2025-12-01T09:30Z"),
        ("validated", "O3", 7, "2025-12-01T13:30Z"),
        ("validated", "PM2.5", 0, "2025-12-01T07:30Z"),
        ("validated", "PM10", 23, "2025-12-02T06:30Z"),
    ],
)
def test_midpoints_match_openaq_examples(stream, pollutant, hour, expected):
    result = process([row(stream, pollutant, hour)])
    assert result.data.time.iloc[0] == pd.Timestamp(expected)


def test_reconciliation_after_midnight_alignment_and_qc():
    records = [
        row("validated", hour=23, value=0.029),
        row("crude", hour=0, value=0.050, date="2025-12-02"),
        row("validated", "PM2.5", 22, None),
        row("crude", "PM2.5", 0, 20, "2025-12-02"),
    ]
    result = process(records)
    assert len(result.data) == 1
    assert result.data.time.iloc[0] == pd.Timestamp("2025-12-02T05:30Z")
    assert result.data.O3.iloc[0] == 29
    assert result.data["PM2.5"].iloc[0] == 20
    assert result.metadata["selected_stream_counts"] == {"validated": 1, "crude": 1}


def test_half_open_interval_empty_and_conflicting_stream_values():
    result = process(
        [row(hour=4), row(hour=5)],
        {"start": "2025-12-01T09:30Z", "end": "2025-12-01T10:30Z"},
    )
    assert len(result.data) == 1
    assert process([]).data.empty
    with pytest.raises(ValueError, match="Conflicting"):
        process([row(), row(value=0.05)])
    bad = row()
    bad["network_id"] = "65"
    with pytest.raises(ValueError, match="timestamp rule"):
        process([bad])


def test_numeric_qc_falls_back_to_crude_without_interpreting_unknown_flags():
    bad = row("validated", hour=3, value=-1)
    bad["bandO"] = "unknown"
    result = process([bad, row(hour=4)])
    assert result.data.O3.iloc[0] == 39
    assert result.metadata["warnings"][0]["kind"] == "unmapped_quality_flags"


class Response:
    def __init__(self, payload):
        self.text = json.dumps(payload)
        self.content = self.text.encode()

    def raise_for_status(self):
        pass


class Session:
    def __init__(self):
        self.calls = []

    def get(self, url, **kwargs):
        response = Response(None)
        fields = [
            "state",
            "network",
            "city",
            "242",
            "Ajusco",
            "AJM",
            "Mixta",
            "2014",
            "Activo",
            "NO",
            "19.27,-99.20",
        ] + ["SI"] * 12
        response.content = (
            "<table><tr>" + "".join(f"<td>{v}</td>" for v in fields) + "</tr></table>"
        ).encode("latin-1")
        return response

    def post(self, url, *, data, timeout):
        self.calls.append(data)
        if data["metodo"] == "infoEstacion":
            return Response({"id": 242, "redId": 119})
        if data["metodo"] == "getParamsPorEstAjax":
            return Response([{"id": "O3"}, {"id": "TMP"}])
        if data["metodo"] == "getFechasLimiteEstacionAjax":
            return Response(["2020-01-01", "2026-12-11"])
        return Response(
            [{"fecha": "2025-12-01", "hora": 4, "valor": 0.039, "val": 1, "bandO": ""}]
        )


def test_acquire_selects_stream_flag_and_pads_source_dates():
    session = Session()
    bundle = SinaicaDataSource(session=session).acquire(
        DataRequest(
            "ground_monitors",
            "MEX",
            ["O3"],
            pd.Timestamp("2025-12-01T00:00Z"),
            pd.Timestamp("2025-12-02T00:00Z"),
        ),
        CONFIG,
    )
    assert len(bundle.data) == 2
    calls = [c for c in session.calls if c["metodo"] == "getDatos"]
    assert {c["soloValidados"] for c in calls} == {0, 1}
    assert all(c["fechaInit"] == "2025-11-30" for c in calls)
    assert all(c["fechaFin"] == "2025-12-01" for c in calls)
    assert not bundle.errors
    registration = default_source_registry(CONFIG).get("ground_monitors")
    assert isinstance(registration.create_preprocessor(), SinaicaPreprocessor)
