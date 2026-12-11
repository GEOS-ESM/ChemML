"""Public SINAICA automatic-monitor acquisition with live station discovery."""

from __future__ import annotations

from datetime import timedelta
from html.parser import HTMLParser
import json
import logging
import time
from typing import Any, Mapping, Optional

import pandas as pd
import requests

from aqdatafusion.contracts import DataRequest, DatasetBundle
from aqdatafusion.data_acquisition.base import AcquisitionError

SINAICA_URL = "https://sinaica.inecc.gob.mx"
POLLUTANTS = ("PM2.5", "PM10", "NO2", "O3", "SO2", "CO")
RAW_COLUMNS = [
    "site_id",
    "lat",
    "lon",
    "network_id",
    "pollutant",
    "stream",
    "fecha",
    "hora",
    "valor",
    "val",
    "bandO",
]


class _StationTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag == "td":
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        if tag == "tr" and len(self.row) >= 23:
            self.rows.append(self.row)


def dataset_settings(configuration: Mapping[str, Any]) -> Mapping[str, Any]:
    return (
        configuration.get("input_data", {})
        .get("datasets", {})
        .get("ground_monitors", {})
    )


class SinaicaDataSource:
    """Return both measurement streams; preprocessing aligns their UTC intervals."""

    source_key = "ground_monitors"

    def __init__(
        self,
        *,
        session: Optional[requests.Session] = None,
        logger: Optional[logging.Logger] = None,
        timeout: float = 60,
        max_retries: int = 3,
        request_pause: float = 0.65,
    ):
        self.session = session or requests.Session()
        self.logger = logger or logging.getLogger("aqdatafusion.sinaica")
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.request_pause = max(0, request_pause)
        self._last_request = None

    def _request(self, path, fields=None):
        for attempt in range(self.max_retries):
            try:
                if self._last_request is not None:
                    time.sleep(
                        max(
                            0,
                            self.request_pause
                            - (time.monotonic() - self._last_request),
                        )
                    )
                self._last_request = time.monotonic()
                if fields is None:
                    response = self.session.get(
                        SINAICA_URL + path, timeout=self.timeout
                    )
                else:
                    response = self.session.post(
                        SINAICA_URL + path, data=fields, timeout=self.timeout
                    )
                response.raise_for_status()
                if fields is None:
                    return response.content.decode("latin-1")
                text = response.text.strip()
                if text.startswith("<pre>") and text.endswith("</pre>"):
                    text = text[5:-6]
                payload = json.loads(text)
                if isinstance(payload, dict) and "error" in payload:
                    raise ValueError(str(payload["error"]))
                return payload
            except (requests.RequestException, ValueError) as error:
                if attempt + 1 == self.max_retries:
                    raise AcquisitionError(
                        f"SINAICA request failed: {error}",
                        kind="api_request",
                        retryable=isinstance(error, requests.RequestException),
                        details={"path": path, "fields": fields},
                    ) from error
                time.sleep(2**attempt)

    def _json(self, **fields):
        return self._request("/lib/libd/cnxn.php", fields)

    def acquire(
        self, request: DataRequest, configuration: Mapping[str, Any]
    ) -> DatasetBundle:
        if request.start_time is None or request.end_time is None:
            raise ValueError("SINAICA requires start_time and end_time")
        start, end = (
            pd.to_datetime(value, utc=True)
            for value in (request.start_time, request.end_time)
        )
        if pd.isna(start) or pd.isna(end) or end <= start:
            raise ValueError("SINAICA requires a valid increasing UTC interval")
        settings = dataset_settings(configuration)
        rules = settings.get("sinaica", {}).get("timestamp_rules", {})
        if not rules:
            raise ValueError("SINAICA requires explicit OpenAQ-aligned timestamp_rules")
        self.request_pause = float(
            settings.get("sinaica", {}).get("request_pause_seconds", self.request_pause)
        )
        if self.request_pause < 0:
            raise ValueError("SINAICA request pause must be nonnegative")
        offsets = [
            float(rule[field])
            for rule in rules.values()
            for field in (
                "crude_midpoint_minutes",
                "validated_gas_midpoint_minutes",
                "validated_particle_midpoint_minutes",
            )
        ]
        if not all(pd.notna(value) and abs(value) < 24 * 60 for value in offsets):
            raise ValueError(
                "SINAICA timestamp offsets must be finite and less than a day"
            )
        first_date = (start - pd.Timedelta(minutes=max(offsets))).date()
        last_date = (end - pd.Timedelta(minutes=min(offsets))).date()
        bounds = configuration["region"]["bounds"]
        requested = set(request.variables).intersection(POLLUTANTS)
        if not requested:
            requested = set(POLLUTANTS)
        parser = _StationTable()
        parser.feed(self._request("/archivoEstaciones.php"))
        if not parser.rows:
            raise AcquisitionError(
                "SINAICA station export has no recognized rows", kind="invalid_response"
            )
        records, issues = [], []
        selected = 0

        def report(error):
            issues.append(error.issue)
            self.logger.warning("%s", error)

        for row in parser.rows:
            try:
                site = str(int(row[3]))
                lat, lon = map(float, row[10].split(","))
            except (ValueError, TypeError):
                report(
                    AcquisitionError(
                        f"Malformed SINAICA station: {row[3:5]}",
                        kind="invalid_response",
                    )
                )
                continue
            if row[6] not in {"Autom\u00e1tica", "Mixta"}:
                continue
            if not (
                bounds["latitude"][0] <= lat <= bounds["latitude"][1]
                and bounds["longitude"][0] <= lon <= bounds["longitude"][1]
            ):
                continue
            try:
                info = self._json(metodo="infoEstacion", estacionId=site, json="true")
                if not isinstance(info, dict) or str(info.get("id")) != site:
                    raise AcquisitionError(
                        f"Invalid SINAICA station metadata for {site}",
                        kind="invalid_response",
                    )
                network = str(info["redId"])
                if network not in rules:
                    raise AcquisitionError(
                        f"SINAICA station {site}: no timestamp rule for network {network}",
                        kind="unresolved_timestamp",
                    )
                selected += 1
                for stream, kind in (("validated", "V"), ("crude", "C")):
                    dates = self._json(
                        metodo="getFechasLimiteEstacionAjax", id=site, tipoDatos=kind
                    )
                    if not isinstance(dates, list) or len(dates) != 2:
                        raise AcquisitionError(
                            f"Invalid SINAICA availability for {site}",
                            kind="invalid_response",
                        )
                    if dates[0] is None or dates[0] is False:
                        continue
                    available_start = max(first_date, pd.Timestamp(dates[0]).date())
                    available_end = (
                        min(last_date, pd.Timestamp(dates[1]).date())
                        if dates[1]
                        else last_date
                    )
                    if available_end < available_start:
                        continue
                    params = self._json(
                        metodo="getParamsPorEstAjax", estId=site, tipoDatos=kind
                    )
                    if not isinstance(params, list) or any(
                        not isinstance(p, dict) or "id" not in p for p in params
                    ):
                        raise AcquisitionError(
                            f"Invalid SINAICA parameters for {site}",
                            kind="invalid_response",
                        )
                    for pollutant in sorted(
                        requested.intersection(p["id"] for p in params)
                    ):
                        cursor = available_start
                        while cursor <= available_end:
                            chunk_end = min(cursor + timedelta(days=13), available_end)
                            try:
                                data = self._json(
                                    metodo="getDatos",
                                    estacionesId=site,
                                    paramId=pollutant,
                                    fechaInit=str(cursor),
                                    fechaFin=str(chunk_end),
                                    nivel=1000,
                                    campos=2,
                                    limit=1,
                                    inc=1,
                                    soloValidados=int(stream == "validated"),
                                )
                                if not isinstance(data, list) or any(
                                    not isinstance(d, dict)
                                    or not {"fecha", "hora", "valor"} <= d.keys()
                                    for d in data
                                ):
                                    raise AcquisitionError(
                                        f"Invalid SINAICA observations for {site}/{pollutant}",
                                        kind="invalid_response",
                                    )
                                records.extend(
                                    {
                                        **d,
                                        "site_id": site,
                                        "lat": lat,
                                        "lon": lon,
                                        "network_id": network,
                                        "pollutant": pollutant,
                                        "stream": stream,
                                    }
                                    for d in data
                                )
                            except AcquisitionError as error:
                                report(error)
                            cursor = chunk_end + timedelta(days=1)
            except (KeyError, TypeError, ValueError) as error:
                report(
                    AcquisitionError(
                        f"Invalid SINAICA metadata for {site}: {error}",
                        kind="invalid_response",
                    )
                )
            except AcquisitionError as error:
                report(error)
        metadata = {
            "provider": "SINAICA",
            "station_count": selected,
            "raw_record_count": len(records),
            "request_interval": {"start": start.isoformat(), "end": end.isoformat()},
            "timestamp_reference": "OpenAQ",
            "timestamp_rules": rules,
        }
        return DatasetBundle(
            self.source_key,
            pd.DataFrame(records, columns=RAW_COLUMNS),
            metadata,
            issues,
        )
