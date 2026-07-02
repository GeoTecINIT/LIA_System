from __future__ import annotations

import pytest

from lia_system.shared.history_provider import (
    HttpSensorHistoryProvider,
    normalize_base_url,
    normalize_history_payload,
    normalize_path_template,
)


def test_http_provider_normalizes_valid_payload(monkeypatch) -> None:
    calls = []

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return [
                {"timestamp": "2026-06-01 10:00:00", "temperature": 18.5},
                {"timestamp": "2026-06-01 10:10:00", "temperature": "19.25"},
            ]

    def fake_get(url, params, timeout):
        calls.append((url, params, timeout))
        return Response()

    monkeypatch.setattr("lia_system.shared.history_provider.requests.get", fake_get)

    provider = HttpSensorHistoryProvider("localhost:8989/", "/sensors/{sensor_id}/aligned")
    readings = provider.load_recent_readings("c01m038e01")

    assert calls[0][0] == "http://localhost:8989/sensors/c01m038e01/aligned"
    assert calls[0][2] == 30
    assert set(calls[0][1]) == {"start_date", "end_date"}
    assert [reading.timestamp for reading in readings] == [
        "2026-06-01 10:00:00",
        "2026-06-01 10:10:00",
    ]
    assert [reading.value for reading in readings] == [18.5, 19.25]


def test_normalize_history_payload_skips_rows_missing_timestamp_or_value() -> None:
    readings = normalize_history_payload(
        [
            {"timestamp": "2026-06-01 10:00:00", "value": 12.0},
            {"timestamp": "2026-06-01 10:10:00"},
            {"value": 14.0},
            "not-a-row",
        ],
        value_field="value",
    )

    assert len(readings) == 1
    assert readings[0].timestamp == "2026-06-01 10:00:00"
    assert readings[0].value == 12.0


def test_normalize_history_payload_rejects_non_list_payload() -> None:
    with pytest.raises(ValueError, match="JSON list"):
        normalize_history_payload({"timestamp": "2026-06-01", "temperature": 18.0})


def test_normalize_base_url_adds_scheme_and_removes_trailing_slash() -> None:
    assert normalize_base_url("localhost:8989/") == "http://localhost:8989"
    assert normalize_base_url("https://example.test/") == "https://example.test"


def test_http_provider_uses_configurable_path_template(monkeypatch) -> None:
    calls = []

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return []

    def fake_get(url, params, timeout):
        calls.append(url)
        return Response()

    monkeypatch.setattr("lia_system.shared.history_provider.requests.get", fake_get)

    provider = HttpSensorHistoryProvider(
        "https://history.example",
        path_template="api/devices/{sensor_id}/measurements",
    )
    provider.load_recent_readings("sensor-abc")

    assert calls == ["https://history.example/api/devices/sensor-abc/measurements"]


def test_normalize_path_template_adds_leading_slash() -> None:
    assert normalize_path_template("api/{sensor_id}") == "/api/{sensor_id}"
    assert normalize_path_template("/api/{sensor_id}") == "/api/{sensor_id}"
