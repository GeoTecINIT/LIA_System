"""Tests for the optional HTTP sensor-history provider.

``requests.get`` is monkeypatched throughout, so the suite never performs network
I/O. The tests pin the two things an integrator depends on: the exact URL and
query parameters sent to their API, and how tolerantly the response is parsed.
"""
from __future__ import annotations

import pytest

from lia_system.shared.history_provider import (
    HttpSensorHistoryProvider,
    normalize_base_url,
    normalize_history_payload,
    normalize_path_template,
)


def test_http_provider_normalizes_valid_payload(monkeypatch) -> None:
    """A bare host is scheme-qualified and numeric strings are coerced to float.

    The request assertions pin the integration contract: the URL built from a
    scheme-less base URL, the 30-second default timeout, and the ``start_date`` /
    ``end_date`` window parameters. The response mixes a float and a numeric
    string because real APIs return both.
    """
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
    """Malformed rows are skipped, not fatal.

    One bad row in an upstream feed should cost one reading rather than the whole
    history fetch, so a missing value, a missing timestamp and a non-object entry
    are all dropped while the valid row survives.
    """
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
    """A wrong top-level shape raises, unlike a single malformed row.

    Row-level leniency does not extend to the payload's overall shape: an object
    where a list was expected means the endpoint is wrong, not that one reading is
    bad.
    """
    with pytest.raises(ValueError, match="JSON list"):
        normalize_history_payload({"timestamp": "2026-06-01", "temperature": 18.0})


def test_normalize_base_url_adds_scheme_and_removes_trailing_slash() -> None:
    """A scheme is added only when missing, and a trailing slash is stripped.

    Stripping the trailing slash is what stops the leading-slash path template
    from producing a double slash.
    """
    assert normalize_base_url("localhost:8989/") == "http://localhost:8989"
    assert normalize_base_url("https://example.test/") == "https://example.test"


def test_http_provider_uses_configurable_path_template(monkeypatch) -> None:
    """A custom path template without a leading slash still builds a valid URL.

    Together with the value/timestamp field settings, this is what lets the
    provider target an existing API without any code change.
    """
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
    """A leading slash is added when missing and not duplicated when present."""
    assert normalize_path_template("api/{sensor_id}") == "/api/{sensor_id}"
    assert normalize_path_template("/api/{sensor_id}") == "/api/{sensor_id}"
