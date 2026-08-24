"""Optional ingestion of sensor history from an external HTTP API.

The federated runtime itself only ever reads from a local SQLite database. This
module is the seam through which an *external* platform can populate that database
before a node starts: :func:`lia_system.platform_adapter.create_federated_device`
fetches recent readings through a provider and writes them to the node's SQLite
file.

The seam is the :class:`SensorHistoryProvider` protocol. Supporting a new backend
means implementing that one method and registering the new name in
:func:`lia_system.platform_adapter.build_sensor_history_provider`; nothing in the
training path needs to change. :class:`HttpSensorHistoryProvider` is the only
implementation shipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

import requests


@dataclass(frozen=True)
class SensorReading:
    """A single timestamped sensor measurement.

    Attributes:
        timestamp: Reading time, kept as the string the source produced so that
            SQLite stores it verbatim.
        value: The measured value (temperature, in degrees Celsius, for the
            shipped model).
    """

    timestamp: str
    value: float


class SensorHistoryProvider(Protocol):
    """Structural interface for anything that can supply a sensor's history.

    Implementations need not inherit from this class -- it is a
    :class:`typing.Protocol`, so any object with a matching
    :meth:`load_recent_readings` satisfies it.
    """

    def load_recent_readings(self, sensor_id: str) -> list[SensorReading]:
        """Return the recent readings for one sensor, oldest first."""
        ...


class HttpSensorHistoryProvider:
    """Fetches sensor history from a REST endpoint returning a JSON list.

    The endpoint's URL layout and field names are fully configurable, so the
    provider can be pointed at an existing platform API without writing code. It
    requests a window of ``days`` ending now, via ``start_date`` and ``end_date``
    query parameters formatted as ``YYYY-MM-DD``.
    """

    def __init__(
        self,
        base_url: str,
        path_template: str,
        value_field: str = "temperature",
        timestamp_field: str = "timestamp",
        days: int = 30,
        timeout: int = 30,
    ) -> None:
        """Configure the provider.

        Args:
            base_url: API root. Normalized by :func:`normalize_base_url`, so a
                bare host such as ``"api.example.org"`` is accepted.
            path_template: Path containing a ``{sensor_id}`` placeholder, e.g.
                ``"/sensors/{sensor_id}/aligned"``. Normalized by
                :func:`normalize_path_template`.
            value_field: Name of the measurement field in each JSON object.
            timestamp_field: Name of the timestamp field in each JSON object.
            days: Size of the history window to request, in days.
            timeout: Per-request timeout in seconds.
        """
        self.base_url = normalize_base_url(base_url)
        self.path_template = normalize_path_template(path_template)
        self.value_field = value_field
        self.timestamp_field = timestamp_field
        self.days = days
        self.timeout = timeout

    def load_recent_readings(self, sensor_id: str) -> list[SensorReading]:
        """Fetch and normalize one sensor's recent history.

        Args:
            sensor_id: Identifier interpolated into ``path_template``.

        Returns:
            The parsed readings; may be empty if the API returned no usable rows.

        Raises:
            requests.RequestException: On any transport or HTTP error status.
            ValueError: If the response body is not a JSON list.
        """
        end_date = datetime.now().replace(microsecond=0)
        start_date = end_date - timedelta(days=self.days)
        response = requests.get(
            f"{self.base_url}{self.path_template.format(sensor_id=sensor_id)}",
            params={
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return normalize_history_payload(payload, self.timestamp_field, self.value_field)


def normalize_history_payload(
    payload,
    timestamp_field: str = "timestamp",
    value_field: str = "temperature",
) -> list[SensorReading]:
    """Convert a decoded JSON list into :class:`SensorReading` objects.

    Parsing is deliberately lenient about individual rows: entries that are not
    objects, or that are missing either field, are skipped rather than raising.
    A single malformed row in an upstream feed should cost one reading, not the
    entire history fetch. The overall shape is still enforced strictly.

    Args:
        payload: The decoded JSON response body.
        timestamp_field: Name of the timestamp field in each row.
        value_field: Name of the measurement field in each row.

    Returns:
        The readings that could be parsed, in the order the API returned them.

    Raises:
        ValueError: If ``payload`` is not a list.
    """
    if not isinstance(payload, list):
        raise ValueError("Sensor history API response must be a JSON list.")

    readings: list[SensorReading] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        timestamp = item.get(timestamp_field)
        value = item.get(value_field)
        if timestamp is None or value is None:
            continue
        readings.append(SensorReading(timestamp=str(timestamp), value=float(value)))
    return readings


def normalize_base_url(base_url: str) -> str:
    """Trim a base URL and give it an ``http://`` scheme if it has none.

    Args:
        base_url: Configured API root, possibly a bare ``host:port``.

    Returns:
        A scheme-qualified URL with no trailing slash, so it concatenates cleanly
        with a leading-slash path.
    """
    base_url = base_url.strip().rstrip("/")
    if base_url.startswith(("http://", "https://")):
        return base_url
    return f"http://{base_url}"


def normalize_path_template(path_template: str) -> str:
    """Trim a path template and ensure it starts with ``/``.

    Args:
        path_template: Configured path, with or without a leading slash.

    Returns:
        The path guaranteed to begin with ``/``.
    """
    path_template = path_template.strip()
    if not path_template.startswith("/"):
        path_template = f"/{path_template}"
    return path_template
