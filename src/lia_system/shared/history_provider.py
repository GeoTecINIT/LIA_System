from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

import requests


@dataclass(frozen=True)
class SensorReading:
    timestamp: str
    value: float


class SensorHistoryProvider(Protocol):
    def load_recent_readings(self, sensor_id: str) -> list[SensorReading]:
        ...


class HttpSensorHistoryProvider:
    def __init__(
        self,
        base_url: str,
        path_template: str,
        value_field: str = "temperature",
        timestamp_field: str = "timestamp",
        days: int = 30,
        timeout: int = 30,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self.path_template = normalize_path_template(path_template)
        self.value_field = value_field
        self.timestamp_field = timestamp_field
        self.days = days
        self.timeout = timeout

    def load_recent_readings(self, sensor_id: str) -> list[SensorReading]:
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
    base_url = base_url.strip().rstrip("/")
    if base_url.startswith(("http://", "https://")):
        return base_url
    return f"http://{base_url}"


def normalize_path_template(path_template: str) -> str:
    path_template = path_template.strip()
    if not path_template.startswith("/"):
        path_template = f"/{path_template}"
    return path_template
