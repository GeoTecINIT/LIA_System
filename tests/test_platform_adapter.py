from __future__ import annotations

import sqlite3
from pathlib import Path

import lia_system.platform_adapter as adapter
from lia_system.shared.history_provider import SensorReading


class FakeContainer:
    def __init__(self) -> None:
        self.started = False

    def start(self) -> None:
        self.started = True


class FakeContainers:
    def __init__(self) -> None:
        self.created_kwargs = None
        self.container = FakeContainer()

    def create(self, **kwargs):
        self.created_kwargs = kwargs
        return self.container


class FakeDockerClient:
    def __init__(self) -> None:
        self.containers = FakeContainers()


def fake_docker(monkeypatch) -> FakeDockerClient:
    client = FakeDockerClient()
    monkeypatch.setattr(adapter.docker, "from_env", lambda: client)
    return client


def test_create_federated_device_initializes_neutral_schema(tmp_path: Path, monkeypatch) -> None:
    client = fake_docker(monkeypatch)

    adapter.create_federated_device(
        "user",
        "sensor-1",
        "temperature",
        "sensor_data",
        40.5,
        -0.2,
        "cluster1",
        "localhost",
        1883,
        sensor_history_provider="none",
        base_dir=str(tmp_path),
    )

    db_path = tmp_path / "sensor-1" / "sensor_history.db"
    with sqlite3.connect(db_path) as conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(sensor_readings)")]

    assert columns == ["timestamp", "value"]
    assert client.containers.created_kwargs["volumes"] == {
        str(tmp_path / "sensor-1"): {"bind": "/app/data", "mode": "rw"}
    }


def test_provider_failure_does_not_prevent_container_creation(tmp_path: Path, monkeypatch) -> None:
    client = fake_docker(monkeypatch)

    class FailingProvider:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def load_recent_readings(self, sensor_id: str):
            raise ValueError("upstream payload is invalid")

    monkeypatch.setattr(adapter, "HttpSensorHistoryProvider", FailingProvider)

    container = adapter.create_federated_device(
        "user",
        "sensor-1",
        "temperature",
        "sensor_data",
        40.5,
        -0.2,
        "cluster1",
        "localhost",
        1883,
        sensor_api_base_url="http://history-api",
        base_dir=str(tmp_path),
    )

    assert container is client.containers.container
    assert client.containers.created_kwargs["name"] == "lia-fl-node-sensor-1"


def test_default_provider_is_http_and_uses_configured_value_field(tmp_path: Path, monkeypatch) -> None:
    fake_docker(monkeypatch)
    provider_calls = []

    class RecordingProvider:
        def __init__(self, base_url: str, path_template: str, value_field: str) -> None:
            provider_calls.append((base_url, path_template, value_field))

        def load_recent_readings(self, sensor_id: str):
            return [SensorReading("2026-06-01 10:00:00", 18.5)]

    monkeypatch.setattr(adapter, "HttpSensorHistoryProvider", RecordingProvider)

    adapter.create_federated_device(
        "user",
        "sensor-1",
        "temperature",
        "sensor_data",
        40.5,
        -0.2,
        "cluster1",
        "localhost",
        1883,
        sensor_api_base_url="http://history-api",
        sensor_history_path_template="/api/stations/{sensor_id}/history",
        sensor_history_value_field="air_temp",
        base_dir=str(tmp_path),
    )

    db_path = tmp_path / "sensor-1" / "sensor_history.db"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT timestamp, value FROM sensor_readings").fetchall()

    assert provider_calls == [("http://history-api", "/api/stations/{sensor_id}/history", "air_temp")]
    assert rows == [("2026-06-01 10:00:00", 18.5)]
