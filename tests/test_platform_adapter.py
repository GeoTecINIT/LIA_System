"""Tests for the optional Docker platform adapter.

``docker.from_env`` is replaced with the fakes below throughout, so no Docker
daemon is required and no container is ever created. The tests cover device
creation: that the node's database is initialized with the right schema, that the
bind mount and container name are correct, and that a failing sensor API degrades
gracefully instead of aborting provisioning.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import lia_system.platform_adapter as adapter
from lia_system.shared.history_provider import SensorReading


class FakeContainer:
    """Stand-in for a Docker container that records whether it was started."""

    def __init__(self) -> None:
        self.started = False

    def start(self) -> None:
        """Record the start call."""
        self.started = True


class FakeContainers:
    """Stand-in for ``client.containers`` that captures the create() arguments."""

    def __init__(self) -> None:
        self.created_kwargs = None
        self.container = FakeContainer()

    def create(self, **kwargs):
        """Record the creation arguments and return the fake container."""
        self.created_kwargs = kwargs
        return self.container


class FakeDockerClient:
    """Minimal stand-in for a ``docker.DockerClient``."""

    def __init__(self) -> None:
        self.containers = FakeContainers()


def fake_docker(monkeypatch) -> FakeDockerClient:
    """Patch ``docker.from_env`` to return a fake client.

    Args:
        monkeypatch: pytest's monkeypatch fixture.

    Returns:
        The fake client, so the test can inspect what the adapter asked for.
    """
    client = FakeDockerClient()
    monkeypatch.setattr(adapter.docker, "from_env", lambda: client)
    return client


def test_create_federated_device_initializes_neutral_schema(tmp_path: Path, monkeypatch) -> None:
    """A new device gets a ``sensor_readings`` database and the right bind mount.

    History seeding is switched off with ``sensor_history_provider="none"`` to
    isolate provisioning. The bind mount assertion matters because the node reads
    ``/app/data/sensor_history.db`` inside the container: get it wrong and the
    node starts but never finds its data.
    """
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
    """An unusable sensor API still yields a working container.

    Provisioning must not depend on an external API being healthy: the node is
    created with an empty database and simply skips cycles until it has enough
    readings. The container name assertion pins the
    :data:`~lia_system.platform_adapter.FEDERATED_CONTAINER_PREFIX` convention
    that :func:`~lia_system.platform_adapter.list_federated_devices` relies on to
    find its own containers.
    """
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
    """HTTP is the default provider and its settings reach the constructor.

    Verifies both halves of seeding: the path template and value field are passed
    through unchanged, and the fetched readings actually land in the node's
    database in the schema the training pipeline reads.
    """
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
