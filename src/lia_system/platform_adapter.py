from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import docker
import docker.errors
import requests

from lia_system.shared.history_provider import (
    HttpSensorHistoryProvider,
    SensorHistoryProvider,
    SensorReading,
)

DEFAULT_FEDERATED_IMAGE = os.getenv("FEDERATED_IMAGE", "lia-system-client:latest")
DEFAULT_SERVER_IMAGE = os.getenv("SERVER_IMAGE", "lia-system-server:latest")
FEDERATED_CONTAINER_PREFIX = "lia-fl-node-"
SERVER_CONTAINER_NAME = "lia-fl-server"
SERVER_DATA_VOLUME = "lia-fl-server-data"
FEDERATED_NODE_TYPE = "2"
DEFAULT_SENSOR_HISTORY_PROVIDER = os.getenv("SENSOR_HISTORY_PROVIDER", "http")
DEFAULT_SENSOR_HISTORY_PATH_TEMPLATE = os.getenv("SENSOR_HISTORY_PATH_TEMPLATE", "/sensors/{sensor_id}/aligned")
DEFAULT_SENSOR_HISTORY_VALUE_FIELD = os.getenv("SENSOR_HISTORY_VALUE_FIELD", "temperature")


def create_federated_device(
    user: str,
    sensor_id: str,
    analysis_type: str,
    data_type: str,
    lat: float,
    lon: float,
    cluster_id: str,
    mqtt_broker_host: str,
    mqtt_broker_port: int,
    image: str = DEFAULT_FEDERATED_IMAGE,
    mqtt_network: str | None = None,
    sensor_api_base_url: str | None = None,
    sensor_history_provider: str = DEFAULT_SENSOR_HISTORY_PROVIDER,
    sensor_history_path_template: str = DEFAULT_SENSOR_HISTORY_PATH_TEMPLATE,
    sensor_history_value_field: str = DEFAULT_SENSOR_HISTORY_VALUE_FIELD,
    base_dir: str = "examples/data",
    start: bool = False,
):
    host_dir = Path(base_dir).resolve() / sensor_id
    host_dir.mkdir(parents=True, exist_ok=True)
    db_path = host_dir / "sensor_history.db"
    initialize_sensor_database(db_path)
    provider = build_sensor_history_provider(
        sensor_history_provider,
        sensor_api_base_url,
        sensor_history_path_template,
        sensor_history_value_field,
    )
    if provider:
        try:
            save_sensor_readings(db_path, provider.load_recent_readings(sensor_id))
        except (requests.RequestException, ValueError):
            pass

    client = docker.from_env()
    container_name = f"{FEDERATED_CONTAINER_PREFIX}{sensor_id}"
    environment = {
        "USER": user,
        "SENSOR_ID": sensor_id,
        "ANALYSIS_TYPE": analysis_type,
        "DATA_TYPE": data_type,
        "LATITUDE": str(lat),
        "LONGITUDE": str(lon),
        "CLUSTER_ID": cluster_id,
        "MQTT_BROKER_HOST": mqtt_broker_host,
        "MQTT_BROKER_PORT": str(mqtt_broker_port),
        "NODE_KIND": "federated",
    }

    container = client.containers.create(
        image=image,
        name=container_name,
        environment=environment,
        volumes={str(host_dir): {"bind": "/app/data", "mode": "rw"}},
        detach=True,
    )
    if mqtt_network:
        client.networks.get(mqtt_network).connect(container)
    if start:
        container.start()
    return container


def list_federated_devices() -> list[dict]:
    client = docker.from_env()
    devices = []
    for container in client.containers.list(all=True):
        if not container.name.startswith(FEDERATED_CONTAINER_PREFIX):
            continue
        env = container_env(container)
        devices.append(
            {
                "name": container.name,
                "sensor_id": env.get("SENSOR_ID", container.name.removeprefix(FEDERATED_CONTAINER_PREFIX)),
                "mac": container_mac(container),
                "status": container.status,
                "user": env.get("USER", "N/A"),
                "analysis_type": env.get("ANALYSIS_TYPE", "N/A"),
                "data_type": env.get("DATA_TYPE", "N/A"),
                "lat": env.get("LATITUDE", "N/A"),
                "lon": env.get("LONGITUDE", "N/A"),
                "cluster_id": env.get("CLUSTER_ID", "N/A"),
                "type": FEDERATED_NODE_TYPE,
                "model": env.get("LOCAL_MODEL_PATH"),
            }
        )
    return devices


def ensure_server_running(
    cluster_id: str,
    mqtt_broker_host: str,
    mqtt_broker_port: int,
    mqtt_network: str | None = None,
    image: str = DEFAULT_SERVER_IMAGE,
) -> str:
    client = docker.from_env()
    try:
        container = client.containers.get(SERVER_CONTAINER_NAME)
        if container.status != "running":
            container.start()
        return container.status
    except docker.errors.NotFound:
        pass

    container = client.containers.create(
        image=image,
        name=SERVER_CONTAINER_NAME,
        environment={
            "CLUSTER_ID": cluster_id,
            "MQTT_BROKER_HOST": mqtt_broker_host,
            "MQTT_BROKER_PORT": str(mqtt_broker_port),
            "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", ""),
            "MLFLOW_EXPERIMENT_NAME": os.getenv("MLFLOW_EXPERIMENT_NAME", "federated-learning"),
        },
        volumes={SERVER_DATA_VOLUME: {"bind": "/app/server/data", "mode": "rw"}},
        detach=True,
        restart_policy={"Name": "unless-stopped"},
    )
    if mqtt_network:
        client.networks.get(mqtt_network).connect(container)
    container.start()
    return "running"


def stop_server() -> str:
    client = docker.from_env()
    try:
        container = client.containers.get(SERVER_CONTAINER_NAME)
        container.stop()
        return "stopped"
    except docker.errors.NotFound:
        return "not_found"


def initialize_sensor_database(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sensor_readings (
                timestamp TIMESTAMP PRIMARY KEY,
                value REAL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sensor_readings_time ON sensor_readings(timestamp)")
        conn.commit()


def build_sensor_history_provider(
    provider_name: str,
    sensor_api_base_url: str | None,
    path_template: str,
    value_field: str,
) -> SensorHistoryProvider | None:
    if provider_name.lower() in ("", "none", "disabled"):
        return None
    if provider_name.lower() != "http":
        raise ValueError(f"Unsupported sensor history provider: {provider_name}")
    if not sensor_api_base_url:
        return None
    return HttpSensorHistoryProvider(
        sensor_api_base_url,
        path_template=path_template,
        value_field=value_field,
    )


def save_sensor_readings(db_path: Path, readings: list[SensorReading]) -> int:
    rows = [(reading.timestamp, reading.value) for reading in readings]
    if not rows:
        return 0
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO sensor_readings(timestamp, value)
            VALUES (?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def container_env(container) -> dict[str, str]:
    env = {}
    for item in container.attrs.get("Config", {}).get("Env", []):
        if "=" in item:
            key, value = item.split("=", 1)
            env[key] = value
    return env


def container_mac(container) -> str:
    for network in container.attrs.get("NetworkSettings", {}).get("Networks", {}).values():
        if network.get("MacAddress"):
            return network["MacAddress"]
    return "N/A"
