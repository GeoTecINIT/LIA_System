"""Optional Docker-based integration layer for an external management platform.

Nothing in the federated runtime imports this module, and the Docker Compose demo
does not use it. It exists so that a larger platform -- the one LIA_System was
extracted from -- can manage the federation programmatically instead of through
Compose files: create a client container per sensor, seed that client's private
database from an existing sensor API, ensure a server is running, and enumerate
what is currently deployed.

The functions here are thin wrappers over the Docker SDK and deliberately hold no
state: container labels and environment variables are the source of truth, so the
adapter can be restarted or replaced without losing track of a running federation.

Using it requires a reachable Docker daemon and pre-built images. See
``docs/developer-guide.md``; ``tests/test_platform_adapter.py`` exercises it with
the Docker SDK mocked out.
"""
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

# Images used when the caller does not name one explicitly.
DEFAULT_FEDERATED_IMAGE = os.getenv("FEDERATED_IMAGE", "lia-system-client:latest")
DEFAULT_SERVER_IMAGE = os.getenv("SERVER_IMAGE", "lia-system-server:latest")

# Naming convention that makes federated containers discoverable: the prefix is
# how list_federated_devices() recognizes them among all containers on the host.
FEDERATED_CONTAINER_PREFIX = "lia-fl-node-"
SERVER_CONTAINER_NAME = "lia-fl-server"

# Named volume for the server's models and metadata, so aggregation survives
# container replacement.
SERVER_DATA_VOLUME = "lia-fl-server-data"

# Device-type discriminator reported to the host platform's inventory.
FEDERATED_NODE_TYPE = "2"

# Defaults for seeding a new node's database from an external sensor API.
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
    """Create a federated client container for one sensor, seeding its database.

    Prepares a host directory for the sensor, initializes an empty
    ``sensor_readings`` database there, optionally backfills it from an external
    sensor API, then creates a container with that directory bind-mounted at
    ``/app/data``. Seeding before the container starts matters: a node with too
    few readings skips every cycle until its database fills up.

    The container is created stopped unless ``start`` is set, so the caller can
    attach networks or inspect it before it joins the federation.

    Args:
        user: Owning user, recorded in the container environment for inventory.
        sensor_id: Sensor identifier. Determines the container name, the host
            data directory and the node's MQTT topics.
        analysis_type: Platform-specific analysis tag, recorded for inventory.
        data_type: Platform-specific data tag, recorded for inventory.
        lat: Latitude, recorded for inventory.
        lon: Longitude, recorded for inventory.
        cluster_id: Federation the node should join.
        mqtt_broker_host: Broker hostname reachable *from inside* the container.
        mqtt_broker_port: Broker port.
        image: Client image to instantiate.
        mqtt_network: Docker network to attach the container to. Required in
            practice whenever the broker is itself a container.
        sensor_api_base_url: Root of the external sensor API. Without it no
            seeding is attempted and the node starts with an empty database.
        sensor_history_provider: Provider name; ``"http"``, or one of ``""`` /
            ``"none"`` / ``"disabled"`` to skip seeding.
        sensor_history_path_template: API path template containing
            ``{sensor_id}``.
        sensor_history_value_field: Name of the measurement field in the API's
            JSON rows.
        base_dir: Host directory under which per-sensor data directories are
            created.
        start: Whether to start the container immediately.

    Returns:
        The created ``docker.models.containers.Container``.
    """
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
            # An unreachable or malformed sensor API must not block device
            # creation: the node is created with an empty database and simply
            # skips cycles until it has enough readings.
            pass

    client = docker.from_env()
    container_name = f"{FEDERATED_CONTAINER_PREFIX}{sensor_id}"
    # These variables are both the node's runtime configuration and the inventory
    # record that list_federated_devices() reads back.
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
    """Enumerate every federated client container on the Docker host.

    Includes stopped containers, so the platform can show a node that has crashed
    rather than silently dropping it from the inventory. Each record is
    reconstructed from the container's own environment and network settings, which
    keeps this stateless.

    Returns:
        One dictionary per container, with its name, sensor id, MAC address,
        Docker status, and the inventory fields recorded at creation time.
        Unrecorded fields read ``"N/A"``.
    """
    client = docker.from_env()
    devices = []
    for container in client.containers.list(all=True):
        if not container.name.startswith(FEDERATED_CONTAINER_PREFIX):
            continue
        env = container_env(container)
        devices.append(
            {
                "name": container.name,
                # Fall back to the name suffix for containers created before
                # SENSOR_ID was recorded in the environment.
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
    """Start the aggregation server container, creating it if it does not exist.

    Idempotent: an existing container is started if stopped and otherwise left
    alone, so this can be called before every device creation without risk. Models
    and metadata live on the named volume :data:`SERVER_DATA_VOLUME`, so a
    recreated container resumes from the last aggregated model.

    The container is created with ``restart_policy=unless-stopped``, giving the
    server the same crash resilience under this adapter that
    :mod:`lia_system.server.docker_entrypoint` provides inside the image.

    Args:
        cluster_id: Federation the server should coordinate.
        mqtt_broker_host: Broker hostname reachable from inside the container.
        mqtt_broker_port: Broker port.
        mqtt_network: Docker network to attach the container to.
        image: Server image to instantiate.

    Returns:
        The container's status: its existing Docker status if one was already
        present, otherwise ``"running"``.
    """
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
    """Stop the aggregation server container if it exists.

    The container is stopped, not removed, so its data volume and configuration
    survive and :func:`ensure_server_running` can bring it back.

    Returns:
        ``"stopped"`` if a container was stopped, ``"not_found"`` if none existed.
    """
    client = docker.from_env()
    try:
        container = client.containers.get(SERVER_CONTAINER_NAME)
        container.stop()
        return "stopped"
    except docker.errors.NotFound:
        return "not_found"


def initialize_sensor_database(db_path: Path) -> None:
    """Create the ``sensor_readings`` table and its time index if absent.

    Uses ``timestamp`` as the primary key, which is what makes
    :func:`save_sensor_readings` naturally idempotent -- re-fetching an
    overlapping window replaces rows rather than duplicating them.

    Args:
        db_path: Path to the SQLite database; created if it does not exist.
    """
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
    """Resolve a provider name to a configured history provider.

    This is the registration point for new data sources: implement the
    :class:`~lia_system.shared.history_provider.SensorHistoryProvider` protocol
    and add a branch here.

    Note the two distinct ``None`` results. Seeding is explicitly disabled when
    ``provider_name`` is empty/``"none"``/``"disabled"``, and implicitly skipped
    when no base URL was configured -- an HTTP provider without a URL cannot do
    anything, so it is treated as absent rather than as an error.

    Args:
        provider_name: Provider to build. Case-insensitive.
        sensor_api_base_url: API root; ``None`` or empty disables HTTP seeding.
        path_template: Path template containing ``{sensor_id}``.
        value_field: Name of the measurement field in the API's JSON rows.

    Returns:
        A configured provider, or ``None`` if seeding should be skipped.

    Raises:
        ValueError: If ``provider_name`` names an unsupported provider. Unlike a
            missing URL, a misspelled provider is a configuration error and is
            surfaced rather than silently ignored.
    """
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
    """Insert readings into a node's database, replacing any duplicates.

    ``INSERT OR REPLACE`` on the timestamp primary key makes repeated seeding of
    overlapping windows safe.

    Args:
        db_path: Path to an initialized sensor database.
        readings: Readings to store.

    Returns:
        The number of rows written; ``0`` for an empty input.
    """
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
    """Parse a container's environment from its Docker inspect attributes.

    Docker reports the environment as ``"KEY=VALUE"`` strings. Splitting on the
    first ``=`` only keeps values that themselves contain ``=`` intact.

    Args:
        container: A ``docker.models.containers.Container``.

    Returns:
        The environment as a dictionary; empty if the container declares none.
    """
    env = {}
    for item in container.attrs.get("Config", {}).get("Env", []):
        if "=" in item:
            key, value = item.split("=", 1)
            env[key] = value
    return env


def container_mac(container) -> str:
    """Return the first MAC address assigned to a container.

    A container can be attached to several networks; the platform inventory needs
    a single identifier, so the first network reporting a MAC wins.

    Args:
        container: A ``docker.models.containers.Container``.

    Returns:
        The MAC address, or ``"N/A"`` if no network reports one (typical for a
        created-but-never-started container).
    """
    for network in container.attrs.get("NetworkSettings", {}).get("Networks", {}).values():
        if network.get("MacAddress"):
            return network["MacAddress"]
    return "N/A"
