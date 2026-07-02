from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = 1
ARCHITECTURE = "gru"


@dataclass(frozen=True)
class MqttSettings:
    host: str
    port: int
    qos: int


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_cycle_id(cluster_id: str) -> str:
    return f"{cluster_id}-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def json_dumps(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def json_loads(payload: bytes) -> dict[str, Any]:
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object payload.")
    return value


def hello_topic(cluster_id: str, sensor_id: str) -> str:
    return f"fl/{cluster_id}/clients/{sensor_id}/hello"


def start_topic(cluster_id: str, cycle_id: str) -> str:
    return f"fl/{cluster_id}/cycles/{cycle_id}/start"


def model_chunk_topic(cluster_id: str, cycle_id: str, chunk_index: int) -> str:
    return f"fl/{cluster_id}/cycles/{cycle_id}/model/{chunk_index}"


def aggregated_start_topic(cluster_id: str, cycle_id: str) -> str:
    return f"fl/{cluster_id}/cycles/{cycle_id}/aggregated/start"


def aggregated_model_chunk_topic(cluster_id: str, cycle_id: str, chunk_index: int) -> str:
    return f"fl/{cluster_id}/cycles/{cycle_id}/aggregated/model/{chunk_index}"


def update_chunk_topic(cluster_id: str, cycle_id: str, sensor_id: str, chunk_index: int) -> str:
    return f"fl/{cluster_id}/cycles/{cycle_id}/clients/{sensor_id}/update/{chunk_index}"


def status_topic(cluster_id: str, cycle_id: str, sensor_id: str) -> str:
    return f"fl/{cluster_id}/cycles/{cycle_id}/clients/{sensor_id}/status"


def start_subscription(cluster_id: str) -> str:
    return f"fl/{cluster_id}/cycles/+/start"


def model_subscription(cluster_id: str) -> str:
    return f"fl/{cluster_id}/cycles/+/model/+"


def aggregated_start_subscription(cluster_id: str) -> str:
    return f"fl/{cluster_id}/cycles/+/aggregated/start"


def aggregated_model_subscription(cluster_id: str) -> str:
    return f"fl/{cluster_id}/cycles/+/aggregated/model/+"


def server_log_topic(cluster_id: str) -> str:
    return f"fl/{cluster_id}/server/logs"


def node_log_topic(cluster_id: str, sensor_id: str) -> str:
    return f"fl/{cluster_id}/clients/{sensor_id}/logs"


def server_updates_subscription(cluster_id: str) -> str:
    return f"fl/{cluster_id}/cycles/+/clients/+/update/+"


def server_status_subscription(cluster_id: str) -> str:
    return f"fl/{cluster_id}/cycles/+/clients/+/status"


def parse_topic(topic: str) -> list[str]:
    return topic.split("/")


def require_base_message(message: dict[str, Any], cluster_id: str, cycle_id: str | None = None) -> None:
    if message.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported schema_version.")
    if message.get("cluster_id") != cluster_id:
        raise ValueError("Message belongs to another cluster.")
    if cycle_id is not None and message.get("cycle_id") != cycle_id:
        raise ValueError("Message belongs to another cycle.")
