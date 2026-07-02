from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from lia_system.shared.weights_codec import ChunkBuffer

MQTT_QOS = int(os.getenv("MQTT_QOS", "1"))
SENSOR_DB_PATH = Path(os.getenv("SENSOR_DB_PATH", "/app/data/sensor_history.db"))
LOCAL_MODEL_PATH = Path(os.getenv("LOCAL_MODEL_PATH", "/app/data/modelo_local_inferencia.keras"))
TRAINING_STRIDE = int(os.getenv("TRAINING_STRIDE", "6"))
TRAINING_MAX_READINGS = int(os.getenv("TRAINING_MAX_READINGS", "20000"))
TEST_RATIO = float(os.getenv("TEST_RATIO", "0.20"))
MQTT_MAX_PAYLOAD_BYTES = int(os.getenv("MQTT_MAX_PAYLOAD_BYTES", "200000"))
EXPORT_TFLITE = os.getenv("EXPORT_TFLITE", "false").lower() in ("1", "true", "yes")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


@dataclass
class NodeConfig:
    sensor_id: str
    cluster_id: str
    broker_host: str
    broker_port: int


@dataclass
class ActiveCycle:
    cycle_id: str
    local_epochs: int
    batch_size: int
    total_chunks: int
    payload_sha256: str
    chunks: ChunkBuffer
    processing_started: bool = False


@dataclass
class AggregatedModelDownload:
    cycle_id: str
    total_chunks: int
    payload_sha256: str
    chunks: ChunkBuffer


def load_config() -> NodeConfig:
    sensor_id = os.getenv("SENSOR_ID")
    if not sensor_id:
        raise ValueError("SENSOR_ID is required.")
    return NodeConfig(
        sensor_id=sensor_id,
        cluster_id=os.getenv("CLUSTER_ID", "cluster1"),
        broker_host=os.getenv("MQTT_BROKER_HOST", "localhost"),
        broker_port=int(os.getenv("MQTT_BROKER_PORT", "1883")),
    )
