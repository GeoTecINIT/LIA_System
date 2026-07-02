from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lia_system.shared.weights_codec import ChunkBuffer

MQTT_QOS = int(os.getenv("MQTT_QOS", "1"))
MQTT_MAX_PAYLOAD_BYTES = int(os.getenv("MQTT_MAX_PAYLOAD_BYTES", "200000"))
EXPORT_TFLITE = os.getenv("EXPORT_TFLITE", "false").lower() in ("1", "true", "yes")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
SERVER_DATA_DIR = Path(os.getenv("SERVER_DATA_DIR", "server/data"))
ROUND_TIMEOUT_SEC = int(os.getenv("ROUND_TIMEOUT_SEC", "60"))
TRAINING_INTERVAL_MINUTES = float(os.getenv("TRAINING_INTERVAL_MINUTES", "1"))
LOCAL_EPOCHS = int(os.getenv("LOCAL_EPOCHS", "2"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))
MIN_CLIENTS = int(os.getenv("MIN_CLIENTS", "1"))


@dataclass
class ClientUpdate:
    sensor_id: str
    num_examples: int = 0
    train_loss: float | None = None
    train_mae: float | None = None
    status: str | None = None
    error: str | None = None
    total_chunks: int | None = None
    payload_sha256: str | None = None
    chunks: ChunkBuffer = field(default_factory=ChunkBuffer)
    weights: list[np.ndarray] | None = None


@dataclass
class ServerConfig:
    cluster_id: str
    broker_host: str
    broker_port: int
    data_dir: Path
    training_interval_seconds: int
    round_timeout_seconds: int
    local_epochs: int
    batch_size: int
    min_clients: int
    mlflow_tracking_uri: str | None
    mlflow_experiment_name: str


def load_config() -> ServerConfig:
    cluster_id = os.getenv("CLUSTER_ID", "cluster1")
    return ServerConfig(
        cluster_id=cluster_id,
        broker_host=os.getenv("MQTT_BROKER_HOST", "localhost"),
        broker_port=int(os.getenv("MQTT_BROKER_PORT", "1883")),
        data_dir=SERVER_DATA_DIR / cluster_id,
        training_interval_seconds=int(TRAINING_INTERVAL_MINUTES * 60),
        round_timeout_seconds=ROUND_TIMEOUT_SEC,
        local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        min_clients=MIN_CLIENTS,
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI") or None,
        mlflow_experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "federated-learning"),
    )
