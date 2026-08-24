"""Server configuration and the per-client state tracked during a cycle.

Every value here is read from an environment variable at **import time**, which
means changing the environment after the module has been imported has no effect.
Configure the process before starting it -- through the Docker Compose
``environment:`` block, a ``.env`` file, or the shell. ``docs/configuration.md``
documents each variable, its default and its effect.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lia_system.shared.weights_codec import ChunkBuffer

# MQTT quality of service used for every publish and subscribe. 1 (at least once)
# is the default because losing a weight chunk silently stalls a whole cycle.
MQTT_QOS = int(os.getenv("MQTT_QOS", "1"))

# Maximum size of a single published chunk, in bytes. Must stay comfortably below
# the broker's own message-size limit.
MQTT_MAX_PAYLOAD_BYTES = int(os.getenv("MQTT_MAX_PAYLOAD_BYTES", "200000"))

# Whether to additionally export each aggregated model to TFLite. Experimental;
# off by default. See lia_system.shared.tflite_export.
EXPORT_TFLITE = os.getenv("EXPORT_TFLITE", "false").lower() in ("1", "true", "yes")

# Root logging level for the server process.
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Base directory for persisted models and cycle metadata. The cluster id is
# appended to it in load_config().
SERVER_DATA_DIR = Path(os.getenv("SERVER_DATA_DIR", "server/data"))

# How long to wait for client updates before closing a round, in seconds. Must
# exceed the slowest client's local training time or that client is never counted.
ROUND_TIMEOUT_SEC = int(os.getenv("ROUND_TIMEOUT_SEC", "60"))

# Delay between the end of one cycle and the start of the next, in minutes.
TRAINING_INTERVAL_MINUTES = float(os.getenv("TRAINING_INTERVAL_MINUTES", "1"))

# Local training epochs and batch size. The server dictates both to the clients in
# the cycle's start message, so the federation trains homogeneously.
LOCAL_EPOCHS = int(os.getenv("LOCAL_EPOCHS", "2"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))

# Minimum number of successful client updates required to aggregate. Below this
# the round is recorded but discarded, which avoids overwriting the global model
# with a single client's local optimum.
MIN_CLIENTS = int(os.getenv("MIN_CLIENTS", "1"))


@dataclass
class ClientUpdate:
    """Everything the server has collected from one client during one cycle.

    Populated incrementally and from two independent MQTT paths -- binary chunks
    arrive on the update topics while the summary arrives on the status topic --
    so an instance is routinely incomplete. ``weights`` becoming non-``None`` is
    the signal that this client's contribution is fully received and verified;
    see :meth:`lia_system.server.cluster_server.ClusterServer.try_finalize_update`.

    Attributes:
        sensor_id: Identifier of the reporting client.
        num_examples: Local training samples used, the FedAvg weighting factor.
        train_loss: Final local training loss, for logging and metadata only.
        train_mae: Final local training MAE, for logging and metadata only.
        status: Client-reported outcome: ``"ok"``, ``"skipped"`` or ``"error"``.
            ``None`` means no status message has arrived yet.
        error: Client-reported error description, when ``status`` is not ``"ok"``.
        total_chunks: Announced chunk count for this client's weight payload.
        payload_sha256: Announced digest, used to verify reassembly.
        chunks: Accumulated binary chunks awaiting reassembly.
        weights: Deserialized layer arrays. ``None`` until the payload is complete
            and its digest verified; only clients with non-``None`` weights are
            eligible for aggregation.
    """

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
    """Resolved runtime configuration for one aggregation server process.

    Attributes:
        cluster_id: Federation this server coordinates; scopes every MQTT topic.
        broker_host: MQTT broker hostname.
        broker_port: MQTT broker port.
        data_dir: Cluster-specific directory for models and metadata.
        training_interval_seconds: Delay between cycles.
        round_timeout_seconds: Update collection window per cycle.
        local_epochs: Epochs each client is told to train for.
        batch_size: Batch size each client is told to use.
        min_clients: Minimum accepted updates required to aggregate.
        mlflow_tracking_uri: MLflow server URI, or ``None`` to disable tracking.
        mlflow_experiment_name: MLflow experiment to log runs under.
    """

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
    """Build the server configuration from the environment.

    Note that ``data_dir`` is ``SERVER_DATA_DIR / cluster_id``, so several
    clusters can share one data volume without colliding, and that an empty
    ``MLFLOW_TRACKING_URI`` is normalized to ``None`` -- that is how the Compose
    demo ships tracking disabled while still declaring the variable.

    Returns:
        The populated :class:`ServerConfig`.
    """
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
