"""Node configuration and the per-cycle state a client tracks.

As on the server, every value here is read from the environment;
changing the environment afterwards has no effect. Note that the path
defaults are container paths (``/app/data/...``), because the node is normally run
from the image built by ``docker/client.Dockerfile``. Running a node directly on
the host requires overriding ``SENSOR_DB_PATH`` and ``LOCAL_MODEL_PATH`` -- see
``docs/user-guide.md``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from lia_system.shared.weights_codec import ChunkBuffer

# MQTT quality of service for every publish and subscribe.
MQTT_QOS = int(os.getenv("MQTT_QOS", "1"))

# The node's private sensor database. Never transmitted; only weights leave the
# node. Default is the in-container mount point.
SENSOR_DB_PATH = Path(os.getenv("SENSOR_DB_PATH", "/app/data/sensor_history.db"))

# Where the node saves a model for its own local inference use. Written both after
# local training and whenever an aggregated model is received.
LOCAL_MODEL_PATH = Path(os.getenv("LOCAL_MODEL_PATH", "/app/data/modelo_local_inferencia.keras"))

# Stride between training window starts. Neighbouring windows overlap almost
# entirely, so a stride above 1 cuts training cost at little accuracy cost.
TRAINING_STRIDE = int(os.getenv("TRAINING_STRIDE", "6"))

# Cap on how many of the most recent readings are loaded, bounding both memory use
# and the wall-clock time of a training round on a constrained device.
TRAINING_MAX_READINGS = int(os.getenv("TRAINING_MAX_READINGS", "20000"))

# Fraction of windows held out chronologically as a local test set.
TEST_RATIO = float(os.getenv("TEST_RATIO", "0.20"))

# Maximum size of a published chunk, in bytes. Should match the server's setting.
MQTT_MAX_PAYLOAD_BYTES = int(os.getenv("MQTT_MAX_PAYLOAD_BYTES", "200000"))

# Whether to also export local models to TFLite. Experimental; off by default.
EXPORT_TFLITE = os.getenv("EXPORT_TFLITE", "false").lower() in ("1", "true", "yes")

# Root logging level for the node process.
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


@dataclass
class NodeConfig:
    """Resolved runtime configuration for one client node.

    Attributes:
        sensor_id: Unique identifier of this node within its cluster. Appears in
            the node's MQTT topics, so it must be unique per cluster.
        cluster_id: The federation this node participates in.
        broker_host: MQTT broker hostname.
        broker_port: MQTT broker port.
    """

    sensor_id: str
    cluster_id: str
    broker_host: str
    broker_port: int


@dataclass
class ActiveCycle:
    """State for the cycle this node is currently working on.

    A node processes at most one cycle at a time. The fields describing the
    incoming global model come from the server's ``start`` message; the chunks
    arrive separately and may even precede it.

    Attributes:
        cycle_id: Identifier of the cycle.
        local_epochs: Epochs to train for, dictated by the server.
        batch_size: Batch size to train with, dictated by the server.
        total_chunks: Announced chunk count of the global model payload.
        payload_sha256: Announced digest, verified on reassembly.
        chunks: Accumulated global-model chunks.
        processing_started: Guard ensuring training is launched exactly once for
            this cycle. Both the ``start`` handler and the chunk handler can
            observe the payload becoming complete, and without this flag whichever
            arrives second would start a duplicate training thread.
    """

    cycle_id: str
    local_epochs: int
    batch_size: int
    total_chunks: int
    payload_sha256: str
    chunks: ChunkBuffer
    processing_started: bool = False


@dataclass
class AggregatedModelDownload:
    """In-progress download of a post-aggregation model broadcast by the server.

    Tracked separately from :class:`ActiveCycle` because an aggregated model is
    not trained on: it is only saved for local inference, and it can arrive while
    the node is busy with a later cycle.

    Attributes:
        cycle_id: The cycle whose aggregation produced this model.
        total_chunks: Announced chunk count. ``0`` means chunks began arriving
            before the announcement, so the total is not yet known.
        payload_sha256: Announced digest. Empty for the same reason.
        chunks: Accumulated chunks.
    """

    cycle_id: str
    total_chunks: int
    payload_sha256: str
    chunks: ChunkBuffer


def load_config() -> NodeConfig:
    """Build the node configuration from the environment.

    Returns:
        The populated :class:`NodeConfig`.

    Raises:
        ValueError: If ``SENSOR_ID`` is unset or empty. It has no safe default --
            two nodes sharing an id would publish to the same topics and their
            updates would overwrite each other on the server.
    """
    sensor_id = os.getenv("SENSOR_ID")
    if not sensor_id:
        raise ValueError("SENSOR_ID is required.")
    return NodeConfig(
        sensor_id=sensor_id,
        cluster_id=os.getenv("CLUSTER_ID", "cluster1"),
        broker_host=os.getenv("MQTT_BROKER_HOST", "localhost"),
        broker_port=int(os.getenv("MQTT_BROKER_PORT", "1883")),
    )
