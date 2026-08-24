"""Local training on private data, and publication of the resulting update.

This module is where federated learning actually happens on the client side. It
runs on a worker thread spawned by :class:`lia_system.node.cluster_node.ClusterNode`
once a cycle's global model has fully arrived, and performs the complete local
round: reassemble and verify the global weights, load the node's private data,
fine-tune, save a local inference model, and publish the new weights back.

The node's raw sensor readings never leave the process. Only trained weights and a
sample count are transmitted.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import paho.mqtt.client as mqtt

from lia_system.node.models import (
    EXPORT_TFLITE,
    LOCAL_MODEL_PATH,
    MQTT_MAX_PAYLOAD_BYTES,
    MQTT_QOS,
    SENSOR_DB_PATH,
    TEST_RATIO,
    TRAINING_MAX_READINGS,
    TRAINING_STRIDE,
    ActiveCycle,
    NodeConfig,
)
from lia_system.node.publisher import short_hash
from lia_system.shared.data import load_local_split
from lia_system.shared.model import build_model, save_model
from lia_system.shared.protocol import update_chunk_topic
from lia_system.shared.tflite_export import export_tflite_best_effort
from lia_system.shared.weights_codec import deserialize_weights, payload_info, serialize_weights, split_payload

log = logging.getLogger("node")


@dataclass
class TrainingResult:
    """Outcome of one local training round, for the node's status message.

    Attributes:
        num_examples: Training windows used. This becomes the node's FedAvg
            weight on the server, so it determines how much this node influences
            the aggregated model.
        train_loss: Loss at the end of the final local epoch.
        train_mae: MAE at the end of the final local epoch.
        total_chunks: Number of chunks the published weight payload was split
            into.
        payload_sha256: Digest of the published weight payload.
    """

    num_examples: int
    train_loss: float
    train_mae: float
    total_chunks: int
    payload_sha256: str


def train_and_publish_update(client: mqtt.Client, config: NodeConfig, active: ActiveCycle) -> TrainingResult:
    """Run one local training round and publish the resulting weights.

    The full sequence: verify and load the server's global weights into a locally
    built model (identical architecture by construction, since both sides call
    :func:`lia_system.shared.model.build_model`), fine-tune on the node's private
    data for the server-dictated epochs and batch size, persist the result for
    local inference, then serialize, chunk and publish the new weights.

    Only ``x_train`` is fitted on; the held-out split is prepared but not
    evaluated here, so the reported metrics are training metrics.

    The caller is responsible for sending the status message that announces the
    returned digest and chunk count -- until it does, the server holds the
    published chunks but cannot reassemble them.

    Args:
        client: A connected MQTT client.
        config: Node configuration, supplying the cluster and sensor ids.
        active: The cycle being processed. Its chunk buffer must already be
            complete.

    Returns:
        The :class:`TrainingResult` describing this round.

    Raises:
        ValueError: If the global payload fails verification, or if the node's
            local data is unusable (missing database, too few readings). The
            caller reports these as a ``"skipped"`` cycle rather than an error,
            since a node with insufficient data is an expected condition.
        RuntimeError: If publishing the update chunks fails.
    """
    log.info(
        "Assembling global model for cycle %s chunks=%s expected_sha=%s",
        active.cycle_id,
        active.total_chunks,
        short_hash(active.payload_sha256),
    )
    payload = active.chunks.assemble(active.total_chunks, active.payload_sha256)
    global_weights = deserialize_weights(payload)
    log.info(
        "Global model received for cycle %s payload_bytes=%s layers=%s",
        active.cycle_id,
        len(payload),
        len(global_weights),
    )

    model = build_model()
    model.set_weights(global_weights)
    log.info("Loading local data from %s", SENSOR_DB_PATH)
    split = load_local_split(
        SENSOR_DB_PATH,
        test_ratio=TEST_RATIO,
        stride=TRAINING_STRIDE,
        max_readings=TRAINING_MAX_READINGS,
    )
    log.info(
        "Local split ready cycle=%s train_samples=%s test_samples=%s epochs=%s batch_size=%s",
        active.cycle_id,
        len(split.x_train),
        len(split.x_test),
        active.local_epochs,
        active.batch_size,
    )
    # Epochs and batch size come from the server's start message, not from local
    # configuration, so the whole federation trains under identical settings.
    history = model.fit(
        split.x_train,
        split.y_train,
        epochs=active.local_epochs,
        batch_size=active.batch_size,
        verbose=0,
    )
    save_model(model, LOCAL_MODEL_PATH)
    log.info("Saved local inference model to %s", LOCAL_MODEL_PATH)
    if EXPORT_TFLITE:
        export_tflite_best_effort(model, LOCAL_MODEL_PATH.with_suffix(".tflite"))

    weights_payload = serialize_weights(model.get_weights())
    info = payload_info(weights_payload, MQTT_MAX_PAYLOAD_BYTES)
    log.info(
        "Publishing local update cycle=%s payload_bytes=%s chunks=%s sha=%s",
        active.cycle_id,
        info.size_bytes,
        info.total_chunks,
        short_hash(info.sha256),
    )
    try:
        for index, chunk in enumerate(split_payload(weights_payload, MQTT_MAX_PAYLOAD_BYTES)):
            client.publish(
                update_chunk_topic(config.cluster_id, active.cycle_id, config.sensor_id, index),
                chunk,
                qos=MQTT_QOS,
            )
    except Exception as exc:
        # Re-raised as RuntimeError so the caller reports "error" rather than the
        # "skipped" it uses for the expected ValueError data conditions.
        log.error("Failed to publish update chunks for cycle %s: %s", active.cycle_id, exc)
        raise RuntimeError(f"Publish failed: {exc}") from exc

    return TrainingResult(
        num_examples=len(split.x_train),
        train_loss=float(history.history["loss"][-1]),
        train_mae=float(history.history["mae"][-1]),
        total_chunks=info.total_chunks,
        payload_sha256=info.sha256,
    )
