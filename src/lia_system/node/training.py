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
    num_examples: int
    train_loss: float
    train_mae: float
    total_chunks: int
    payload_sha256: str


def train_and_publish_update(client: mqtt.Client, config: NodeConfig, active: ActiveCycle) -> TrainingResult:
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
        log.error("Failed to publish update chunks for cycle %s: %s", active.cycle_id, exc)
        raise RuntimeError(f"Publish failed: {exc}") from exc

    return TrainingResult(
        num_examples=len(split.x_train),
        train_loss=float(history.history["loss"][-1]),
        train_mae=float(history.history["mae"][-1]),
        total_chunks=info.total_chunks,
        payload_sha256=info.sha256,
    )
