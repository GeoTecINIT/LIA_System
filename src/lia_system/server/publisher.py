from __future__ import annotations

import logging
import time

import paho.mqtt.client as mqtt
from keras import Model

from lia_system.server.models import MQTT_MAX_PAYLOAD_BYTES, MQTT_QOS, ServerConfig
from lia_system.shared.protocol import (
    ARCHITECTURE,
    SCHEMA_VERSION,
    aggregated_model_chunk_topic,
    aggregated_start_topic,
    json_dumps,
    model_chunk_topic,
    start_topic,
    utc_timestamp,
)
from lia_system.shared.weights_codec import payload_info, serialize_weights, split_payload

log = logging.getLogger("server")


def short_hash(value: str | None) -> str:
    return value[:12] if value else "none"


def publish_cycle(client: mqtt.Client, config: ServerConfig, model: Model, cycle_id: str) -> None:
    payload = serialize_weights(model.get_weights())
    info = payload_info(payload, MQTT_MAX_PAYLOAD_BYTES)
    deadline = time.time() + config.round_timeout_seconds
    start_message = {
        "schema_version": SCHEMA_VERSION,
        "cluster_id": config.cluster_id,
        "cycle_id": cycle_id,
        "architecture": ARCHITECTURE,
        "local_epochs": config.local_epochs,
        "batch_size": config.batch_size,
        "created_at": utc_timestamp(),
        "deadline_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline)),
        "total_chunks": info.total_chunks,
        "payload_sha256": info.sha256,
        "payload_size_bytes": info.size_bytes,
    }
    log.info(
        "Publishing cycle %s payload_bytes=%s chunks=%s sha=%s deadline=%s",
        cycle_id,
        info.size_bytes,
        info.total_chunks,
        short_hash(info.sha256),
        start_message["deadline_at"],
    )
    client.publish(start_topic(config.cluster_id, cycle_id), json_dumps(start_message), qos=MQTT_QOS)
    for index, chunk in enumerate(split_payload(payload, MQTT_MAX_PAYLOAD_BYTES)):
        client.publish(model_chunk_topic(config.cluster_id, cycle_id, index), chunk, qos=MQTT_QOS)
        log.debug("Published model chunk cycle=%s chunk=%s size=%s bytes", cycle_id, index, len(chunk))


def publish_aggregated_model(client: mqtt.Client, config: ServerConfig, model: Model, cycle_id: str) -> None:
    payload = serialize_weights(model.get_weights())
    info = payload_info(payload, MQTT_MAX_PAYLOAD_BYTES)
    message = {
        "schema_version": SCHEMA_VERSION,
        "cluster_id": config.cluster_id,
        "cycle_id": cycle_id,
        "architecture": ARCHITECTURE,
        "created_at": utc_timestamp(),
        "total_chunks": info.total_chunks,
        "payload_sha256": info.sha256,
        "payload_size_bytes": info.size_bytes,
        "source": "aggregated_model",
    }
    log.info(
        "Publishing aggregated model cycle=%s payload_bytes=%s chunks=%s sha=%s",
        cycle_id,
        info.size_bytes,
        info.total_chunks,
        short_hash(info.sha256),
    )
    client.publish(
        aggregated_start_topic(config.cluster_id, cycle_id),
        json_dumps(message),
        qos=MQTT_QOS,
    )
    for index, chunk in enumerate(split_payload(payload, MQTT_MAX_PAYLOAD_BYTES)):
        client.publish(
            aggregated_model_chunk_topic(config.cluster_id, cycle_id, index),
            chunk,
            qos=MQTT_QOS,
        )
        log.debug("Published aggregated chunk cycle=%s chunk=%s size=%s bytes", cycle_id, index, len(chunk))
