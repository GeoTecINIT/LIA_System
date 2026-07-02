from __future__ import annotations

import logging

import paho.mqtt.client as mqtt

from lia_system.node.models import MQTT_QOS, NodeConfig
from lia_system.shared.protocol import ARCHITECTURE, SCHEMA_VERSION, hello_topic, json_dumps, status_topic, utc_timestamp

log = logging.getLogger("node")


def short_hash(value: str | None) -> str:
    return value[:12] if value else "none"


def publish_hello(client: mqtt.Client, config: NodeConfig) -> None:
    message = {
        "schema_version": SCHEMA_VERSION,
        "cluster_id": config.cluster_id,
        "sensor_id": config.sensor_id,
        "architecture": ARCHITECTURE,
        "created_at": utc_timestamp(),
    }
    try:
        client.publish(
            hello_topic(config.cluster_id, config.sensor_id),
            json_dumps(message),
            qos=MQTT_QOS,
        )
    except Exception as exc:
        log.error("Failed to publish hello: %s", exc)
        return
    log.info(
        "Published hello sensor=%s cluster=%s topic=%s",
        config.sensor_id,
        config.cluster_id,
        hello_topic(config.cluster_id, config.sensor_id),
    )


def publish_status(
    client: mqtt.Client,
    config: NodeConfig,
    cycle_id: str,
    status: str,
    *,
    num_examples: int = 0,
    train_loss: float | None = None,
    train_mae: float | None = None,
    total_chunks: int | None = None,
    payload_sha256: str | None = None,
    error: str | None = None,
) -> None:
    message = {
        "schema_version": SCHEMA_VERSION,
        "cluster_id": config.cluster_id,
        "cycle_id": cycle_id,
        "sensor_id": config.sensor_id,
        "status": status,
        "num_examples": num_examples,
        "train_loss": train_loss,
        "train_mae": train_mae,
        "total_chunks": total_chunks,
        "payload_sha256": payload_sha256,
        "error": error,
        "created_at": utc_timestamp(),
    }
    try:
        client.publish(
            status_topic(config.cluster_id, cycle_id, config.sensor_id),
            json_dumps(message),
            qos=MQTT_QOS,
        )
    except Exception as exc:
        log.error("Failed to publish status for cycle %s: %s", cycle_id, exc)
        return
    log.info(
        "Published status cycle=%s status=%s samples=%s loss=%s mae=%s chunks=%s sha=%s error=%s",
        cycle_id,
        status,
        num_examples,
        train_loss,
        train_mae,
        total_chunks,
        short_hash(payload_sha256),
        error,
    )
