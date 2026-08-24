"""The node's outbound control messages: ``hello`` and ``status``.

Both are JSON control messages carrying the standard envelope validated by
:func:`lia_system.shared.protocol.require_base_message`. The status message is the
more important of the two: besides reporting the cycle outcome it announces the
digest and chunk count of the weight payload, without which the server cannot
reassemble or verify this node's update.

Publication failures are logged rather than raised. A node that cannot reach the
broker has already lost the round, and crashing would only cost it the next one
too.
"""
from __future__ import annotations

import logging

import paho.mqtt.client as mqtt

from lia_system.node.models import MQTT_QOS, NodeConfig
from lia_system.shared.protocol import ARCHITECTURE, SCHEMA_VERSION, hello_topic, json_dumps, status_topic, utc_timestamp

log = logging.getLogger("node")


def short_hash(value: str | None) -> str:
    """Abbreviate a SHA-256 digest to its first 12 characters for logging.

    Args:
        value: A full hex digest, or ``None``.

    Returns:
        The truncated digest, or ``"none"``.
    """
    return value[:12] if value else "none"


def publish_hello(client: mqtt.Client, config: NodeConfig) -> None:
    """Announce this node's presence and supported architecture to the cluster.

    Sent on every connect, including reconnects. It is purely informational --
    the server does not maintain a registry and does not wait for any particular
    node -- but it makes cluster membership visible to operators and to the
    external platform monitor.

    Args:
        client: A connected MQTT client.
        config: Node configuration.
    """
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
    """Report this node's outcome for a cycle to the server.

    Every field is always present in the payload, ``null`` where inapplicable, so
    the server can parse one message shape regardless of outcome.

    Args:
        client: A connected MQTT client.
        config: Node configuration.
        cycle_id: The cycle being reported on.
        status: ``"ok"`` if weights were trained and published, ``"skipped"`` if
            the node declined the cycle (busy, unsupported architecture, or too
            little local data), ``"error"`` if it failed unexpectedly. Only
            ``"ok"`` makes the node eligible for aggregation.
        num_examples: Local training samples used. This is the node's FedAvg
            weight, so it must be accurate.
        train_loss: Final local training loss, or ``None``.
        train_mae: Final local training MAE, or ``None``.
        total_chunks: Chunk count of the published weight payload. The server
            cannot reassemble the update without it.
        payload_sha256: Digest of the published weight payload, used by the server
            to verify reassembly.
        error: Human-readable failure description when ``status`` is not ``"ok"``.
    """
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
