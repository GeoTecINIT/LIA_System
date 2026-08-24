"""Construction and publication of the server's outbound MQTT messages.

The server broadcasts a model twice per cycle: once at the start, as the global
model clients should train from, and once at the end, as the aggregated result.
Both follow the same two-part pattern -- a JSON control message announcing the
payload's digest, size and chunk count, then the binary chunks themselves. See
:mod:`lia_system.shared.weights_codec` for why the announcement comes first.
"""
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
    """Abbreviate a SHA-256 digest for log output.

    Args:
        value: A full hex digest, or ``None``.

    Returns:
        The first 12 characters, or ``"none"`` when there is no digest. Enough to
        correlate an announcement with its payload in the logs without making
        every line unreadable.
    """
    return value[:12] if value else "none"


def publish_cycle(client: mqtt.Client, config: ServerConfig, model: Model, cycle_id: str) -> None:
    """Announce a new cycle and broadcast the global model to all clients.

    Publishes the ``start`` control message first, then every chunk of the
    serialized weights. The message also carries the training hyperparameters the
    clients must use (``local_epochs``, ``batch_size``), so the server -- not the
    client -- decides them, and a ``deadline_at`` derived from
    ``round_timeout_seconds`` so a client can tell whether it is still worth
    reporting.

    Clients tolerate chunks that overtake the announcement, so no ordering
    guarantee is required between the two publishes.

    Args:
        client: A connected MQTT client.
        config: Server configuration, supplying cluster id and hyperparameters.
        model: The current global model.
        cycle_id: Identifier of the cycle being started.
    """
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
    """Broadcast the freshly aggregated model on the cycle's aggregated topics.

    Uses the same announce-then-chunk pattern as :func:`publish_cycle` but on the
    ``aggregated/*`` topics, which clients treat differently: an aggregated model
    is saved for local inference rather than used as the starting point for
    training. Carries no hyperparameters, since it does not initiate any work,
    and is tagged ``"source": "aggregated_model"``.

    Args:
        client: A connected MQTT client.
        config: Server configuration.
        model: The model produced by aggregation.
        cycle_id: The cycle whose aggregation produced this model.
    """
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
