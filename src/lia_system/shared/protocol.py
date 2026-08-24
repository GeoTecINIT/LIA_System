"""The MQTT wire contract: topic names, JSON envelopes and validation.

Every message exchanged between the aggregation server and its client nodes is
named and framed here, so this module is the single authority on the protocol.
Both roles import it; neither builds a topic string by hand.

All topics live under the cluster-scoped prefix ``fl/{cluster_id}/``, which is what
lets several independent federations share one broker. Two payload encodings are
in use:

* **JSON control messages** -- ``hello``, ``start``, ``aggregated/start`` and
  ``status``. Encoded with :func:`json_dumps`, and required to carry the
  ``schema_version`` / ``cluster_id`` / ``cycle_id`` envelope checked by
  :func:`require_base_message`.
* **Raw binary chunks** -- the model weight payloads, sliced by
  :mod:`lia_system.shared.weights_codec` and published one chunk per topic with
  the chunk index as the final topic segment.

``docs/protocol.md`` documents every topic and message field in full.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

# Wire-format version. Receivers reject anything that does not match exactly (see
# require_base_message), so bump this only for a breaking envelope change and
# upgrade every server and node in a cluster together.
SCHEMA_VERSION = 1

# Model family advertised in control messages. Nodes refuse cycles whose
# architecture they do not implement, which stops a node from averaging weights
# into a model it does not share.
ARCHITECTURE = "gru"


@dataclass(frozen=True)
class MqttSettings:
    """Broker connection parameters.

    Attributes:
        host: Broker hostname or IP address.
        port: Broker TCP port.
        qos: MQTT quality-of-service level to publish and subscribe with.
    """

    host: str
    port: int
    qos: int


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO-8601 ``...Z`` string.

    Used for the ``created_at`` / ``finished_at`` fields of control messages and
    metadata records, so that all recorded times are comparable regardless of the
    local timezone of the host that produced them.

    Returns:
        A timestamp such as ``"2026-08-25T14:03:07Z"``, second resolution.
    """
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_cycle_id(cluster_id: str) -> str:
    """Mint a unique identifier for a federated training cycle.

    Combines the cluster id, a UTC timestamp and a random suffix. The timestamp
    makes cycle ids sort chronologically and stay human-readable in logs; the
    random suffix guarantees uniqueness even if a server restarts within the same
    second, so a restarted server can never collide with its own previous cycle
    and collect stale client updates.

    Args:
        cluster_id: Identifier of the cluster starting the cycle.

    Returns:
        An id of the form ``"{cluster_id}-{YYYYMMDDHHMMSS}-{8 hex chars}"``.
    """
    return f"{cluster_id}-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def json_dumps(payload: dict[str, Any]) -> bytes:
    """Serialize a control message to compact, deterministic UTF-8 JSON.

    Separators are minimized and keys sorted so that identical content always
    yields identical bytes, which keeps message sizes small and payloads
    reproducible across runs.

    Args:
        payload: The message body.

    Returns:
        The encoded bytes, ready to publish.
    """
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def json_loads(payload: bytes) -> dict[str, Any]:
    """Decode a control message and assert it is a JSON object.

    Args:
        payload: Raw MQTT payload bytes.

    Returns:
        The decoded message as a dictionary.

    Raises:
        ValueError: If the payload decodes to something other than an object.
        json.JSONDecodeError: If the payload is not valid JSON.
        UnicodeDecodeError: If the payload is not valid UTF-8.
    """
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object payload.")
    return value


def hello_topic(cluster_id: str, sensor_id: str) -> str:
    """Topic a node announces itself on after connecting (node -> server)."""
    return f"fl/{cluster_id}/clients/{sensor_id}/hello"


def start_topic(cluster_id: str, cycle_id: str) -> str:
    """Topic announcing a new cycle and its global model metadata (server -> nodes)."""
    return f"fl/{cluster_id}/cycles/{cycle_id}/start"


def model_chunk_topic(cluster_id: str, cycle_id: str, chunk_index: int) -> str:
    """Topic carrying one binary chunk of the global model (server -> nodes)."""
    return f"fl/{cluster_id}/cycles/{cycle_id}/model/{chunk_index}"


def aggregated_start_topic(cluster_id: str, cycle_id: str) -> str:
    """Topic announcing the post-aggregation model's metadata (server -> nodes)."""
    return f"fl/{cluster_id}/cycles/{cycle_id}/aggregated/start"


def aggregated_model_chunk_topic(cluster_id: str, cycle_id: str, chunk_index: int) -> str:
    """Topic carrying one binary chunk of the aggregated model (server -> nodes)."""
    return f"fl/{cluster_id}/cycles/{cycle_id}/aggregated/model/{chunk_index}"


def update_chunk_topic(cluster_id: str, cycle_id: str, sensor_id: str, chunk_index: int) -> str:
    """Topic carrying one binary chunk of a node's local update (node -> server)."""
    return f"fl/{cluster_id}/cycles/{cycle_id}/clients/{sensor_id}/update/{chunk_index}"


def status_topic(cluster_id: str, cycle_id: str, sensor_id: str) -> str:
    """Topic carrying a node's cycle outcome and update metadata (node -> server)."""
    return f"fl/{cluster_id}/cycles/{cycle_id}/clients/{sensor_id}/status"


def start_subscription(cluster_id: str) -> str:
    """Wildcard subscription a node uses to hear about any new cycle."""
    return f"fl/{cluster_id}/cycles/+/start"


def model_subscription(cluster_id: str) -> str:
    """Wildcard subscription a node uses to receive global model chunks."""
    return f"fl/{cluster_id}/cycles/+/model/+"


def aggregated_start_subscription(cluster_id: str) -> str:
    """Wildcard subscription a node uses to hear aggregated-model announcements."""
    return f"fl/{cluster_id}/cycles/+/aggregated/start"


def aggregated_model_subscription(cluster_id: str) -> str:
    """Wildcard subscription a node uses to receive aggregated model chunks."""
    return f"fl/{cluster_id}/cycles/+/aggregated/model/+"


def server_log_topic(cluster_id: str) -> str:
    """Topic reserved for streaming server logs to an external monitor."""
    return f"fl/{cluster_id}/server/logs"


def node_log_topic(cluster_id: str, sensor_id: str) -> str:
    """Topic reserved for streaming a node's logs to an external monitor."""
    return f"fl/{cluster_id}/clients/{sensor_id}/logs"


def server_updates_subscription(cluster_id: str) -> str:
    """Wildcard subscription the server uses to collect all clients' update chunks."""
    return f"fl/{cluster_id}/cycles/+/clients/+/update/+"


def server_status_subscription(cluster_id: str) -> str:
    """Wildcard subscription the server uses to collect all clients' status messages."""
    return f"fl/{cluster_id}/cycles/+/clients/+/status"


def parse_topic(topic: str) -> list[str]:
    """Split an MQTT topic into its segments.

    Handlers dispatch on segment count and position -- for example a client update
    chunk is the 8-segment form ``fl/{cluster}/cycles/{cycle}/clients/{sensor}/update/{i}``.

    Args:
        topic: The full topic string.

    Returns:
        The ``/``-separated segments, in order.
    """
    return topic.split("/")


def require_base_message(message: dict[str, Any], cluster_id: str, cycle_id: str | None = None) -> None:
    """Validate the common envelope of a JSON control message.

    Because subscriptions use wildcards, a receiver can be handed messages from
    another cluster, another cycle, or an incompatible protocol version. This
    check rejects all three before any payload field is trusted.

    Args:
        message: The decoded control message.
        cluster_id: The cluster the receiver belongs to.
        cycle_id: The cycle the message is expected to concern. ``None`` skips the
            cycle check, which is what cycle-agnostic messages such as ``hello``
            need.

    Raises:
        ValueError: If ``schema_version`` does not match :data:`SCHEMA_VERSION`,
            or the message belongs to another cluster or cycle.
    """
    if message.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported schema_version.")
    if message.get("cluster_id") != cluster_id:
        raise ValueError("Message belongs to another cluster.")
    if cycle_id is not None and message.get("cycle_id") != cycle_id:
        raise ValueError("Message belongs to another cycle.")
