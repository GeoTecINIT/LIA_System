"""Persistence of the aggregated global model received from the server.

After each successful aggregation the server broadcasts the new global model on
the ``aggregated/*`` topics. A node stores it at ``LOCAL_MODEL_PATH`` purely for
local inference: this is the model the node would use to actually forecast, and it
embodies what the whole federation learned rather than only this node's data.

It is deliberately *not* used as the starting point for the next round of
training. The next cycle's ``start`` message ships its own global weights, which
keeps the server the single source of truth for what is being trained.
"""
from __future__ import annotations

import logging

from lia_system.node.models import EXPORT_TFLITE, LOCAL_MODEL_PATH, AggregatedModelDownload
from lia_system.node.publisher import short_hash
from lia_system.shared.model import build_model, save_model
from lia_system.shared.tflite_export import export_tflite_best_effort
from lia_system.shared.weights_codec import deserialize_weights

log = logging.getLogger("node")


def save_aggregated_model(download: AggregatedModelDownload) -> None:
    """Reassemble, verify and save a received aggregated model.

    Overwrites whatever local model is at ``LOCAL_MODEL_PATH``, including one this
    node saved after its own training -- the federated model supersedes the purely
    local one.

    Args:
        download: A download whose chunks are complete and whose announced
            ``total_chunks`` and ``payload_sha256`` are known.

    Raises:
        ValueError: From
            :meth:`~lia_system.shared.weights_codec.ChunkBuffer.assemble` if the
            payload is incomplete or its digest does not match.
    """
    payload = download.chunks.assemble(download.total_chunks, download.payload_sha256)
    weights = deserialize_weights(payload)
    model = build_model()
    model.set_weights(weights)
    save_model(model, LOCAL_MODEL_PATH)
    log.info(
        "Saved aggregated model for inference cycle=%s path=%s payload_bytes=%s layers=%s sha=%s",
        download.cycle_id,
        LOCAL_MODEL_PATH,
        len(payload),
        len(weights),
        short_hash(download.payload_sha256),
    )
    if EXPORT_TFLITE:
        export_tflite_best_effort(model, LOCAL_MODEL_PATH.with_suffix(".tflite"))
