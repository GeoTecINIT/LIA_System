from __future__ import annotations

import logging

from lia_system.node.models import EXPORT_TFLITE, LOCAL_MODEL_PATH, AggregatedModelDownload
from lia_system.node.publisher import short_hash
from lia_system.shared.model import build_model, save_model
from lia_system.shared.tflite_export import export_tflite_best_effort
from lia_system.shared.weights_codec import deserialize_weights

log = logging.getLogger("node")


def save_aggregated_model(download: AggregatedModelDownload) -> None:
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
