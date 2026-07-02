from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from lia_system.server.models import ClientUpdate, ServerConfig
from lia_system.shared.protocol import utc_timestamp

log = logging.getLogger("server")


def write_cycle_metadata(
    metadata_path: Path,
    model_path: Path,
    config: ServerConfig,
    cycle_id: str,
    accepted: list[ClientUpdate],
    skipped: list[ClientUpdate],
    aggregated: bool,
) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "cycle_id": cycle_id,
        "cluster_id": config.cluster_id,
        "finished_at": utc_timestamp(),
        "aggregated": aggregated,
        "accepted_clients": [update.sensor_id for update in accepted],
        "skipped_clients": [
            {"sensor_id": update.sensor_id, "status": update.status, "error": update.error}
            for update in skipped
        ],
        "samples": int(sum(update.num_examples for update in accepted)),
        "mean_train_loss": mean_optional([update.train_loss for update in accepted]),
        "mean_train_mae": mean_optional([update.train_mae for update in accepted]),
        "model_path": str(model_path),
    }
    with metadata_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    log.info("Wrote cycle metadata to %s", metadata_path)


def mean_optional(values: list[float | None]) -> float | None:
    concrete = [value for value in values if value is not None]
    if not concrete:
        return None
    return float(np.mean(concrete))
