"""The append-only JSONL audit trail of every federated cycle.

One line of JSON is appended per cycle to
``{data_dir}/metadata/cluster_{cluster_id}_rounds.jsonl``, whether or not the
cycle aggregated. This file is the primary offline record of a federation run: it
is what a reader inspects to confirm which clients participated, how much data
backed each aggregation and where the resulting model was written, without
needing MLflow or the live logs.

JSONL is used rather than a single JSON document so the record survives an
interrupted run and can be appended to across server restarts.
"""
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
    """Append one cycle's outcome record to the metadata log.

    Keys are sorted and non-ASCII characters preserved, so the file diffs cleanly
    and keeps client identifiers readable.

    Args:
        metadata_path: Target ``.jsonl`` file; parent directories are created.
        model_path: Path of the global model at the end of this cycle. Recorded
            even when ``aggregated`` is ``False``, in which case it still points
            at the previous, unchanged model.
        config: Server configuration, for the cluster id.
        cycle_id: The cycle being recorded.
        accepted: Updates that passed validation and entered aggregation.
        skipped: Updates whose client reported a non-``ok`` status, recorded with
            their error strings so failures remain diagnosable after the fact.
        aggregated: Whether aggregation actually ran. ``False`` means the cycle
            fell below ``min_clients``.
    """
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
    """Average the non-``None`` entries of a list, tolerating an empty result.

    Clients may report a status without training metrics (a skipped cycle, for
    instance), so the metric lists are sparse.

    Note this is an unweighted mean over clients, unlike the sample-weighted mean
    used for MLflow in
    :func:`lia_system.server.mlflow_tracking._weighted_mean`.

    Args:
        values: Metric values, possibly containing ``None`` entries.

    Returns:
        The arithmetic mean of the concrete values, or ``None`` if there are none.
    """
    concrete = [value for value in values if value is not None]
    if not concrete:
        return None
    return float(np.mean(concrete))
