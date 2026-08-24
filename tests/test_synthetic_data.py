"""Tests for the synthetic sensor-history generator.

The generator is what makes the demo and the published experiments runnable
without real sensor deployments, so its output must match the schema the
federated nodes read.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from lia_system.examples.generate_synthetic_data import generate_sensor_history


def test_generate_sensor_history_writes_sqlite_databases(tmp_path: Path) -> None:
    """Each sensor gets its own database with the expected schema and row count.

    Checks the per-sensor directory layout the Docker Compose demo bind-mounts,
    and the exact ``sensor_readings(timestamp, value)`` column set that
    :func:`lia_system.shared.data.load_sensor_frame` requires. 160 readings is
    just above the 155-row training minimum, so the output is usable.
    """
    generate_sensor_history(
        output_dir=tmp_path,
        sensor_ids=["client-1", "client-2"],
        readings=160,
        interval_minutes=10,
        seed=7,
    )

    for sensor_id in ["client-1", "client-2"]:
        db_path = tmp_path / sensor_id / "sensor_history.db"
        assert db_path.exists()
        with sqlite3.connect(db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0]
            columns = [row[1] for row in conn.execute("PRAGMA table_info(sensor_readings)")]

        assert count == 160
        assert columns == ["timestamp", "value"]
