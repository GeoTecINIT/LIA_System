"""Tests for the local training-data pipeline.

Two concerns. First, schema compatibility: both the current
``sensor_readings`` table and the legacy Spanish ``lecturas`` table must load
identically, so existing sensor databases keep working. Second, that unusable
data produces a clear, specific error -- a node reports these messages back to the
server as its ``skipped`` reason, so they are user-facing diagnostics rather than
internal detail.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from lia_system.shared.data import load_local_split, load_sensor_frame
from lia_system.shared.model import FEATURES, FORECAST_HORIZON, TIME_STEPS


def _rows(count: int) -> list[tuple[str, float]]:
    """Build a linearly increasing reading series at 10-minute spacing.

    Args:
        count: Number of readings to generate.

    Returns:
        ``(timestamp, value)`` tuples ready for ``executemany``.
    """
    start = datetime(2026, 6, 1, 0, 0, 0)
    return [
        ((start + timedelta(minutes=10 * index)).strftime("%Y-%m-%d %H:%M:%S"), 15.0 + index * 0.1)
        for index in range(count)
    ]


def _minimum_training_rows(extra: int = 6) -> int:
    """Return a row count at or above the pipeline's training minimum.

    Derived from the model constants rather than hard-coded, so changing
    ``TIME_STEPS`` or ``FORECAST_HORIZON`` does not silently invalidate the tests.

    Args:
        extra: Rows beyond ``TIME_STEPS + FORECAST_HORIZON``. The default of 6
            clears the pipeline's ``+5`` margin by one.
    """
    return TIME_STEPS + FORECAST_HORIZON + extra


def test_load_sensor_frame_reads_neutral_sensor_readings_schema(tmp_path: Path) -> None:
    """The documented ``sensor_readings`` schema loads into the canonical frame."""
    db_path = tmp_path / "sensor_history.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE sensor_readings (timestamp TIMESTAMP PRIMARY KEY, value REAL)")
        conn.executemany("INSERT INTO sensor_readings(timestamp, value) VALUES (?, ?)", _rows(_minimum_training_rows()))

    df = load_sensor_frame(db_path)

    assert list(df.columns) == ["timestamp", "value"]
    assert len(df) == _minimum_training_rows()


def test_load_sensor_frame_reads_legacy_lecturas_schema(tmp_path: Path) -> None:
    """The legacy ``lecturas``/``temperatura`` schema still loads.

    Backward-compatibility guarantee for sensor databases created before the
    rename: the frame is normalized to the same ``timestamp``/``value`` columns,
    so nothing downstream needs to know which schema it came from.
    """
    db_path = tmp_path / "sensor_history.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE lecturas (timestamp TIMESTAMP PRIMARY KEY, temperatura REAL)")
        conn.executemany("INSERT INTO lecturas(timestamp, temperatura) VALUES (?, ?)", _rows(_minimum_training_rows()))

    df = load_sensor_frame(db_path)

    assert list(df.columns) == ["timestamp", "value"]
    assert len(df) == _minimum_training_rows()


def test_load_sensor_frame_empty_database_raises_clear_error(tmp_path: Path) -> None:
    """A correctly-shaped but empty table raises a specific, actionable error."""
    db_path = tmp_path / "sensor_history.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE sensor_readings (timestamp TIMESTAMP PRIMARY KEY, value REAL)")

    with pytest.raises(ValueError, match="no training readings"):
        load_sensor_frame(db_path)


def test_load_sensor_frame_insufficient_readings_raises_clear_error(tmp_path: Path) -> None:
    """Too few readings raise before training rather than failing inside Keras.

    A freshly created node is in exactly this state, so the message must say what
    is wrong: it is what the node reports as its ``skipped`` reason.
    """
    db_path = tmp_path / "sensor_history.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE sensor_readings (timestamp TIMESTAMP PRIMARY KEY, value REAL)")
        conn.executemany("INSERT INTO sensor_readings(timestamp, value) VALUES (?, ?)", _rows(10))

    with pytest.raises(ValueError, match="Not enough readings"):
        load_sensor_frame(db_path)


def test_load_local_split_produces_expected_shapes(tmp_path: Path) -> None:
    """The split's arrays match the shape the shared GRU expects.

    ``(TIME_STEPS, FEATURES)`` per sample is the model's input signature, so a
    mismatch here would fail at ``model.fit`` on every node. Both sides of the
    split must be non-empty, which is what the index clamping in
    :func:`load_local_split` guarantees for short series.
    """
    db_path = tmp_path / "sensor_history.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE sensor_readings (timestamp TIMESTAMP PRIMARY KEY, value REAL)")
        conn.executemany("INSERT INTO sensor_readings(timestamp, value) VALUES (?, ?)", _rows(_minimum_training_rows(20)))

    split = load_local_split(db_path, test_ratio=0.25, stride=2)

    assert split.x_train.shape[1:] == (TIME_STEPS, FEATURES)
    assert split.x_test.shape[1:] == (TIME_STEPS, FEATURES)
    assert split.y_train.ndim == 1
    assert split.y_test.ndim == 1
    assert len(split.x_train) > 0
    assert len(split.x_test) > 0
