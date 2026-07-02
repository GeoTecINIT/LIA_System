from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from lia_system.shared.model import FEATURES, FORECAST_HORIZON, TEMP_MAX, TEMP_MIN, TIME_STEPS


@dataclass(frozen=True)
class LocalSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def build_scaler() -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(np.array([[TEMP_MIN], [TEMP_MAX]], dtype=np.float32))
    return scaler


def build_temporal_features(timestamps: pd.Series) -> np.ndarray:
    timestamps = pd.to_datetime(timestamps)
    hour = timestamps.dt.hour
    weekday = timestamps.dt.dayofweek
    month = timestamps.dt.month
    return np.column_stack(
        [
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7),
            np.sin(2 * np.pi * (month - 1) / 12),
            np.cos(2 * np.pi * (month - 1) / 12),
        ]
    ).astype(np.float32)


def create_sequences(
    temps_normalized: np.ndarray,
    temporal_features: np.ndarray,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    target_offset = TIME_STEPS + FORECAST_HORIZON - 1
    starts = range(0, len(temps_normalized) - target_offset, stride)
    x_values: list[np.ndarray] = []
    y_values: list[np.float32] = []

    for start in starts:
        end = start + TIME_STEPS
        target_idx = start + target_offset
        combined = np.column_stack(
            [
                temps_normalized[start:end],
                temporal_features[start:end],
            ]
        )
        x_values.append(combined)
        y_values.append(temps_normalized[target_idx])

    if not x_values:
        return (
            np.empty((0, TIME_STEPS, FEATURES), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.asarray(x_values, dtype=np.float32), np.asarray(y_values, dtype=np.float32)


def load_sensor_frame(db_path: Path, max_readings: int = 0) -> pd.DataFrame:
    if not db_path.exists():
        raise ValueError(f"SQLite database not found: {db_path}")

    table_name, value_column = _resolve_readings_table(db_path)
    if max_readings > 0:
        query = """
            SELECT timestamp, value
            FROM (
                SELECT timestamp, {value_column} AS value
                FROM {table_name}
                ORDER BY timestamp DESC
                LIMIT ?
            )
            ORDER BY timestamp ASC
        """.format(table_name=table_name, value_column=value_column)
        params: tuple[int, ...] = (max_readings,)
    else:
        query = f"SELECT timestamp, {value_column} AS value FROM {table_name} ORDER BY timestamp ASC"
        params = ()

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if df.empty:
        raise ValueError("SQLite database has no training readings.")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.dropna(subset=["timestamp", "value"]).sort_values("timestamp").reset_index(drop=True)
    if len(df) < TIME_STEPS + FORECAST_HORIZON + 5:
        raise ValueError(
            "Not enough readings for training: "
            f"need at least {TIME_STEPS + FORECAST_HORIZON + 5}, got {len(df)}."
        )
    return df


def _resolve_readings_table(db_path: Path) -> tuple[str, str]:
    with sqlite3.connect(db_path) as conn:
        table_names = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }

    if "sensor_readings" in table_names:
        return "sensor_readings", "value"
    if "lecturas" in table_names:
        return "lecturas", "temperatura"
    raise ValueError("SQLite database has no supported sensor readings table.")


def load_local_split(
    db_path: Path,
    test_ratio: float = 0.20,
    stride: int = 1,
    max_readings: int = 0,
) -> LocalSplit:
    df = load_sensor_frame(db_path, max_readings=max_readings)
    scaler = build_scaler()
    temps = df["value"].to_numpy(dtype=np.float32).reshape(-1, 1)
    temps_normalized = scaler.transform(temps).flatten().astype(np.float32)
    temporal_features = build_temporal_features(df["timestamp"])
    x_all, y_all = create_sequences(temps_normalized, temporal_features, stride=stride)

    if len(x_all) < 2:
        raise ValueError("Not enough valid sequences for a train/test split.")

    split_idx = max(1, int((1.0 - test_ratio) * len(x_all)))
    if split_idx >= len(x_all):
        split_idx = len(x_all) - 1

    return LocalSplit(
        x_train=x_all[:split_idx],
        y_train=y_all[:split_idx],
        x_test=x_all[split_idx:],
        y_test=y_all[split_idx:],
    )
