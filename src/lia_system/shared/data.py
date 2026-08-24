"""Local training-data pipeline: SQLite readings to supervised GRU sequences.

Every federated client owns a private SQLite database of sensor readings and never
shares it. This module turns that database into the ``(X, y)`` arrays the shared
GRU consumes, applying the preprocessing that all clients must perform identically
for their locally trained weights to remain mutually averageable.

The pipeline is: read rows (:func:`load_sensor_frame`) -> normalize temperatures
against a fixed physical range (:func:`build_scaler`) -> add cyclical time
encodings (:func:`build_temporal_features`) -> cut sliding windows
(:func:`create_sequences`) -> split chronologically (:func:`load_local_split`).

See ``docs/data-and-model.md`` for the full description, including the accepted
database schemas.
"""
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
    """A client's local train/test split, ready to feed to Keras.

    Attributes:
        x_train: Training inputs, shape ``(n_train, TIME_STEPS, FEATURES)``.
        y_train: Training targets, shape ``(n_train,)``, normalized to ``[0, 1]``.
        x_test: Held-out inputs, shape ``(n_test, TIME_STEPS, FEATURES)``.
        y_test: Held-out targets, shape ``(n_test,)``.
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def build_scaler() -> MinMaxScaler:
    """Build the min-max scaler that maps temperatures into ``[0, 1]``.

    The scaler is fitted on the constant physical interval
    ``[TEMP_MIN, TEMP_MAX]`` and **never on the client's own data**. This is a
    federated-learning correctness requirement, not an oversight: if each client
    normalized against its local minimum and maximum, identical raw temperatures
    would map to different network inputs at different sites, the clients would be
    fitting mutually inconsistent functions, and averaging their weights would be
    meaningless. A fixed shared range keeps every client's input space identical.

    Returns:
        A fitted :class:`~sklearn.preprocessing.MinMaxScaler` for single-column
        temperature data.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(np.array([[TEMP_MIN], [TEMP_MAX]], dtype=np.float32))
    return scaler


def build_temporal_features(timestamps: pd.Series) -> np.ndarray:
    """Encode timestamps as six cyclical (sine/cosine) calendar features.

    Hour-of-day, day-of-week and month are each encoded as a sine/cosine pair
    rather than as a raw integer. A raw encoding would put 23:00 and 00:00 at
    opposite ends of the input range even though they are one hour apart; the
    sin/cos pair places them adjacent on a circle, so the model can learn
    behaviour that wraps around midnight, the weekend, or the turn of the year
    without discontinuities.

    Args:
        timestamps: Reading timestamps, in any form
            :func:`pandas.to_datetime` accepts.

    Returns:
        A ``float32`` array of shape ``(len(timestamps), 6)``, column-ordered as
        ``[sin/cos hour, sin/cos weekday, sin/cos month]``. Together with the
        normalized temperature this makes up the ``FEATURES`` input channels.
    """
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
            # month is 1-based, so shift to 0..11 before mapping onto the circle.
            np.sin(2 * np.pi * (month - 1) / 12),
            np.cos(2 * np.pi * (month - 1) / 12),
        ]
    ).astype(np.float32)


def create_sequences(
    temps_normalized: np.ndarray,
    temporal_features: np.ndarray,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut a continuous reading series into supervised sliding windows.

    Each sample pairs a window of ``TIME_STEPS`` consecutive readings with the
    single reading ``FORECAST_HORIZON`` steps beyond the end of that window. With
    a window occupying indices ``[start, start + TIME_STEPS)``, the last observed
    index is ``start + TIME_STEPS - 1``, so the target sits ``FORECAST_HORIZON``
    further on at ``start + TIME_STEPS + FORECAST_HORIZON - 1`` -- the
    ``target_offset`` below. The loop stops early enough that this index always
    exists.

    ``stride`` subsamples the window starts. Consecutive windows overlap in
    ``TIME_STEPS - 1`` readings and are therefore extremely redundant; a stride
    above 1 cuts training time and memory roughly proportionally at little cost in
    accuracy. Nodes set it from ``TRAINING_STRIDE``.

    Args:
        temps_normalized: Normalized temperatures, shape ``(n,)``.
        temporal_features: Cyclical time features, shape ``(n, FEATURES - 1)``,
            row-aligned with ``temps_normalized``.
        stride: Step between successive window starts.

    Returns:
        A tuple ``(x, y)`` where ``x`` has shape
        ``(n_windows, TIME_STEPS, FEATURES)`` and ``y`` has shape
        ``(n_windows,)``. Both are empty (but correctly shaped) when the series is
        too short to yield a single window.
    """
    target_offset = TIME_STEPS + FORECAST_HORIZON - 1
    starts = range(0, len(temps_normalized) - target_offset, stride)
    x_values: list[np.ndarray] = []
    y_values: list[np.float32] = []

    for start in starts:
        end = start + TIME_STEPS
        target_idx = start + target_offset
        # Temperature occupies channel 0; the six time encodings follow it.
        combined = np.column_stack(
            [
                temps_normalized[start:end],
                temporal_features[start:end],
            ]
        )
        x_values.append(combined)
        y_values.append(temps_normalized[target_idx])

    if not x_values:
        # Return correctly shaped empties so callers can check len() without
        # having to special-case a ragged result.
        return (
            np.empty((0, TIME_STEPS, FEATURES), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.asarray(x_values, dtype=np.float32), np.asarray(y_values, dtype=np.float32)


def load_sensor_frame(db_path: Path, max_readings: int = 0) -> pd.DataFrame:
    """Read, clean and chronologically sort a client's sensor readings.

    Supports both the preferred ``sensor_readings(timestamp, value)`` schema and
    the legacy ``lecturas(timestamp, temperatura)`` one; see
    :func:`_resolve_readings_table`.

    Args:
        db_path: Path to the client's SQLite database.
        max_readings: If positive, keep only the ``max_readings`` most recent rows
            (selected newest-first, then re-sorted ascending so the series stays
            chronological). ``0`` means read the whole table.

    Returns:
        A DataFrame with a datetime ``timestamp`` column and a float ``value``
        column, sorted ascending with rows missing either field dropped.

    Raises:
        ValueError: If the database file is absent, contains no supported
            readings table, is empty, or holds fewer than
            ``TIME_STEPS + FORECAST_HORIZON + 5`` rows -- the minimum from which a
            usable train/test split can be cut.
    """
    if not db_path.exists():
        raise ValueError(f"SQLite database not found: {db_path}")

    table_name, value_column = _resolve_readings_table(db_path)
    if max_readings > 0:
        # Take the newest rows in the sub-query, then re-sort ascending: the model
        # needs a forward-in-time series, but "most recent N" needs a DESC LIMIT.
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
    """Detect which readings table a database uses.

    ``sensor_readings`` is the documented schema and takes precedence. The Spanish
    ``lecturas(timestamp, temperatura)`` table is the historical schema from the
    original deployment and stays supported so existing sensor databases keep
    working unchanged.

    Args:
        db_path: Path to the SQLite database to inspect.

    Returns:
        A ``(table_name, value_column)`` pair to interpolate into a query.

    Raises:
        ValueError: If neither supported table is present.
    """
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
    """Run the full pipeline and return a client's train/test split.

    The split is **chronological, not shuffled**: the last ``test_ratio`` of the
    windows are held out. Shuffling would leak future readings into the training
    set through the heavy overlap between neighbouring windows and produce
    meaningless validation numbers.

    Args:
        db_path: Path to the client's SQLite database.
        test_ratio: Fraction of windows to hold out, taken from the end.
        stride: Window-start stride, forwarded to :func:`create_sequences`.
        max_readings: Row cap, forwarded to :func:`load_sensor_frame`.

    Returns:
        The populated :class:`LocalSplit`.

    Raises:
        ValueError: Propagated from :func:`load_sensor_frame` for unusable
            databases, or raised here if fewer than two windows could be cut.
    """
    df = load_sensor_frame(db_path, max_readings=max_readings)
    scaler = build_scaler()
    temps = df["value"].to_numpy(dtype=np.float32).reshape(-1, 1)
    temps_normalized = scaler.transform(temps).flatten().astype(np.float32)
    temporal_features = build_temporal_features(df["timestamp"])
    x_all, y_all = create_sequences(temps_normalized, temporal_features, stride=stride)

    if len(x_all) < 2:
        raise ValueError("Not enough valid sequences for a train/test split.")

    # Clamp so that both sides of the split always hold at least one window,
    # whatever test_ratio and the window count conspire to produce.
    split_idx = max(1, int((1.0 - test_ratio) * len(x_all)))
    if split_idx >= len(x_all):
        split_idx = len(x_all) - 1

    return LocalSplit(
        x_train=x_all[:split_idx],
        y_train=y_all[:split_idx],
        x_test=x_all[split_idx:],
        y_test=y_all[split_idx:],
    )
