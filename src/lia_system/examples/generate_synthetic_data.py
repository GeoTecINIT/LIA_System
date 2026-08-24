"""Generate synthetic SQLite sensor histories for the demo and for testing.

Produces one database per simulated sensor, in the ``sensor_readings`` schema the
federated nodes expect, so the whole system can be exercised without real sensor
data.

The signal is a deliberately simple model of ambient temperature: a constant base
level, a daily cycle, a slower multi-week drift, and Gaussian noise. Each sensor
gets its own phase offset and constant bias, which makes the clients' local data
distributions related but **not** identical. That heterogeneity is the point --
federated averaging over sensors with identical data would demonstrate nothing.

Generation is fully deterministic for a given ``--seed``, so a reported experiment
can be reproduced exactly. See ``docs/reproducibility.md``.

Run with::

    python -m lia_system.examples.generate_synthetic_data --output-dir examples/data
"""
from __future__ import annotations

import argparse
import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from random import Random


def generate_sensor_history(
    output_dir: Path,
    sensor_ids: list[str],
    readings: int,
    interval_minutes: int,
    seed: int,
) -> None:
    """Write one synthetic SQLite history per sensor.

    Each sensor gets ``{output_dir}/{sensor_id}/sensor_history.db``, matching the
    per-sensor directory layout the Compose demo mounts at ``/app/data``.

    A single :class:`~random.Random` seeded once is shared across sensors, so the
    full output depends on the sensor list as well as the seed. Existing rows are
    deleted first, making repeated runs idempotent rather than cumulative.

    Args:
        output_dir: Root directory to write the per-sensor sub-directories into.
        sensor_ids: Sensor identifiers; each gets its own database and its own
            phase offset and bias.
        readings: Number of readings per sensor. Must exceed
            ``TIME_STEPS + FORECAST_HORIZON + 5`` (155) for the data to be usable
            for training.
        interval_minutes: Spacing between consecutive readings.
        seed: Seed for the random number generator.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 1, 1, 0, 0, 0)
    rng = Random(seed)

    for sensor_index, sensor_id in enumerate(sensor_ids):
        node_dir = output_dir / sensor_id
        node_dir.mkdir(parents=True, exist_ok=True)
        db_path = node_dir / "sensor_history.db"
        # Per-sensor phase and bias make the clients' distributions differ, which
        # is what gives federated averaging something to do.
        phase = sensor_index * 0.65
        bias = rng.uniform(-1.5, 1.5)
        rows = []
        for index in range(readings):
            timestamp = start + timedelta(minutes=index * interval_minutes)
            daily = math.sin(2 * math.pi * (index % 144) / 144 + phase)
            slow = math.sin(2 * math.pi * index / (144 * 14) + phase / 2)
            noise = rng.gauss(0, 0.45)
            value = 17.0 + bias + 7.0 * daily + 2.0 * slow + noise
            rows.append((timestamp.strftime("%Y-%m-%d %H:%M:%S"), round(value, 4)))

        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sensor_readings (
                    timestamp TIMESTAMP PRIMARY KEY,
                    value REAL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sensor_readings_time ON sensor_readings(timestamp)")
            # Clear first so re-running overwrites rather than appends.
            conn.execute("DELETE FROM sensor_readings")
            conn.executemany(
                "INSERT INTO sensor_readings(timestamp, value) VALUES (?, ?)",
                rows,
            )
            conn.commit()


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Defaults produce the two-client dataset the Compose demo expects: 1200
    readings at 10-minute spacing, roughly 8.3 days per sensor.

    Returns:
        The parsed arguments. ``sensor_ids`` is ``None`` when ``--sensor-id`` was
        not given; :func:`main` substitutes the demo's default pair.
    """
    parser = argparse.ArgumentParser(description="Generate synthetic SQLite sensor histories.")
    parser.add_argument("--output-dir", type=Path, default=Path("examples/data"))
    parser.add_argument("--sensor-id", action="append", dest="sensor_ids")
    parser.add_argument("--readings", type=int, default=1200)
    parser.add_argument("--interval-minutes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Command-line entry point for synthetic data generation."""
    args = parse_args()
    sensor_ids = args.sensor_ids or ["client-1", "client-2"]
    generate_sensor_history(
        output_dir=args.output_dir,
        sensor_ids=sensor_ids,
        readings=args.readings,
        interval_minutes=args.interval_minutes,
        seed=args.seed,
    )
    print(f"Wrote {len(sensor_ids)} SQLite histories to {args.output_dir}")


if __name__ == "__main__":
    main()
