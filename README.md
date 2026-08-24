# LIA_System

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**A federated learning runtime for communities of interest.**

LIA_System trains a shared time-series forecasting model across a distributed
sensor deployment **without centralizing any raw data**. Each node trains a GRU
temperature model on its own private readings and publishes only the resulting
model weights over MQTT; a per-cluster aggregation server combines them with
federated averaging and broadcasts the improved global model back.

Sensor readings never leave the device that recorded them. Only weights and a
sample count are transmitted.

---

## Documentation

| Guide | Contents |
|---|---|
| **[Installation](docs/installation.md)** | Requirements, dependencies, dev setup, container builds, platform notes. |
| **[User guide](docs/user-guide.md)** | Run the demo, run without Docker, bring your own data, outputs, MLflow, troubleshooting. |
| **[Configuration reference](docs/configuration.md)** | Every environment variable: type, default, effect. |
| **[Architecture](docs/architecture.md)** | Roles, module map, the federated cycle, concurrency, failure handling. |
| **[MQTT protocol](docs/protocol.md)** | Full topic tree, message schemas, chunk transport — enough to write your own client. |
| **[Data and model](docs/data-and-model.md)** | SQLite contract, preprocessing, GRU architecture, the FedAvg rule. |
| **[Developer guide](docs/developer-guide.md)** | Module reference, system invariants, extension recipes, test map, conventions. |
| **[Reproducibility](docs/reproducibility.md)** | Exact steps to reproduce a run, and what is and is not deterministic. |

---

## Quickstart

Requires Python ≥ 3.11 and Docker Compose v2.

```bash
git clone https://github.com/GeoTecINIT/LIA_System.git
cd LIA_System
pip install -e ".[test]"

# Generate synthetic sensor histories (must happen before compose up:
# the demo bind-mounts these directories into the client containers).
python -m lia_system.examples.generate_synthetic_data --output-dir examples/data

# Start a broker, one aggregation server and two federated clients.
docker compose up --build
```

Within a minute or two the server log should show:

```
[INFO] server: Aggregating cycle cluster1-... clients=2 samples=210
[INFO] server: Cycle cluster1-... aggregated 2 clients and 210 samples
```

That line confirms federated learning is working. See the
[user guide](docs/user-guide.md) for what the demo does and how to read its
output.

## How it works

```mermaid
graph LR
    N1["Node 1<br/><i>private data</i>"] -->|weights| B(("MQTT<br/>broker"))
    N2["Node 2<br/><i>private data</i>"] -->|weights| B
    N3["Node N<br/><i>private data</i>"] -->|weights| B
    B --> S["Aggregation server<br/><b>FedAvg</b>"]
    S -->|global model| B
    B -.->|broadcast| N1
    B -.->|broadcast| N2
    B -.->|broadcast| N3
```

Each cycle, the server publishes the current global model, waits a fixed window
for locally trained updates, averages the ones that arrive intact — weighted by
each client's sample count — then saves and re-broadcasts the result. Model
payloads are chunked for MQTT and verified by SHA-256 before being trusted.

Full walkthrough: [architecture.md](docs/architecture.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/lia_system/shared/` | Model architecture, MQTT protocol, weight transport, FedAvg, data pipeline. |
| `src/lia_system/server/` | Aggregation server runtime. |
| `src/lia_system/node/` | Federated client runtime. |
| `src/lia_system/examples/` | Synthetic sensor-history generator. |
| `src/lia_system/platform_adapter.py` | *Optional.* Docker helpers for an external management platform. |
| `src/lia_system/log_streamer.py` | *Optional.* Async container log tailing for a platform UI. |
| `docker/` | Dockerfiles for both roles, plus the Mosquitto config. |
| `docker-compose.yml` | The standalone demo: broker + server + 2 clients. |
| `tests/` | Pytest suite. No broker, Docker daemon or GPU needed. |
| `docs/` | Full documentation (see the table above). |

`platform_adapter.py` and `log_streamer.py` are **integration helpers**: nothing
in the federated runtime imports them and the Compose demo does not use them. They
exist so a larger management platform can drive the federation programmatically.

## Running the components directly

The aggregation server:

```bash
CLUSTER_ID=cluster1 MQTT_BROKER_HOST=localhost \
  python -m lia_system.server.cluster_server
```

A federated client - note that `SENSOR_DB_PATH` and `LOCAL_MODEL_PATH` **must** be
set outside Docker, since their defaults are in-container paths:

```bash
SENSOR_ID=client-1 \
CLUSTER_ID=cluster1 \
MQTT_BROKER_HOST=localhost \
SENSOR_DB_PATH=./examples/data/client-1/sensor_history.db \
LOCAL_MODEL_PATH=./examples/data/client-1/local_model.keras \
  python -m lia_system.node.cluster_node
```

Every setting is documented in the
[configuration reference](docs/configuration.md).

## Data contract

Each client trains from a SQLite database at `SENSOR_DB_PATH`:

```sql
CREATE TABLE sensor_readings (
    timestamp TIMESTAMP PRIMARY KEY,
    value     REAL
);
```

At least 155 rows are required, nominally at 10-minute spacing, in degrees
Celsius.

## Tests

```bash
python -m pytest
```

27 tests covering FedAvg, weight serialization and chunking, the SQLite data
pipeline, history normalization, synthetic data generation and the platform
adapter with Docker mocked. Fast and hermetic — no broker or daemon required. See
the [test map](docs/developer-guide.md#testing), including a frank list of the
suite's gaps.

## Citation

If you use this software in academic work, please cite the accompanying
publication and this repository
(<https://github.com/GeoTecINIT/LIA_System>), stating the version or commit
used. See [reproducibility.md](docs/reproducibility.md) for what else to record
so that a run can be independently checked.

## License

MIT — see [LICENSE](LICENSE).
