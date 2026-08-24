# User guide

## Quickstart: the Docker Compose demo

The demo runs a complete federation on one machine: a Mosquitto broker, one
aggregation server and two client nodes, each with its own synthetic sensor
history.

**Step 1 — generate the sensor data.** The demo mounts these directories into the
client containers, so this must happen *before* `docker compose up`.

```bash
pip install -e ".[test]"
python -m lia_system.examples.generate_synthetic_data --output-dir examples/data
```

This writes `examples/data/client-1/sensor_history.db` and
`examples/data/client-2/sensor_history.db`, 1200 readings each at 10-minute
spacing.

**Step 2 — start the federation.**

```bash
docker compose up --build
```

The first build takes several minutes (TensorFlow). Stop with `Ctrl-C`, or
`docker compose down` from another terminal.

### What you should see

Within a minute or two, the server log should show a cycle completing:

```
[INFO] server: Starting federated cycle cluster1-20260825140307-a3f9c201
[INFO] server: Publishing cycle cluster1-... payload_bytes=337254 chunks=2 sha=...
[INFO] server: Waiting 45s for client updates
[INFO] server: Client client-1 status=ok samples=105 loss=1.2517 mae=0.9020 ...
[INFO] server: Client client-2 status=ok samples=105 loss=1.2124 mae=0.8053 ...
[INFO] server: Finalized update sensor=client-1 samples=105 payload_bytes=343694 layers=14
[INFO] server: Aggregating cycle cluster1-... clients=2 samples=210
[INFO] server: Saved aggregated model to /app/server/data/cluster1/models/cluster_cluster1_gru.keras
[INFO] server: Cycle cluster1-... aggregated 2 clients and 210 samples
[INFO] server: Next federated cycle in 60 seconds
```

**`Cycle ... aggregated 2 clients` is the line that confirms federated learning is
actually working.** If you only ever see `skipped aggregation: accepted clients=0`,
go to [Troubleshooting](#troubleshooting).

A client log should show the matching side:

```
[INFO] node: Connected to MQTT broker mqtt-broker:1883
[INFO] node: Published hello sensor=client-1 cluster=cluster1
[INFO] node: Accepted cycle cluster1-... epochs=1 batch_size=32 chunks=2
[INFO] node: All model chunks received for cycle cluster1-... Starting local training.
[INFO] node: Local split ready cycle=... train_samples=105 test_samples=27 epochs=1
[INFO] node: Publishing local update cycle=... payload_bytes=343694 chunks=2
[INFO] node: Finished cycle cluster1-... with 110 samples
[INFO] node: Saved aggregated model for inference cycle=... path=/app/data/modelo_local_inferencia.keras
```

### Demo configuration

`docker-compose.yml` runs a deliberately fast cadence so results appear quickly:
one cycle per minute, a 45-second collection window, one local epoch, batch size
32, and `MIN_CLIENTS=2`. These are demo values, not recommended production ones —
see [configuration.md](configuration.md).

## Running without Docker

Useful for debugging, profiling or running on hardware where Docker is not
available. You will need an MQTT broker; the simplest is Mosquitto:

```bash
mosquitto -p 1883 -v
```

**Terminal 1 — the aggregation server:**

```bash
export CLUSTER_ID=cluster1
export MQTT_BROKER_HOST=localhost
export SERVER_DATA_DIR=./server/data
export ROUND_TIMEOUT_SEC=120
export MIN_CLIENTS=2
python -m lia_system.server.cluster_server
```

**Terminal 2 — a client node:**

```bash
export SENSOR_ID=client-1
export CLUSTER_ID=cluster1
export MQTT_BROKER_HOST=localhost
export SENSOR_DB_PATH=./examples/data/client-1/sensor_history.db
export LOCAL_MODEL_PATH=./examples/data/client-1/local_model.keras
python -m lia_system.node.cluster_node
```

> **`SENSOR_DB_PATH` and `LOCAL_MODEL_PATH` must be set when running outside
> Docker.** Their defaults (`/app/data/...`) are *container* paths. Omitting them
> does not fail at startup — the node connects, publishes `hello` and accepts
> cycles normally — but every training attempt then fails with
> `SQLite database not found: /app/data/sensor_history.db`, and the node reports
> `skipped` forever. The federation never aggregates, and nothing in the startup
> output hints at why.

Start a second node in a third terminal with `SENSOR_ID=client-2` and its own
paths. With `MIN_CLIENTS=2` the server aggregates once both have reported.

## Using your own sensor data

Create one SQLite database per node:

```sql
CREATE TABLE sensor_readings (
    timestamp TIMESTAMP PRIMARY KEY,
    value     REAL
);
CREATE INDEX idx_sensor_readings_time ON sensor_readings(timestamp);
```

Requirements:

- **At least 155 rows.** Fewer and the node reports `skipped`.
- **Regular sampling**, nominally every 10 minutes. Windows are cut by array
  position, not elapsed time, so a window spanning a gap is silently treated as
  contiguous.
- **Values in °C, within −15 to 45.** The normalization range is fixed and shared.
- Timestamps in any format `pandas.to_datetime` accepts.

The legacy `lecturas(timestamp, temperatura)` schema is also accepted; see
[data-and-model.md](data-and-model.md).

Then point a node at it:

```bash
SENSOR_ID=roof-sensor SENSOR_DB_PATH=/data/roof.db python -m lia_system.node.cluster_node
```

To adapt the demo instead, replace the `.db` files under `examples/data/<id>/` and
add matching services to `docker-compose.yml`.

## Outputs

### The aggregated global model

```
{SERVER_DATA_DIR}/{cluster_id}/models/cluster_{cluster_id}_gru.keras
```

Rewritten after every successful aggregation. Load it directly:

```python
import keras
model = keras.models.load_model("server/data/cluster1/models/cluster_cluster1_gru.keras")
```

The server reloads this file at startup, so restarting resumes the federation
rather than discarding it.

### The cycle audit trail

```
{SERVER_DATA_DIR}/{cluster_id}/metadata/cluster_{cluster_id}_rounds.jsonl
```

One JSON object per line, appended every cycle whether or not it aggregated. This
is the primary offline record of a run.

| Field | Type | Meaning |
|---|---|---|
| `cycle_id` | string | Unique cycle identifier. |
| `cluster_id` | string | Cluster the cycle belongs to. |
| `finished_at` | string | ISO-8601 UTC completion time. |
| `aggregated` | bool | Whether aggregation ran. `false` means below `MIN_CLIENTS`. |
| `accepted_clients` | list | Sensor ids whose weights were averaged. |
| `skipped_clients` | list | Objects with `sensor_id`, `status` and `error`. |
| `samples` | int | Total training samples across accepted clients. |
| `mean_train_loss` | float / null | **Unweighted** mean across accepted clients. |
| `mean_train_mae` | float / null | Unweighted mean across accepted clients. |
| `model_path` | string | Global model path. Present even when `aggregated` is `false`, where it still points at the previous, unchanged model. |

Note the means here are unweighted per client, unlike the sample-weighted figures
logged to MLflow.

Inspect a run:

```bash
jq -c 'select(.aggregated) | {cycle_id, accepted_clients, samples, mean_train_mae}' \
  server/data/cluster1/metadata/cluster_cluster1_rounds.jsonl
```

### Per-node inference model

Each node writes `{LOCAL_MODEL_PATH}` twice: after its own local training, and
again — overwriting it — whenever an aggregated model arrives. The file therefore
normally holds the federated model, which is what the node would use to forecast.

## Optional: MLflow tracking

```bash
mlflow server --host 0.0.0.0 --port 5000     # in one terminal
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_EXPERIMENT_NAME=federated-learning
```

The server logs one run per cycle: hyperparameters as params; client counts,
total samples and **sample-weighted** mean loss/MAE as metrics; per-client metrics
as a step series; and the model as an artifact. It also tries to register the model
as `{cluster_id}-gru` in the Model Registry.

Tracking fails soft throughout. An unreachable server is detected by a TCP probe
at startup and tracking silently disables — training is never blocked or delayed.
Skipped cycles are logged too, tagged `aggregated=false`, so gaps in a run's
history stay visible.

## Scaling up

**More nodes:** start more node processes with distinct `SENSOR_ID`s and the same
`CLUSTER_ID`. The server needs no advance knowledge of them — it does not maintain
a registry and does not wait for any particular node. Raise `MIN_CLIENTS`
accordingly.

**More clusters:** run one server per `CLUSTER_ID`. Topics are cluster-scoped, so
they can share a broker; data directories are cluster-scoped, so they can share a
volume.

**Production cadence:** the demo's one-minute cycle is for demonstration. A
realistic deployment might use `TRAINING_INTERVAL_MINUTES=60` with
`ROUND_TIMEOUT_SEC=600`. **`ROUND_TIMEOUT_SEC` must exceed your slowest node's
training time**, or that node is never counted.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: SENSOR_ID is required.` | No default exists — duplicate ids would collide on the same topics. | Set `SENSOR_ID`. |
| `SQLite database not found: /app/data/sensor_history.db` | Running outside Docker with the container default. | Set `SENSOR_DB_PATH`. |
| `Not enough readings for training: need at least 155, got N` | Database too small. | Add data, or lower `TRAINING_STRIDE` — but 155 rows is a hard floor. |
| `SQLite database has no supported sensor readings table.` | Wrong schema or table name. | Use `sensor_readings(timestamp, value)`. |
| `skipped aggregation: accepted clients=0 min_clients=2` | No node produced verified weights. | Check the *node* logs — the cause is always there. |
| `skipped aggregation: accepted clients=1 min_clients=2` | Only one node reported in time. | Start more nodes, raise `ROUND_TIMEOUT_SEC`, or lower `MIN_CLIENTS`. |
| `Payload SHA256 mismatch.` | Corrupted or truncated transfer. | Usually a broker message-size limit. Lower `MQTT_MAX_PAYLOAD_BYTES` or raise the broker's. |
| `Skipping cycle ... because node is busy` | Training is slower than the cycle interval. | Raise `TRAINING_INTERVAL_MINUTES`, or raise `TRAINING_STRIDE` / lower `LOCAL_EPOCHS` to train faster. |
| `Skipping cycle ... architecture=X is unsupported` | Version mismatch across the cluster. | Deploy the same version everywhere. |
| `MQTT connection failed ..., retrying in 1.0s` | Broker not up yet. | Normal at startup; it backs off to 30s and keeps trying. Persisting means the host/port is wrong. |
| `Cycle has incomplete ok updates` | A node reported `ok` but its weights never arrived intact. | A lost chunk or a client killed mid-transfer. Check `MQTT_QOS=1` and the broker's size limit. |
| `mlflow ... is not reachable; tracking is disabled` | No MLflow server. | Harmless. Unset `MLFLOW_TRACKING_URI` to silence it. |
| `Could not find cuda drivers` | No GPU. | Informational; TensorFlow uses the CPU. |

### Diagnosing a stalled federation

1. **Read the node logs first.** The server can only report *that* a client did
   not contribute; the node log says why.
2. **Set `LOG_LEVEL=DEBUG`** to log every individual chunk publish and receipt.
   This is how you tell a transport problem (chunks not arriving) from a data
   problem (training refusing to start).
3. **Watch the broker.** `mosquitto_sub -t 'fl/#' -v` shows the live topic tree.
4. **Check `rounds.jsonl`.** `skipped_clients[].error` holds each node's own
   explanation, after the fact.
