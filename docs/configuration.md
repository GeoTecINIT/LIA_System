# Configuration reference

LIA_System is configured **entirely through environment variables**. There are no
configuration files and no command-line flags for the server or node runtimes.
This page documents every variable the software reads, with its type, default and
effect.

## How configuration is loaded

Values are read **at module import time**, in `lia_system/server/models.py` and
`lia_system/node/models.py`. Changing an environment variable after the process
has started -- or after the module has been imported in a test -- has no effect.
Set the environment before launching the process.

Three sources feed the environment, in increasing order of precedence:

1. `.env` in the working directory, loaded by
   `lia_system.shared.env.load_env_files`.
2. `server/.env` or `node/.env`, depending on the component.
3. The real process environment (a shell `export`, a Docker Compose
   `environment:` block, a Kubernetes env var).

Both `.env` files are loaded with `override=False`, so **the real environment
always wins**. This is what makes the Compose `environment:` blocks authoritative
inside containers.

`.env` support requires the optional `python-dotenv` package. It is deliberately
*not* in `requirements.txt`: it is a development convenience, and if it is not
installed the loader silently does nothing.

---

## Server variables

Read by `src/lia_system/server/models.py`.

| Variable | Type | Default | Effect |
|---|---|---|---|
| `CLUSTER_ID` | string | `cluster1` | Federation this server coordinates. Scopes every MQTT topic (`fl/{CLUSTER_ID}/...`) and is appended to `SERVER_DATA_DIR`, so several clusters can share one broker and one data volume. |
| `MQTT_BROKER_HOST` | string | `localhost` | Broker hostname. Inside Compose this is the service name (`mqtt-broker`), not `localhost`. |
| `MQTT_BROKER_PORT` | int | `1883` | Broker TCP port. |
| `SERVER_DATA_DIR` | path | `server/data` | Base directory for models and metadata. The effective directory is `SERVER_DATA_DIR/CLUSTER_ID`. |
| `ROUND_TIMEOUT_SEC` | int | `60` | Seconds to wait for client updates each cycle. **Must exceed your slowest client's local training time**, or that client is never counted. |
| `TRAINING_INTERVAL_MINUTES` | float | `1` | Delay between the end of one cycle and the start of the next. Accepts fractions (`0.5` = 30s). |
| `LOCAL_EPOCHS` | int | `2` | Epochs each client is instructed to train for. Sent in the cycle's `start` message, so the server -- not the client -- decides it. |
| `BATCH_SIZE` | int | `64` | Batch size each client is instructed to use. Also sent in `start`. |
| `MIN_CLIENTS` | int | `1` | Minimum accepted updates required to aggregate. Below this the cycle is recorded but the global model is left unchanged. Set to at least `2` for a meaningful federation; `1` degenerates to sequential centralized training. |
| `MLFLOW_TRACKING_URI` | string | *(unset)* | MLflow server URI. Unset **or empty** disables tracking entirely. |
| `MLFLOW_EXPERIMENT_NAME` | string | `federated-learning` | MLflow experiment to log runs under. Ignored when tracking is disabled. |

## Node variables

Read by `src/lia_system/node/models.py`.

| Variable | Type | Default | Effect |
|---|---|---|---|
| `SENSOR_ID` | string | **required** | Unique identifier for this node within its cluster. Has no default: the process raises `ValueError: SENSOR_ID is required.` without it. Two nodes sharing an id would publish to the same topics and overwrite each other's updates on the server. |
| `CLUSTER_ID` | string | `cluster1` | Federation to join. Must match the server's. |
| `MQTT_BROKER_HOST` | string | `localhost` | Broker hostname. |
| `MQTT_BROKER_PORT` | int | `1883` | Broker TCP port. |
| `SENSOR_DB_PATH` | path | `/app/data/sensor_history.db` | The node's private SQLite database. **This default is a container path.** Running a node directly on the host requires overriding it. |
| `LOCAL_MODEL_PATH` | path | `/app/data/modelo_local_inferencia.keras` | Where the node saves a model for its own inference use, written after local training and again whenever an aggregated model arrives. Also a container path. |
| `TRAINING_STRIDE` | int | `6` | Step between training-window starts. Consecutive windows overlap in 143 of 144 readings, so raising this cuts training cost roughly proportionally at little accuracy cost. `1` uses every possible window. |
| `TRAINING_MAX_READINGS` | int | `20000` | Cap on how many of the *most recent* readings are loaded. Bounds memory and per-round wall-clock time on constrained devices. `0` reads the whole table. |
| `TEST_RATIO` | float | `0.20` | Fraction of windows held out chronologically as a local test set. The held-out split is prepared but not currently evaluated. |

## Shared variables

Read independently by both roles; the values should match across a cluster.

| Variable | Type | Default | Effect |
|---|---|---|---|
| `MQTT_QOS` | int | `1` | QoS level for every publish and subscribe. `1` (at least once) is strongly recommended: losing one weight chunk stalls an entire cycle. QoS 1 permits duplicate delivery, which the runtime handles. |
| `MQTT_MAX_PAYLOAD_BYTES` | int | `200000` | Maximum size of a single published chunk. **Must stay below the broker's own message-size limit** (Mosquitto's `message_size_limit`). Larger chunks mean fewer messages per model. |
| `EXPORT_TFLITE` | bool | `false` | Also export models to TensorFlow Lite. Truthy values: `1`, `true`, `yes`. Experimental and best-effort -- see [data-and-model.md](data-and-model.md#tflite-export). |
| `LOG_LEVEL` | string | `INFO` | Root logging level. `DEBUG` additionally logs every individual chunk publish and receipt, which is verbose but invaluable when diagnosing a stalled transfer. |

## Platform adapter variables

Read by `src/lia_system/platform_adapter.py`, the optional Docker integration
layer. Irrelevant to the standalone Compose demo.

| Variable | Type | Default | Effect |
|---|---|---|---|
| `FEDERATED_IMAGE` | string | `lia-system-client:latest` | Docker image used when creating client containers. |
| `SERVER_IMAGE` | string | `lia-system-server:latest` | Docker image used when creating the server container. |
| `SENSOR_HISTORY_PROVIDER` | string | `http` | Provider used to seed a new node's database. `http` is the only implementation; `""`, `none` or `disabled` skip seeding. Any other value raises `ValueError`. |
| `SENSOR_HISTORY_PATH_TEMPLATE` | string | `/sensors/{sensor_id}/aligned` | API path template. Must contain `{sensor_id}`. |
| `SENSOR_HISTORY_VALUE_FIELD` | string | `temperature` | Name of the measurement field in the API's JSON rows. |
| `MLFLOW_TRACKING_URI` | string | `""` | Passed through to server containers the adapter creates. |
| `MLFLOW_EXPERIMENT_NAME` | string | `federated-learning` | Passed through to server containers the adapter creates. |

---

## Values that are *not* configurable

These are compile-time constants in `src/lia_system/shared/model.py`, and every
participant in a cluster must use identical values or federated averaging is
meaningless. Changing them requires redeploying every server and node together.

| Constant | Value | Meaning |
|---|---|---|
| `TIME_STEPS` | `144` | Input window length in samples (24 h at 10-minute sampling). |
| `FORECAST_HORIZON` | `6` | Prediction distance in samples (1 h at 10-minute sampling). |
| `FEATURES` | `7` | Input channels: 1 normalized temperature + 6 cyclical time encodings. |
| `TEMP_MIN` / `TEMP_MAX` | `-15.0` / `45.0` | Fixed normalization range in °C. See [data-and-model.md](data-and-model.md) for why this must not be per-client. |
| `SCHEMA_VERSION` | `1` | MQTT envelope version, in `shared/protocol.py`. Receivers reject anything else. |
| `ARCHITECTURE` | `"gru"` | Model family advertised in control messages. |
| Learning rate | `0.001` | Adam, with `clipnorm=1.0`. |

## Worked examples

Compose demo server (from `docker-compose.yml`):

```yaml
CLUSTER_ID: cluster1
MQTT_BROKER_HOST: mqtt-broker
SERVER_DATA_DIR: /app/server/data
ROUND_TIMEOUT_SEC: "45"
TRAINING_INTERVAL_MINUTES: "1"
LOCAL_EPOCHS: "1"
BATCH_SIZE: "32"
MIN_CLIENTS: "2"
```

A slower, more realistic production cadence -- one cycle an hour, five local
epochs, at least three participating clients:

```bash
export CLUSTER_ID=building-a
export MQTT_BROKER_HOST=broker.example.org
export TRAINING_INTERVAL_MINUTES=60
export ROUND_TIMEOUT_SEC=600
export LOCAL_EPOCHS=5
export MIN_CLIENTS=3
```

Running a node on the host rather than in a container -- note that both path
defaults must be overridden:

```bash
export SENSOR_ID=client-1
export SENSOR_DB_PATH=./examples/data/client-1/sensor_history.db
export LOCAL_MODEL_PATH=./examples/data/client-1/local_model.keras
python -m lia_system.node.cluster_node
```
