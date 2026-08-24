# Architecture

## The problem

Sensor deployments in a community of interest hold data that is useful in
aggregate but often cannot be centralized -- for privacy, ownership or bandwidth
reasons. LIA_System trains a shared temperature forecasting model across such a
deployment without any raw reading ever leaving the device that recorded it. Only
model weights and a sample count are transmitted.

## Runtime roles

A deployment consists of three kinds of process.

| Role | Count | Implementation | Responsibility |
|---|---|---|---|
| **MQTT broker** | 1 per deployment | Eclipse Mosquitto (external) | Message transport. Holds no application state. |
| **Aggregation server** | 1 per `CLUSTER_ID` | `lia_system.server.cluster_server` | Owns the global model; drives cycles; averages updates. |
| **Client node** | 1 per sensor | `lia_system.node.cluster_node` | Owns private data; trains locally; publishes weights. |

Several clusters can share one broker: every topic is prefixed with
`fl/{cluster_id}/`, so their traffic never mixes.

```mermaid
graph TB
    subgraph Cluster["Cluster 'cluster1'"]
        B[("MQTT broker<br/>Mosquitto")]
        S["Aggregation server<br/><i>owns global model</i>"]
        N1["Node client-1<br/><i>private SQLite</i>"]
        N2["Node client-2<br/><i>private SQLite</i>"]
        N3["Node client-N<br/><i>private SQLite</i>"]
    end
    S <-->|"fl/cluster1/..."| B
    B <--> N1
    B <--> N2
    B <--> N3
    S -.->|"models + rounds.jsonl"| D[("server/data")]
    S -.->|"optional"| M[("MLflow")]
```

## Module map

```
src/lia_system/
├── shared/            The contract both roles must agree on
│   ├── model.py           GRU architecture + hyperparameters
│   ├── protocol.py        MQTT topics, JSON envelopes, validation
│   ├── weights_codec.py   Serialize, hash, chunk, reassemble
│   ├── fedavg.py          The aggregation rule
│   ├── data.py            SQLite → supervised sequences
│   ├── history_provider.py  Optional HTTP data ingestion
│   ├── tflite_export.py   Optional, experimental TFLite export
│   └── env.py             .env loading
├── server/
│   ├── cluster_server.py  Runtime + cycle loop
│   ├── models.py          Config + per-client cycle state
│   ├── publisher.py       Outbound messages
│   ├── metadata.py        JSONL audit trail
│   ├── mlflow_tracking.py Optional experiment tracking
│   └── docker_entrypoint.py  Restart supervisor
├── node/
│   ├── cluster_node.py    Runtime + MQTT state machine
│   ├── models.py          Config + per-cycle state
│   ├── training.py        Local training + update publication
│   ├── publisher.py       hello / status messages
│   ├── aggregated.py      Saves the aggregated model
│   └── docker_entrypoint.py  Restart supervisor
├── platform_adapter.py    Optional: Docker-based platform integration
├── log_streamer.py        Optional: async container log tailing
└── examples/
    └── generate_synthetic_data.py
```

`platform_adapter.py` and `log_streamer.py` are **integration helpers**. Nothing
in the federated runtime imports them and the Compose demo does not use them; they
exist so a larger management platform can drive the federation programmatically.
See the [developer guide](developer-guide.md).

## One federated cycle

```mermaid
sequenceDiagram
    participant S as Server
    participant B as Broker
    participant N as Node

    Note over S: mint cycle id: cluster1-20260825…-a3f9c201
    S->>B: start — epochs, batch size, sha256, total_chunks
    S->>B: model/0 … model/N — binary chunks
    B->>N: deliver start and model chunks
    Note over N: chunks may precede start, so buffer by cycle id
    Note over N: assemble, verify SHA-256, set_weights
    Note over N: load private SQLite, then train locally
    N->>B: update/0 … update/M — binary chunks
    N->>B: status — ok, num_examples, sha256, total_chunks
    B->>S: deliver update chunks and status
    Note over S: finalize update: verify digest, deserialize
    Note over S: ROUND_TIMEOUT_SEC elapses
    Note over S: partition accepted / skipped / incomplete

    alt accepted >= MIN_CLIENTS
        Note over S: FedAvg, weighted by num_examples
        Note over S: save .keras and append rounds.jsonl
        S->>B: aggregated/start and aggregated/model/0 … K
        B->>N: deliver aggregated model
        Note over N: save to LOCAL_MODEL_PATH for inference
    else fewer than MIN_CLIENTS
        Note over S: global model unchanged, cycle still recorded
    end

    Note over S: sleep TRAINING_INTERVAL_MINUTES
```

### Why the announcement comes first

Each binary transfer is preceded by a control message declaring its SHA-256
digest, size and chunk count. Because MQTT orders messages within a topic but not
across topics, and QoS 1 permits duplicates, a receiver cannot otherwise tell a
complete payload from a truncated one. Announcing the digest first makes
verification possible before any weights are trusted. See
[protocol.md](protocol.md).

### Why nodes buffer early chunks

For the same reason: chunks routinely overtake their announcement. A node that
ignored chunks for an unknown cycle would miss the start of most cycles. They go
into `pending_chunks`, keyed by cycle id, and are adopted when `start` arrives.

## Concurrency model

Both runtimes are multi-threaded, and both confine mutable state behind a single
lock.

**Server** — two threads:

| Thread | Runs | Touches |
|---|---|---|
| paho network thread | `on_message` → `handle_update_chunk`, `handle_status`, `try_finalize_update` | `updates`, `current_cycle_id` (under `self.lock`) |
| main thread | `run_forever` → publish, wait, aggregate | same, under the same lock |

**Node** — one plus N:

| Thread | Runs | Touches |
|---|---|---|
| paho network thread | all four message handlers | `active`, `pending_chunks`, `aggregated_downloads`, `busy` (under `self.lock`) |
| training thread (daemon, per cycle) | `process_cycle` → `train_and_publish_update` | reads `active`; clears `busy` on exit |

Training runs on its own thread so a multi-second `model.fit` never blocks paho's
network loop -- otherwise the node would stop acknowledging broker traffic and be
disconnected mid-round.

Neither runtime uses `time.sleep` in a wait loop. Every wait ticks on a
`threading.Event`, so SIGTERM is honoured within about a second rather than after
a full cycle interval.

## Failure handling

The system is designed so that no single failure stops the federation.

| Failure | Response |
|---|---|
| Broker unreachable at startup | Exponential backoff, 1s → 30s, indefinitely. Both roles. |
| Broker drops mid-run | paho auto-reconnects; `on_connect` re-subscribes and a node re-sends `hello`. |
| A client never responds | Ignored. The window is wall-clock, not a quorum wait. |
| A client responds after the window | Discarded by the `cycle_id != current_cycle_id` check. |
| A chunk is lost | The payload never completes; that client is counted as `incomplete` and logged as a warning. |
| A payload is corrupted | Digest mismatch; `ValueError`; the update is discarded rather than aggregated. |
| Too few clients | Aggregation is skipped and the global model left **unchanged**. Overwriting it from one client would discard the federation. |
| A cycle raises | Caught per-iteration in `run_forever`; state is cleared and the next cycle proceeds. |
| The server process dies | `docker_entrypoint` restarts it after 5s; it reloads the last saved model, so federated progress survives. |
| A node has too little data | Reports `skipped` with a reason; the server records it and continues. |
| MLflow unreachable | Detected by a pre-flight TCP probe; tracking silently disables. Never blocks training. |
| TFLite export fails | Warned; returns `False`. Never propagates. |

## Persistence

| Artifact | Path | Written by |
|---|---|---|
| Global model | `{SERVER_DATA_DIR}/{cluster}/models/cluster_{cluster}_gru.keras` | Server, after each aggregation |
| Cycle audit trail | `{SERVER_DATA_DIR}/{cluster}/metadata/cluster_{cluster}_rounds.jsonl` | Server, every cycle |
| Node inference model | `{LOCAL_MODEL_PATH}` | Node, after training and on each aggregated broadcast |
| Node private data | `{SENSOR_DB_PATH}` | Never transmitted |

The server reloads its model at startup (`load_or_create_model`), so a restart
resumes the federation rather than discarding it.

## Container images

Two Dockerfiles, both under `docker/`:

- `docker/server.Dockerfile` → aggregation server
- `docker/client.Dockerfile` → client node

Both are `python:3.11-slim`, install `requirements.txt` plus the package in
editable mode, declare a `HEALTHCHECK` that verifies the supervised process via
its PID file, and enter through the corresponding `docker_entrypoint` module
rather than the runtime directly -- which is what provides crash-restart and the
PID file the healthcheck reads.

`docker-compose.yml` wires a Mosquitto broker, one server and two clients into the
standalone demo. See the [user guide](user-guide.md).
