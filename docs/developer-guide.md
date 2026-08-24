# Developer guide

For anyone modifying, extending or reviewing LIA_System. Read
[architecture.md](architecture.md) first for the runtime picture.

## Repository layout

| Path | Purpose |
|---|---|
| `src/lia_system/shared/` | The contract both roles must agree on. |
| `src/lia_system/server/` | Aggregation server runtime. |
| `src/lia_system/node/` | Client node runtime. |
| `src/lia_system/platform_adapter.py` | Optional Docker integration for an external platform. |
| `src/lia_system/log_streamer.py` | Optional async container log tailing. |
| `src/lia_system/examples/` | Synthetic data generation. |
| `tests/` | Pytest suite. No broker, Docker daemon or GPU required. |
| `docker/` | The two Dockerfiles and the Mosquitto config. |
| `docs/` | This documentation. |

## Module reference

### `shared/`

| Module | Key API |
|---|---|
| `model.py` | `build_model()`, `load_or_create_model(path)`, `save_model(model, path)`; constants `TIME_STEPS`, `FORECAST_HORIZON`, `FEATURES`, `TEMP_MIN`, `TEMP_MAX`. |
| `protocol.py` | `SCHEMA_VERSION`, `ARCHITECTURE`; topic builders (`start_topic`, `model_chunk_topic`, `update_chunk_topic`, `status_topic`, …); `json_dumps` / `json_loads`; `new_cycle_id`; `utc_timestamp`; `require_base_message`. |
| `weights_codec.py` | `serialize_weights`, `deserialize_weights`, `payload_info`, `split_payload`, `sha256_bytes`, `ChunkBuffer`. |
| `fedavg.py` | `average_weights(weight_sets, sample_counts)`. |
| `data.py` | `load_local_split(...) -> LocalSplit`, `load_sensor_frame`, `create_sequences`, `build_scaler`, `build_temporal_features`. |
| `history_provider.py` | `SensorHistoryProvider` protocol, `HttpSensorHistoryProvider`, `normalize_history_payload`. |
| `tflite_export.py` | `export_tflite_best_effort(model, path) -> bool`. |
| `env.py` | `load_env_files(component)`. |

### `server/`

| Module | Key API |
|---|---|
| `cluster_server.py` | `ClusterServer` (`run_forever`, `aggregate_cycle`, `wait_for_updates`, `try_finalize_update`), `main()`. |
| `models.py` | `ServerConfig`, `ClientUpdate`, `load_config()`, module constants. |
| `publisher.py` | `publish_cycle`, `publish_aggregated_model`, `short_hash`. |
| `metadata.py` | `write_cycle_metadata`, `mean_optional`. |
| `mlflow_tracking.py` | `init_mlflow`, `log_aggregation_cycle`, `log_skipped_cycle`. |

### `node/`

| Module | Key API |
|---|---|
| `cluster_node.py` | `ClusterNode` (four `handle_*` methods, `process_cycle`, `run_forever`), `main()`. |
| `models.py` | `NodeConfig`, `ActiveCycle`, `AggregatedModelDownload`, `load_config()`. |
| `training.py` | `train_and_publish_update(...) -> TrainingResult`. |
| `publisher.py` | `publish_hello`, `publish_status`. |
| `aggregated.py` | `save_aggregated_model(download)`. |

## Invariants

Break any of these and the system fails in ways that are hard to diagnose,
because it keeps running and quietly produces a worse model.

1. **Every participant builds an identical architecture.** FedAvg matches weights
   positionally. A node with a different architecture produces a weight list that
   either fails shape validation (good) or, if shapes coincidentally match,
   silently corrupts the global model.
2. **Normalization is global, not per client.** `build_scaler` fits on the fixed
   `TEMP_MIN`/`TEMP_MAX` interval. Per-client scaling would make clients fit
   mutually inconsistent functions.
3. **`num_examples` must be honest.** It is the FedAvg weight, and the only lever
   a client has over its own influence.
4. **Chunked payloads are announced before they are sent.** Digest, size and chunk
   count travel in a control message; receivers verify before trusting.
5. **All shared runtime state is behind the runtime's lock.** Both runtimes are
   multi-threaded; see [architecture.md](architecture.md#concurrency-model).
6. **Waits use `Event.wait`, never `time.sleep`.** Otherwise shutdown blocks for a
   full cycle interval.
7. **Environment is read at import time.** Setting a variable after import has no
   effect — including in tests.

## Extending the system

### Add a sensor history data source

The `SensorHistoryProvider` protocol is the seam. It is a `typing.Protocol`, so no
inheritance is needed.

```python
# 1. Implement the protocol.
class KafkaSensorHistoryProvider:
    def __init__(self, brokers: str, topic_template: str) -> None:
        ...

    def load_recent_readings(self, sensor_id: str) -> list[SensorReading]:
        return [SensorReading(timestamp=..., value=...), ...]
```

```python
# 2. Register it in platform_adapter.build_sensor_history_provider.
if provider_name.lower() == "kafka":
    return KafkaSensorHistoryProvider(...)
```

Nothing in the training path changes: providers only ever populate a node's
SQLite database before it starts.

### Change the model architecture

Edit `shared/model.py:build_model`. Then, in lockstep:

- If the **input shape** changes, update `TIME_STEPS` / `FEATURES` and the
  pipeline in `shared/data.py` that produces those shapes.
- If it is no longer a GRU, change `ARCHITECTURE` in `shared/protocol.py`. Nodes
  compare this against the value in the `start` message and decline cycles they
  cannot serve, which is what makes a rolling upgrade fail safely rather than
  silently.
- Delete or move any existing `.keras` file — `load_or_create_model` will happily
  load an old model with the old architecture.
- **Redeploy every server and node together.** There is no per-cycle architecture
  negotiation.

### Add an aggregation strategy

`average_weights` is a pure function over `(weight_sets, sample_counts)`. Add a
sibling in `shared/fedavg.py` with the same signature and select it in
`ClusterServer.aggregate_cycle`. Anything needing more client information (loss,
staleness, a trust score) will need a wider signature — `ClientUpdate` already
carries those fields, so pass the update objects rather than widening piecemeal.

### Add a protocol message

1. Add topic builders to `shared/protocol.py`. Never build topics inline.
2. Include the standard envelope and validate with `require_base_message`.
3. Add the subscription in the relevant `on_connect`.
4. Dispatch in `on_message` by segment count and position, and confirm the new
   shape does not collide with an existing one — the current dispatch relies on
   5/6/7/8-segment distinctions.
5. If it changes an existing message's shape, bump `SCHEMA_VERSION` and document
   it in [protocol.md](protocol.md).

## Testing

```bash
python -m pytest              # whole suite, ~3s
python -m pytest -v           # per-test names
python -m pytest tests/test_fedavg.py -k sample_counts
```

The suite is fast and hermetic: no broker, no Docker daemon, no network, no GPU.
`requests.get` and `docker.from_env` are monkeypatched where needed.

### Coverage map

| File | Covers | Notable cases |
|---|---|---|
| `test_fedavg.py` | Aggregation rule | Sample weighting vs uniform mean; shape-mismatch and zero-sample rejection. |
| `test_weights_codec.py` | Weight transport | dtype-preserving round trip; layer order past 10 arrays; out-of-order reassembly; incomplete and wrong-digest rejection; empty payload. |
| `test_sensor_data.py` | Data pipeline | Both SQLite schemas; empty and undersized databases; output shapes. |
| `test_history_provider.py` | HTTP ingestion | URL construction; lenient row parsing; strict payload-shape rejection. |
| `test_platform_adapter.py` | Docker adapter | Schema init; bind mount; container naming; provider-failure tolerance. |
| `test_synthetic_data.py` | Data generator | Per-sensor layout, schema, row count. |
| `test_imports.py` | Entry points | Each `python -m` target imports cleanly. |

### Known gaps

Documented deliberately rather than left for a reader to discover:

- **No end-to-end MQTT integration test.** The cycle state machines
  (`ClusterServer.run_forever`, `ClusterNode`'s four handlers) are not covered by
  automated tests. They are exercised manually through the Compose demo. This is
  the largest gap; testing it needs a broker fixture or an in-process fake.
- **`log_streamer.py` is untested.** It is async, Docker-dependent and unused by
  the runtime.
- **No test asserts server/node architecture agreement.** Invariant 1 above is
  guaranteed by construction (both import `build_model`) rather than by a test.
- **No training-convergence test.** Nothing asserts the aggregated model improves;
  that is the manuscript's experimental contribution, not a unit test.

## Coding conventions

- **Google-style docstrings** on every module, class and public function, with
  `Args:` / `Returns:` / `Raises:` where they apply. New code must carry them.
- **Inline comments explain *why*, never *what*.** Do not narrate ordinary
  statements; do explain a non-obvious invariant, a race, or a deliberate
  swallowed exception.
- `from __future__ import annotations` at the top of every module.
- Type hints on all signatures.
- Two loggers only: `logging.getLogger("server")` and `getLogger("node")`.
- Structured log lines: `key=value` pairs, not prose.
- Never build an MQTT topic inline — always through `shared/protocol.py`.

## Release process

1. Update `__version__` in `src/lia_system/__init__.py` and `version` in
   `pyproject.toml`. They must match.
2. If the wire format changed, bump `SCHEMA_VERSION` and update
   [protocol.md](protocol.md).
3. Update any documentation affected by the change.
4. Run `python -m pytest`.
5. Tag `vX.Y.Z`.

Because `SCHEMA_VERSION` is checked for exact equality, a wire-format change is
**not** backward compatible: every server and node in a cluster must be upgraded
together.
