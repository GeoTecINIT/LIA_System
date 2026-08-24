# Reproducibility

Everything needed to reproduce a LIA_System run from a clean checkout, and an
honest statement of what is and is not deterministic.

## Software environment

| Component | Version used | Constraint |
|---|---|---|
| Python | 3.11 (containers), 3.12 (verified) | `>= 3.11` |
| TensorFlow | 2.15+ | `>= 2.15` |
| Keras | 3.x | `>= 3.0` |
| NumPy | 1.26.x | **`< 2.0`** |
| pandas | 2.x | `>= 2.0` |
| scikit-learn | 1.x | `>= 1.0` |
| paho-mqtt | 1.6+ / 2.x | `>= 1.6` |
| Mosquitto | 2.x | any MQTT 3.1.1 broker |

Dependencies are declared as **minimum versions**, not pinned. For an exact
reproduction, capture your resolved environment and record it alongside the
results:

```bash
pip freeze > environment-lock.txt
```

Hardware: no GPU required. The model is 92,353 parameters and trains on CPU.

## Reproducing the demo run

From a clean checkout:

```bash
git clone https://github.com/GeoTecINIT/LIA_System.git
cd LIA_System
git checkout v0.1.0                     # or the tag/commit under study

python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pip freeze > environment-lock.txt

# 1. Generate the synthetic corpus (deterministic).
python -m lia_system.examples.generate_synthetic_data \
    --output-dir examples/data \
    --sensor-id client-1 --sensor-id client-2 \
    --readings 1200 --interval-minutes 10 --seed 42

# 2. Run the federation.
docker compose up --build
```

Let it run for the number of cycles under study, then stop with `Ctrl-C`.

### Demo configuration as run

From `docker-compose.yml`:

| Parameter | Value |
|---|---|
| `CLUSTER_ID` | `cluster1` |
| Clients | 2 (`client-1`, `client-2`) |
| `ROUND_TIMEOUT_SEC` | 45 |
| `TRAINING_INTERVAL_MINUTES` | 1 |
| `LOCAL_EPOCHS` | 1 |
| `BATCH_SIZE` | 32 |
| `MIN_CLIENTS` | 2 |
| `TRAINING_STRIDE` | 8 |
| `TRAINING_MAX_READINGS` | 1200 |
| `MQTT_QOS` | 1 (default) |
| `MQTT_MAX_PAYLOAD_BYTES` | 200000 (default) |

### Dataset characteristics

With `--readings 1200 --interval-minutes 10 --seed 42`:

| Property | Value |
|---|---|
| Readings per sensor | 1200 |
| Sampling interval | 10 minutes |
| Time span per sensor | ~8.3 days |
| First timestamp | `2026-01-01 00:00:00` |
| Value range | ~7–27 °C |
| Windows after `TRAINING_STRIDE=8` | 132 per sensor (105 train, 27 test) |
| Train / test split | 80 / 20, chronological |

The signal is `17.0 + bias + 7.0·daily + 2.0·slow + noise`, with a per-sensor
phase offset and constant bias making the clients' distributions related but not
identical. See [data-and-model.md](data-and-model.md#synthetic-data).

### Expected timings

Indicative, on a modern CPU without GPU:

| Step | Duration |
|---|---|
| Image build (first time) | 3–8 min |
| Process startup (TensorFlow import) | 5–15 s |
| Model broadcast (337 KB, 2 chunks) | < 1 s |
| Local training, 1 epoch, ~131 windows | 1–5 s |
| Full cycle wall-clock | dominated by `ROUND_TIMEOUT_SEC`, not by training |

**Cycle duration is bounded by the collection window, not by computation.** The
server always waits the full `ROUND_TIMEOUT_SEC` regardless of how quickly clients
report.

## Determinism

**Honest summary: data generation is exactly reproducible; training is not.**

### Deterministic

- **Synthetic data.** A given `--seed` and sensor list always produces
  byte-identical databases. Note that a *single* seeded RNG is shared across
  sensors, so the output depends on the sensor list as well as the seed:
  generating `client-1` alone does not produce the same database as generating
  `client-1` and `client-2` together.
- **Preprocessing.** Scaling, feature construction, windowing and the split are
  all deterministic functions of the input.
- **Serialization and hashing.** Identical weights always produce identical bytes
  and the same SHA-256.
- **Aggregation.** `average_weights` is deterministic given the same inputs and
  order.

### Not deterministic

- **Model initialization.** `build_model` does not set a seed, so each fresh
  global model starts from different random weights.
- **Training.** Dropout sampling and non-deterministic CPU/GPU kernel reductions
  make `model.fit` irreproducible at the bit level even from identical weights.
- **Cycle composition.** Which clients land inside a given collection window
  depends on wall-clock timing, process startup order and broker scheduling. A
  client that just misses the window is excluded from that round entirely, so two
  runs of the same configuration can aggregate different client subsets per cycle.
- **Cycle ids.** They embed a timestamp and a random suffix by design.

**Consequence: two runs of the identical configuration will produce different
model weights.** This is inherent to federated learning over a real message bus,
not a defect. Report results as distributions over repeated runs rather than as a
single run's numbers.

### Tightening determinism

For a more controlled experiment, seed the frameworks before the model is built:

```python
import keras, numpy as np, random, tensorflow as tf
keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()   # slower
```

This removes initialization and dropout variance but **not** the timing-dependent
cycle composition, which is a property of the distributed system.

## Verifying a successful run

### 1. The cycle audit trail

```bash
cat server/data/cluster1/metadata/cluster_cluster1_rounds.jsonl
```

Each aggregated cycle appears as:

```json
{"aggregated": true,
 "accepted_clients": ["client-1", "client-2"],
 "cluster_id": "cluster1",
 "cycle_id": "cluster1-20260825140307-a3f9c201",
 "finished_at": "2026-08-25T14:04:12Z",
 "mean_train_loss": 1.2320,
 "mean_train_mae": 0.8537,
 "model_path": "/app/server/data/cluster1/models/cluster_cluster1_gru.keras",
 "samples": 210,
 "skipped_clients": []}
```

Check that:

- `aggregated` is `true` for the cycles you intend to report.
- `accepted_clients` contains every client you expect.
- `skipped_clients` is empty, or its `error` fields are understood.
- `samples` is stable across cycles (it should be, since the data is static).

Count aggregated cycles:

```bash
jq -s 'map(select(.aggregated)) | length' \
  server/data/cluster1/metadata/cluster_cluster1_rounds.jsonl
```

### 2. The aggregated model

```bash
ls -la server/data/cluster1/models/cluster_cluster1_gru.keras
```

```python
import keras
m = keras.models.load_model("server/data/cluster1/models/cluster_cluster1_gru.keras")
assert m.count_params() == 92353
assert m.input_shape == (None, 144, 7)
```

### 3. The logs

The definitive line is:

```
Cycle cluster1-... aggregated 2 clients and 210 samples
```

Capture them for the record:

```bash
docker compose logs --no-color > run-$(date +%Y%m%d-%H%M%S).log
```

## What to report

For a run to be independently checkable, record all of:

1. The commit hash or release tag.
2. `environment-lock.txt` from `pip freeze`.
3. The exact `generate_synthetic_data` command, including `--seed`.
4. The full environment-variable configuration (see
   [configuration.md](configuration.md)).
5. The number of clients and the number of aggregated cycles.
6. `rounds.jsonl` in full.
7. Hardware: CPU model, RAM, whether a GPU was used.
8. **How many independent runs were performed**, given the non-determinism above.

## Reproducing without Docker

If Docker is unavailable, the same experiment runs against any MQTT broker with
processes started by hand — see
[user-guide.md](user-guide.md#running-without-docker). Remember to set
`SENSOR_DB_PATH` and `LOCAL_MODEL_PATH`, whose defaults are container paths.

Start the **nodes before the server**. A node that subscribes after the first
cycle has been published misses that cycle entirely, which shows up as an initial
`skipped aggregation: accepted clients=0` that is otherwise puzzling.
