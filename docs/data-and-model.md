# Data pipeline and model

## The forecasting task

Given the last 24 hours of temperature readings from one sensor, predict the
temperature one hour ahead. Formally: from a window of `TIME_STEPS = 144`
consecutive readings, predict the reading `FORECAST_HORIZON = 6` steps beyond the
window's end. Both constants assume a 10-minute sampling interval.

## Input data contract

Each node reads one SQLite database at `SENSOR_DB_PATH`. Two schemas are
accepted, resolved in this order by `_resolve_readings_table`:

**Preferred:**

```sql
CREATE TABLE sensor_readings (
    timestamp TIMESTAMP PRIMARY KEY,
    value     REAL
);
CREATE INDEX idx_sensor_readings_time ON sensor_readings(timestamp);
```

**Legacy** (the original deployment's Spanish schema, still supported so existing
sensor databases keep working unchanged):

```sql
CREATE TABLE lecturas (
    timestamp   TIMESTAMP PRIMARY KEY,
    temperatura REAL
);
```

Both are normalized to the same in-memory `timestamp` / `value` frame, so nothing
downstream knows which schema it came from. If neither table exists, loading
raises `ValueError: SQLite database has no supported sensor readings table.`

### Requirements

| Requirement | Value | Enforced by |
|---|---|---|
| Minimum rows | `TIME_STEPS + FORECAST_HORIZON + 5` = **155** | `load_sensor_frame` |
| Timestamp | Anything `pandas.to_datetime` accepts | `load_sensor_frame` |
| Value units | Degrees Celsius, within `[-15, 45]` | `build_scaler` (values outside are clipped by the scaler's range) |
| Ordering | Any; rows are sorted ascending on load | `load_sensor_frame` |
| Gaps | Tolerated but **not** interpolated. See the caveat below. |

Rows with a null timestamp or value are dropped. A database below the minimum row
count raises `ValueError: Not enough readings for training: need at least 155,
got N.` -- this message is reported back to the server as the node's `skipped`
reason, so it is a user-facing diagnostic.

> **Caveat: gaps are not detected.** Windows are cut by array position, not by
> elapsed time. A window spanning a multi-day outage is treated as if it were 144
> consecutive 10-minute readings. Ensure your data is regularly sampled, or
> pre-fill gaps, before relying on the results.

## Preprocessing pipeline

`load_local_split` runs five stages.

### 1. Load and clean

Read the rows (optionally only the most recent `TRAINING_MAX_READINGS`), parse
timestamps, drop nulls, sort ascending.

### 2. Normalize against a fixed range

```python
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit([[TEMP_MIN], [TEMP_MAX]])   # -15.0, 45.0
```

**The scaler is fitted on a constant physical interval, never on the client's own
data.** This is a federated-learning correctness requirement, not an oversight.

If each client normalized against its local min and max, the same raw temperature
would map to different network inputs at different sites. The clients would then
be fitting mutually inconsistent functions, and averaging their weights -- which
assumes they parameterize the same function -- would be meaningless. A shared
fixed range keeps every client's input space identical.

Changing `TEMP_MIN` or `TEMP_MAX` therefore requires redeploying **every**
participant in a cluster simultaneously.

### 3. Encode time cyclically

Hour-of-day, day-of-week and month each become a sine/cosine pair:

| Feature | Encoding | Period |
|---|---|---|
| 0 | normalized temperature | — |
| 1, 2 | `sin`, `cos` of `2π·hour/24` | 24 h |
| 3, 4 | `sin`, `cos` of `2π·weekday/7` | 7 d |
| 5, 6 | `sin`, `cos` of `2π·(month−1)/12` | 12 mo |

Seven channels total, matching `FEATURES = 7`.

A raw integer encoding would place 23:00 and 00:00 at opposite ends of the input
range despite being one hour apart. The sin/cos pair puts them adjacent on a
circle, so the model can learn behaviour that wraps around midnight, the weekend
or the year end without a discontinuity.

### 4. Cut sliding windows

```
window:  [start, start + 144)
target:   start + 144 + 6 − 1
stride:   TRAINING_STRIDE
```

The last observed index is `start + TIME_STEPS - 1`, so the target sits
`FORECAST_HORIZON` further on at `start + TIME_STEPS + FORECAST_HORIZON - 1`.

Consecutive windows overlap in 143 of 144 readings and are therefore extremely
redundant. `TRAINING_STRIDE` (default `6`) subsamples the window starts, cutting
training time and memory roughly proportionally at little cost in accuracy.

Result: `x` of shape `(n_windows, 144, 7)`, `y` of shape `(n_windows,)`.

### 5. Split chronologically

The last `TEST_RATIO` (default 20%) of windows are held out. **The split is not
shuffled.** Shuffling would leak future readings into the training set through the
heavy overlap between neighbouring windows, producing meaningless validation
numbers. Index clamping guarantees both sides hold at least one window.

> The held-out split is currently **prepared but not evaluated**. The metrics a
> node reports (`train_loss`, `train_mae`) are training metrics from the final
> local epoch, not held-out performance. Treat them accordingly.

## Model architecture

Defined once in `src/lia_system/shared/model.py` and built identically by server
and nodes -- FedAvg matches weights positionally, so any divergence corrupts the
global model.

```
Input                       (144, 7)
GRU(128, return_sequences)  → (144, 128)      52,608 params
LayerNormalization          → (144, 128)         256
Dropout(0.2)                → (144, 128)           0
GRU(64)                     → (64,)           37,248
LayerNormalization          → (64,)              128
Dropout(0.2)                → (64,)                0
Dense(32, relu, L2=5e-4)    → (32,)            2,080
Dense(1)                    → (1,)                33
                                        ─────────────
                              Total:          92,353 params
```

Compiled with:

```python
optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
loss      = "mse"
metrics   = ["mae"]
```

### Design notes

- **`recurrent_dropout=0.0` is deliberate.** Any non-zero value disables cuDNN's
  fused GRU kernel and makes training dramatically slower. Regularization is
  provided instead by the two `Dropout(0.2)` layers and the L2 penalty on the
  dense layer.
- **`clipnorm=1.0`** keeps recurrent gradients stable, which matters because
  clients train on short, noisy local windows.
- **Layer normalization after each recurrent block** stabilizes training across
  clients whose local data distributions differ.
- Output is a single value in normalized `[0, 1]` space. Invert with the same
  fixed-range scaler to recover degrees Celsius.

### On the wire

The model produces **14 weight arrays**. Serialized with `np.savez_compressed`
they occupy roughly **330-345 KB** (trained weights compress slightly differently
from initial ones), which at the default `MQTT_MAX_PAYLOAD_BYTES` of
200,000 splits into **2 chunks** per transfer.

The 14 arrays are why layer ordering is tested explicitly: keys `arr_0` … `arr_13`
sorted as *strings* would place `arr_10` before `arr_2` and silently permute the
model. `deserialize_weights` sorts them numerically.

## Aggregation: FedAvg

The server combines client weights in proportion to each client's local training
set size. For each layer `l`:

$$ w_l = \frac{\sum_k n_k \cdot w_l^{(k)}}{\sum_k n_k} $$

where `n_k` is the `num_examples` reported by client `k` in its status message.
This is the FedAvg update of McMahan et al. (2017).

Sample weighting is what keeps aggregation unbiased when the federation is
unbalanced: a client with 5,000 windows should influence the global model more
than one with 50. It also means **`num_examples` must be reported honestly** --
it is the only lever a client has over its own influence.

Implementation notes (`shared/fedavg.py`):

- Accumulation is in `float32`; results are cast back to each reference layer's
  dtype, so the output feeds straight into `set_weights`.
- The first client defines the expected layer count and shapes; every other client
  is validated against it. A mismatch raises rather than relying on NumPy
  broadcasting, which would silently produce a nonsense model.
- Empty input, mismatched lengths, negative counts and a zero total all raise
  `ValueError`.

After averaging, the server loads the result into a **freshly built** model rather
than into the existing instance, guaranteeing clean optimizer state with no
residue from the previous round.

## Synthetic data

`lia_system.examples.generate_synthetic_data` produces databases in the preferred
schema. The signal is:

```
value = 17.0 + bias + 7.0·daily + 2.0·slow + noise
```

| Term | Definition |
|---|---|
| `bias` | Per-sensor constant, uniform in `[-1.5, 1.5]` |
| `daily` | `sin(2π·(i mod 144)/144 + phase)` — one cycle per 144 samples (24 h) |
| `slow` | `sin(2π·i/(144·14) + phase/2)` — one cycle per 14 days |
| `noise` | Gaussian, σ = 0.45 |
| `phase` | `sensor_index · 0.65` |

The per-sensor `phase` and `bias` are the point: they make the clients' local
distributions **related but not identical**. Federated averaging over sensors with
identical data would demonstrate nothing.

Generation is fully deterministic for a given `--seed`. Note that a single seeded
RNG is shared across sensors, so the output depends on the sensor *list* as well
as the seed. See [reproducibility.md](reproducibility.md).

## TFLite export

Setting `EXPORT_TFLITE=true` additionally writes a `.tflite` alongside each saved
`.keras` model, intended for trialling on constrained edge hardware.

**This is experimental and not part of the validated pipeline.** GRU layers are
awkward to convert: the exporter first tries the default builtin operator set,
then retries with Select TF ops enabled (producing a larger file that needs the
Flex delegate at inference time). It never raises -- a failure is logged and
reported through the return value -- and nothing in the system reads the files it
produces.
