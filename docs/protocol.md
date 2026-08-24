# MQTT protocol specification

This page documents the wire contract between the aggregation server and its
client nodes completely enough to implement an independent participant. The
authoritative source is `src/lia_system/shared/protocol.py`; every topic name in
this document is produced by a function there, and no component builds a topic
string by hand.

## Design overview

All traffic lives under a cluster-scoped prefix:

```
fl/{cluster_id}/...
```

The prefix is what allows several independent federations to share one broker.

Two payload encodings are in use:

- **JSON control messages** (`hello`, `start`, `aggregated/start`, `status`) --
  compact UTF-8 JSON with sorted keys, carrying a mandatory envelope.
- **Raw binary chunks** -- slices of a serialized model, published one chunk per
  topic with the chunk index as the final topic segment. These carry no
  envelope and no framing of their own.

Every binary transfer is **announced before it is sent**: a control message
declares the payload's SHA-256 digest, byte size and chunk count, and only then
do the chunks follow. This is what makes the transfer safe over a bus that
guarantees neither ordering nor exactly-once delivery -- a receiver can always
tell a complete, intact payload from a truncated or corrupted one.

## Topic reference

`{c}` = cluster id, `{y}` = cycle id, `{s}` = sensor id, `{i}` = chunk index.

| Topic | Direction | Payload | Purpose |
|---|---|---|---|
| `fl/{c}/clients/{s}/hello` | node → server | JSON | Node announces itself on connect. Informational; the server keeps no registry. |
| `fl/{c}/cycles/{y}/start` | server → nodes | JSON | Announces a new cycle, its hyperparameters and the global model payload. |
| `fl/{c}/cycles/{y}/model/{i}` | server → nodes | binary | One chunk of the global model. |
| `fl/{c}/cycles/{y}/clients/{s}/update/{i}` | node → server | binary | One chunk of a node's locally trained weights. |
| `fl/{c}/cycles/{y}/clients/{s}/status` | node → server | JSON | Node's cycle outcome, metrics, and the announcement for its update payload. |
| `fl/{c}/cycles/{y}/aggregated/start` | server → nodes | JSON | Announces the post-aggregation model. |
| `fl/{c}/cycles/{y}/aggregated/model/{i}` | server → nodes | binary | One chunk of the aggregated model. |
| `fl/{c}/server/logs` | server → monitor | — | Reserved for log streaming. Helper exists; not currently published to. |
| `fl/{c}/clients/{s}/logs` | node → monitor | — | Reserved for log streaming. Helper exists; not currently published to. |

### Subscriptions

| Subscriber | Filter | Receives |
|---|---|---|
| Server | `fl/{c}/cycles/+/clients/+/update/+` | Every client's update chunks. |
| Server | `fl/{c}/cycles/+/clients/+/status` | Every client's status messages. |
| Node | `fl/{c}/cycles/+/start` | All cycle announcements. |
| Node | `fl/{c}/cycles/+/model/+` | All global model chunks. |
| Node | `fl/{c}/cycles/+/aggregated/start` | All aggregated announcements. |
| Node | `fl/{c}/cycles/+/aggregated/model/+` | All aggregated model chunks. |

Because every subscription is a wildcard, receivers dispatch on **topic segment
count and position**, and must validate the envelope of anything they act on.

## The common envelope

Every JSON control message carries these fields, checked by
`require_base_message()`:

| Field | Type | Rule |
|---|---|---|
| `schema_version` | int | Must equal `1` exactly. Anything else is rejected. |
| `cluster_id` | string | Must equal the receiver's cluster. |
| `cycle_id` | string | Must equal the expected cycle, where one applies. `hello` is cycle-agnostic and omits the check. |

A message failing any check raises `ValueError` and is discarded with a log entry.
`schema_version` is not negotiated: it must be bumped, and every participant
upgraded together, for any breaking envelope change.

## Message schemas

### `hello` (node → server)

| Field | Type | Notes |
|---|---|---|
| `schema_version` | int | `1` |
| `cluster_id` | string | |
| `sensor_id` | string | |
| `architecture` | string | `"gru"` |
| `created_at` | string | ISO-8601 UTC, e.g. `2026-08-25T14:03:07Z` |

### `start` (server → nodes)

| Field | Type | Notes |
|---|---|---|
| `schema_version` | int | `1` |
| `cluster_id` | string | |
| `cycle_id` | string | Format: `{cluster_id}-{YYYYMMDDHHMMSS}-{8 hex}` |
| `architecture` | string | `"gru"`. A node that does not implement it replies `skipped`. |
| `local_epochs` | int | Epochs the node must train for. |
| `batch_size` | int | Batch size the node must use. |
| `created_at` | string | ISO-8601 UTC. |
| `deadline_at` | string | ISO-8601 UTC. When the server stops collecting. |
| `total_chunks` | int | Chunks in the global model payload. |
| `payload_sha256` | string | Hex digest of the complete payload. |
| `payload_size_bytes` | int | Size before chunking. |

### `aggregated/start` (server → nodes)

Same as `start`, minus `local_epochs`, `batch_size` and `deadline_at` (it starts
no work), plus:

| Field | Type | Notes |
|---|---|---|
| `source` | string | Always `"aggregated_model"`. |

### `status` (node → server)

All fields are always present, `null` where inapplicable, so the server parses one
shape regardless of outcome.

| Field | Type | Notes |
|---|---|---|
| `schema_version` | int | `1` |
| `cluster_id` | string | |
| `cycle_id` | string | |
| `sensor_id` | string | |
| `status` | string | `"ok"`, `"skipped"` or `"error"`. |
| `num_examples` | int | Local training samples. **This is the node's FedAvg weight.** |
| `train_loss` | float / null | Final local training loss. |
| `train_mae` | float / null | Final local training MAE. |
| `total_chunks` | int / null | Chunks in this node's update payload. |
| `payload_sha256` | string / null | Digest of this node's update payload. |
| `error` | string / null | Failure description when `status != "ok"`. |
| `created_at` | string | ISO-8601 UTC. |

Only `status == "ok"` **with** non-null `total_chunks` and `payload_sha256` makes
a node eligible for aggregation. Without those two fields the server holds the
node's chunks but cannot reassemble them.

#### Status semantics

| Value | Meaning | Example cause |
|---|---|---|
| `ok` | Trained successfully; weights published. | Normal path. |
| `skipped` | Declined for an expected reason. | Node busy with an earlier cycle; unsupported architecture; too few local readings. |
| `error` | Unexpected failure. | Publish failure, or any non-`ValueError` exception during training. |

## Binary chunk transport

The full lifecycle of a model payload:

1. **Serialize.** `np.savez_compressed` packs the layer arrays under positional
   keys `arr_0`, `arr_1`, ... Compression typically cuts the chunk count
   several-fold.
2. **Describe.** Compute the SHA-256 digest, byte size and chunk count.
3. **Announce.** Publish the control message carrying those three values.
4. **Split and publish.** Slice into `MQTT_MAX_PAYLOAD_BYTES` pieces and publish
   each to its indexed topic, `0 .. total_chunks - 1`.
5. **Accumulate.** The receiver stores chunks in an index-keyed buffer.
6. **Verify and assemble.** Once every index in `range(total_chunks)` is present,
   concatenate in index order and compare the digest. A mismatch raises
   `ValueError: Payload SHA256 mismatch.` and the payload is discarded.
7. **Deserialize.** `np.load` with `allow_pickle=False` -- weights arrive from
   the network, and unpickling untrusted input would be arbitrary code execution.
   Keys are sorted **numerically**, so `arr_10` follows `arr_9`.

An empty payload yields exactly one empty chunk, never zero. `total_chunks == 0`
is the sentinel for "not announced yet", so an empty payload must still advertise
one chunk to stay distinguishable from an unannounced transfer.

## Ordering and delivery assumptions

The implementation assumes **only** what MQTT actually guarantees. Specifically it
does *not* assume:

- **That an announcement precedes its chunks.** MQTT orders messages within a
  topic, not across topics, so chunks routinely arrive before the `start` message
  that describes them. Nodes buffer such chunks in `pending_chunks` keyed by cycle
  id and adopt them when the announcement catches up. A receiver that ignored
  early chunks would miss the beginning of most cycles.
- **Exactly-once delivery.** QoS 1 is at-least-once, so any message can be
  delivered twice. Chunks are stored in a dictionary keyed by index, making
  re-delivery idempotent, and one-shot flags (`processing_started` on nodes, the
  `weights is not None` check on the server) prevent duplicate work.
- **That any particular client responds.** The collection window is a fixed
  wall-clock duration, not a wait for a quorum. Late updates are discarded by the
  `cycle_id != current_cycle_id` check, so a straggler from a timed-out round can
  never contaminate the next one.

## Writing an independent client

A minimal conforming node must:

1. Connect and subscribe to `fl/{c}/cycles/+/start` and `fl/{c}/cycles/+/model/+`.
2. Buffer model chunks by cycle id, whether or not the cycle is known yet.
3. On `start`: validate the envelope, check `architecture == "gru"`, and record
   `total_chunks` / `payload_sha256` / `local_epochs` / `batch_size`.
4. Once all chunks are present: concatenate in index order, verify the digest,
   and `np.load` the result into the layer arrays.
5. Build the **identical** architecture (see
   [data-and-model.md](data-and-model.md)), load the weights, and train on local
   data using the server-supplied epochs and batch size.
6. Serialize the new weights, split, and publish to
   `fl/{c}/cycles/{y}/clients/{s}/update/{i}`.
7. Publish a `status` message with `status="ok"`, an honest `num_examples`, and
   the payload's `total_chunks` and `payload_sha256`.

Steps 5 and 7 are what actually matter for aggregation: without a matching
architecture the averaged weights are meaningless, and without an accurate
`num_examples` the FedAvg weighting is wrong.
