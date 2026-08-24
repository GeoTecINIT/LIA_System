"""The aggregation server runtime: the federated cycle loop.

One process per cluster. :class:`ClusterServer` owns the global model and repeats
a fixed cycle for as long as it runs:

1. Mint a cycle id and publish the current global model to every client.
2. Wait ``round_timeout_seconds`` while clients train locally and report back.
3. Partition the responses, and if at least ``min_clients`` produced verified
   weights, average them with FedAvg, save the result, and broadcast it.
4. Record the outcome to JSONL and (optionally) MLflow, then sleep until the next
   cycle.

**Concurrency.** Two threads touch this object. The paho network thread runs
:meth:`ClusterServer.on_message` and everything it dispatches to, while the main
thread runs :meth:`ClusterServer.run_forever`. All shared mutable state --
``current_cycle_id`` and ``updates`` -- is guarded by ``self.lock``. All waiting
is done on ``self.stop_event`` rather than :func:`time.sleep`, so a SIGTERM
interrupts the process promptly instead of after a full cycle interval.

Run with ``python -m lia_system.server.cluster_server``.
"""
from __future__ import annotations

import logging
import signal
import threading
import time
import uuid

import paho.mqtt.client as mqtt

from lia_system.server.metadata import write_cycle_metadata
from lia_system.server.mlflow_tracking import init_mlflow, log_aggregation_cycle, log_skipped_cycle
from lia_system.server.models import (
    EXPORT_TFLITE,
    LOG_LEVEL,
    MQTT_MAX_PAYLOAD_BYTES,
    MQTT_QOS,
    ClientUpdate,
    ServerConfig,
    load_config,
)
from lia_system.server.publisher import publish_aggregated_model, publish_cycle, short_hash
from lia_system.shared.env import load_env_files
from lia_system.shared.fedavg import average_weights
from lia_system.shared.model import build_model, load_or_create_model, save_model
from lia_system.shared.protocol import (
    json_loads,
    new_cycle_id,
    require_base_message,
    server_status_subscription,
    server_updates_subscription,
)
from lia_system.shared.tflite_export import export_tflite_best_effort
from lia_system.shared.weights_codec import deserialize_weights

# Must run before logging is configured so that LOG_LEVEL can come from a .env file.
load_env_files("server")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("server")


class ClusterServer:
    """Aggregation server for a single federated cluster.

    Attributes:
        config: Resolved runtime configuration.
        model_path: Where the global ``.keras`` model is persisted.
        metadata_path: Where the per-cycle JSONL audit trail is appended.
        stop_event: Set by the signal handlers; every wait loop watches it.
        lock: Guards ``current_cycle_id`` and ``updates`` against the paho
            network thread.
        current_cycle_id: The cycle currently accepting updates, or ``None``
            between cycles. Messages for any other cycle are discarded.
        updates: Per-client state for the current cycle, keyed by sensor id.
        client: The paho MQTT client.
        model: The in-memory global model.
    """

    def __init__(self, config: ServerConfig) -> None:
        """Set up paths, MQTT callbacks and the initial global model.

        The model is loaded from disk if one exists, so restarting the server
        resumes the federation rather than discarding its progress. MLflow
        initialization is pushed onto a daemon thread because its reachability
        probe can block, and the cycle loop should not wait for it.

        The MQTT client id carries a random suffix so that a restarted server does
        not collide with a stale session still held by the broker.

        Args:
            config: The configuration produced by
                :func:`lia_system.server.models.load_config`.
        """
        self.config = config
        self.model_path = config.data_dir / "models" / f"cluster_{config.cluster_id}_gru.keras"
        self.metadata_path = config.data_dir / "metadata" / f"cluster_{config.cluster_id}_rounds.jsonl"
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.current_cycle_id: str | None = None
        self.updates: dict[str, ClientUpdate] = {}
        self.client = mqtt.Client(client_id=f"fl-server-{config.cluster_id}-{uuid.uuid4().hex[:8]}")
        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message
        self.model = load_or_create_model(self.model_path)
        threading.Thread(target=init_mlflow, args=(config,), daemon=True).start()
        log.info(
            "Server configured cluster=%s broker=%s:%s data_dir=%s model_path=%s metadata_path=%s "
            "interval=%ss timeout=%ss local_epochs=%s batch_size=%s min_clients=%s qos=%s max_payload_bytes=%s tflite=%s",
            config.cluster_id,
            config.broker_host,
            config.broker_port,
            config.data_dir,
            self.model_path,
            self.metadata_path,
            config.training_interval_seconds,
            config.round_timeout_seconds,
            config.local_epochs,
            config.batch_size,
            config.min_clients,
            MQTT_QOS,
            MQTT_MAX_PAYLOAD_BYTES,
            EXPORT_TFLITE,
        )

    def on_connect(self, client: mqtt.Client, _userdata, _flags, rc: int) -> None:
        """Subscribe to the client update and status topics once connected.

        Subscribing here rather than after :meth:`connect` is required: paho
        re-runs this callback on every automatic reconnection, so the
        subscriptions are restored after a broker outage without extra logic.

        Args:
            client: The connected client, passed by paho.
            _userdata: Unused paho callback argument.
            _flags: Unused paho callback argument.
            rc: Connection result code; ``0`` means success.
        """
        if rc != 0:
            log.error("MQTT connection failed with rc=%s", rc)
            return
        update_sub = server_updates_subscription(self.config.cluster_id)
        status_sub = server_status_subscription(self.config.cluster_id)
        log.info("Connected to MQTT broker %s:%s", self.config.broker_host, self.config.broker_port)
        client.subscribe(update_sub, qos=MQTT_QOS)
        client.subscribe(status_sub, qos=MQTT_QOS)
        log.info("Subscribed to topics updates=%s status=%s", update_sub, status_sub)

    def on_disconnect(self, _client: mqtt.Client, _userdata, rc: int) -> None:
        """Log a disconnection, distinguishing a clean close from a drop.

        No reconnection is attempted here: paho's own automatic reconnect handles
        it, and :meth:`on_connect` restores the subscriptions.

        Args:
            _client: Unused paho callback argument.
            _userdata: Unused paho callback argument.
            rc: Disconnect reason code; ``0`` means the close was requested.
        """
        if rc != 0:
            log.warning("Unexpected MQTT disconnection (rc=%s), auto-reconnect enabled", rc)
        else:
            log.info("MQTT disconnected cleanly")

    def on_message(self, _client: mqtt.Client, _userdata, msg: mqtt.MQTTMessage) -> None:
        """Route an inbound message to its handler by topic shape.

        Both subscriptions are wildcards, so messages are dispatched on segment
        count and position:
        ``fl/{cluster}/cycles/{cycle}/clients/{sensor}/update/{i}`` has 8 segments,
        ``fl/{cluster}/cycles/{cycle}/clients/{sensor}/status`` has 7. Anything
        else is ignored.

        Exceptions are caught and logged rather than propagated: this runs on
        paho's network thread, where an escaping exception would tear down message
        processing for the whole server. One malformed client message must not
        stop the federation.

        Args:
            _client: Unused paho callback argument.
            _userdata: Unused paho callback argument.
            msg: The received message.
        """
        parts = msg.topic.split("/")
        try:
            if len(parts) == 8 and parts[4] == "clients" and parts[6] == "update":
                self.handle_update_chunk(parts, msg.payload)
            elif len(parts) == 7 and parts[4] == "clients" and parts[6] == "status":
                self.handle_status(parts, msg.payload)
        except Exception:
            log.exception("Failed to process MQTT message on topic %s", msg.topic)

    def handle_update_chunk(self, parts: list[str], payload: bytes) -> None:
        """Store one binary chunk of a client's weight update.

        Chunks for any cycle other than the current one are dropped. This is what
        stops a straggler that finished after its round timed out from corrupting
        the next round's aggregation.

        Args:
            parts: The topic split on ``/``.
            payload: The raw chunk bytes.
        """
        cluster_id, cycle_id, sensor_id, chunk_index = parts[1], parts[3], parts[5], int(parts[7])
        if cluster_id != self.config.cluster_id:
            return
        with self.lock:
            if cycle_id != self.current_cycle_id:
                log.debug("Ignoring update for old cycle %s from %s", cycle_id, sensor_id)
                return
            update = self.updates.setdefault(sensor_id, ClientUpdate(sensor_id=sensor_id))
            update.chunks.add(chunk_index, payload)
            log.debug(
                "Received update chunk cycle=%s sensor=%s chunk=%s size=%s bytes",
                cycle_id,
                sensor_id,
                chunk_index,
                len(payload),
            )
            self.try_finalize_update(update)

    def handle_status(self, parts: list[str], payload: bytes) -> None:
        """Record a client's reported outcome and payload announcement.

        The status message carries both the training metrics and the
        ``total_chunks`` / ``payload_sha256`` needed to reassemble and verify that
        client's weights, so it is also what makes finalization possible.

        Args:
            parts: The topic split on ``/``.
            payload: The raw JSON payload.

        Raises:
            ValueError: Propagated from :func:`require_base_message` for a message
                from another cluster, cycle or schema version. Caught and logged
                by :meth:`on_message`.
        """
        cluster_id, cycle_id, sensor_id = parts[1], parts[3], parts[5]
        if cluster_id != self.config.cluster_id:
            return
        message = json_loads(payload)
        require_base_message(message, self.config.cluster_id, cycle_id)
        with self.lock:
            if cycle_id != self.current_cycle_id:
                log.debug("Ignoring status for old cycle %s from %s", cycle_id, sensor_id)
                return
            update = self.updates.setdefault(sensor_id, ClientUpdate(sensor_id=sensor_id))
            update.status = str(message.get("status", "unknown"))
            update.error = message.get("error")
            update.num_examples = int(message.get("num_examples", 0) or 0)
            update.train_loss = _optional_float(message.get("train_loss"))
            update.train_mae = _optional_float(message.get("train_mae"))
            update.total_chunks = _optional_int(message.get("total_chunks"))
            update.payload_sha256 = message.get("payload_sha256")
            self.try_finalize_update(update)
            log.info(
                "Client %s status=%s samples=%s loss=%s mae=%s chunks=%s sha=%s error=%s",
                sensor_id,
                update.status,
                update.num_examples,
                update.train_loss,
                update.train_mae,
                update.total_chunks,
                short_hash(update.payload_sha256),
                update.error,
            )

    def try_finalize_update(self, update: ClientUpdate) -> None:
        """Reassemble a client's weights, if everything needed has now arrived.

        Called from **both** inbound paths -- after every chunk and after the
        status message -- because MQTT gives no ordering guarantee between the
        two topics. Whichever arrives last is the one that finds the update
        complete and performs the reassembly; the other calls are cheap no-ops.
        The ``update.weights is not None`` guard makes the operation idempotent,
        which matters because QoS 1 permits duplicate delivery.

        Setting ``update.weights`` is the single signal that this client is
        eligible for aggregation. The digest is verified inside
        :meth:`~lia_system.shared.weights_codec.ChunkBuffer.assemble`, so weights
        that fail verification never get set.

        Args:
            update: The client state to try to finalize. The caller must hold
                ``self.lock``.
        """
        if update.weights is not None:
            return
        if update.status != "ok" or not update.total_chunks or not update.payload_sha256:
            return
        if not update.chunks.complete(update.total_chunks):
            return
        payload = update.chunks.assemble(update.total_chunks, update.payload_sha256)
        update.weights = deserialize_weights(payload)
        log.info(
            "Finalized update sensor=%s samples=%s payload_bytes=%s layers=%s sha=%s",
            update.sensor_id,
            update.num_examples,
            len(payload),
            len(update.weights),
            short_hash(update.payload_sha256),
        )

    def _connect_with_retry(self) -> None:
        """Connect to the broker, retrying with exponential backoff up to 30s.

        Under Docker Compose the server frequently starts before the broker is
        accepting connections, so failing fast here would just crash-loop the
        container. Backoff waits on ``stop_event``, so the retry loop is
        interruptible by a shutdown signal.
        """
        delay = 1.0
        while not self.stop_event.is_set():
            try:
                self.client.connect(self.config.broker_host, self.config.broker_port, keepalive=60)
                log.info("Connected to MQTT broker %s:%s", self.config.broker_host, self.config.broker_port)
                return
            except Exception as exc:
                log.warning("MQTT connection failed (%s), retrying in %.1fs...", exc, delay)
                self.stop_event.wait(delay)
                delay = min(delay * 2, 30.0)

    def connect(self) -> None:
        """Connect to the broker and start paho's background network thread."""
        log.info("Connecting to MQTT broker %s:%s", self.config.broker_host, self.config.broker_port)
        self._connect_with_retry()
        self.client.loop_start()

    def close(self) -> None:
        """Signal shutdown and tear down the MQTT connection cleanly."""
        log.info("Closing server MQTT connection")
        self.stop_event.set()
        self.client.loop_stop()
        self.client.disconnect()

    def wait_for_updates(self) -> list[ClientUpdate]:
        """Hold the collection window open, then snapshot what arrived.

        The window is a fixed wall-clock duration rather than a wait for a
        specific number of clients: the server does not know the federation's
        membership in advance, and a client that has crashed would otherwise block
        the round forever. Clients that miss the window are simply not counted.

        The wait ticks once a second on ``stop_event`` so that shutdown is prompt.

        Returns:
            A snapshot of the per-client state accumulated this cycle, including
            clients that reported an error or whose payload never completed. The
            partitioning happens later, in :meth:`aggregate_cycle`.
        """
        deadline = time.time() + self.config.round_timeout_seconds
        log.info("Waiting %.0fs for client updates", self.config.round_timeout_seconds)
        while time.time() < deadline and not self.stop_event.is_set():
            self.stop_event.wait(1.0)
        if self.stop_event.is_set():
            log.info("Stop requested while waiting for client updates")
        with self.lock:
            updates = list(self.updates.values())
        log.info("Update window closed. Received status/update records from %s clients", len(updates))
        return updates

    def aggregate_cycle(self, cycle_id: str, updates: list[ClientUpdate]) -> None:
        """Average the eligible updates and publish the new global model.

        The responses are partitioned three ways:

        * **accepted** -- reported ``ok``, weights reassembled and verified, and a
          positive sample count. Only these are averaged.
        * **skipped** -- the client itself reported a non-``ok`` status. Expected
          and benign, e.g. a node with too little local data.
        * **incomplete** -- the client reported ``ok`` but its weights never
          arrived intact, or it claimed zero samples. This is the anomalous case
          (a lost chunk, a digest mismatch, a client that timed out mid-transfer),
          so it is logged as a warning with per-client detail.

        If too few clients were accepted the global model is deliberately left
        untouched: overwriting it from one client would discard the federation and
        converge to that client's local optimum. The cycle is still recorded.

        On success the aggregated weights are loaded into a **freshly built**
        model rather than into ``self.model``, which guarantees a clean optimizer
        state and no residue from the previous round.

        Args:
            cycle_id: The cycle being aggregated.
            updates: The snapshot returned by :meth:`wait_for_updates`.
        """
        accepted = [update for update in updates if update.status == "ok" and update.weights is not None and update.num_examples > 0]
        skipped = [update for update in updates if update.status != "ok"]
        incomplete = [
            update
            for update in updates
            if update.status == "ok" and (update.weights is None or update.num_examples <= 0)
        ]
        if incomplete:
            log.warning(
                "Cycle %s has incomplete ok updates: %s",
                cycle_id,
                [
                    {
                        "sensor_id": update.sensor_id,
                        "samples": update.num_examples,
                        "chunks": update.total_chunks,
                        "has_weights": update.weights is not None,
                    }
                    for update in incomplete
                ],
            )
        if len(accepted) < self.config.min_clients:
            log.warning(
                "Cycle %s skipped aggregation: accepted clients=%s min_clients=%s",
                cycle_id,
                len(accepted),
                self.config.min_clients,
            )
            self.write_metadata(cycle_id, accepted, skipped, aggregated=False)
            log_skipped_cycle(self.config, cycle_id, accepted, skipped)
            return

        weights = [update.weights for update in accepted if update.weights is not None]
        sample_counts = [update.num_examples for update in accepted]
        log.info(
            "Aggregating cycle %s clients=%s samples=%s client_ids=%s",
            cycle_id,
            len(accepted),
            sum(sample_counts),
            [update.sensor_id for update in accepted],
        )
        averaged = average_weights(weights, sample_counts)
        self.model = build_model()
        self.model.set_weights(averaged)
        save_model(self.model, self.model_path)
        tflite_path = self.model_path.with_suffix(".tflite") if EXPORT_TFLITE else None
        if EXPORT_TFLITE:
            export_tflite_best_effort(self.model, tflite_path)
        log_aggregation_cycle(
            self.config, cycle_id, accepted, skipped,
            self.model_path, tflite_path, model=self.model,
        )
        log.info("Saved aggregated model to %s", self.model_path)
        log.info("Cycle %s aggregated %s clients and %s samples", cycle_id, len(accepted), sum(sample_counts))
        publish_aggregated_model(self.client, self.config, self.model, cycle_id)
        self.write_metadata(cycle_id, accepted, skipped, aggregated=True)

    def write_metadata(
        self,
        cycle_id: str,
        accepted: list[ClientUpdate],
        skipped: list[ClientUpdate],
        aggregated: bool,
    ) -> None:
        """Append this cycle's outcome to the JSONL audit trail.

        Args:
            cycle_id: The cycle being recorded.
            accepted: Updates that entered aggregation.
            skipped: Updates whose client reported a failure.
            aggregated: Whether aggregation actually ran.
        """
        write_cycle_metadata(
            self.metadata_path,
            self.model_path,
            self.config,
            cycle_id,
            accepted,
            skipped,
            aggregated,
        )

    def run_forever(self) -> None:
        """Run federated cycles until a shutdown signal arrives.

        Each iteration is individually wrapped in a try/except so that one failed
        cycle -- a broker hiccup, a malformed client payload, a disk error -- costs
        one round rather than the server process. The failed cycle's state is
        cleared and the loop sleeps before retrying.

        The check after :meth:`wait_for_updates` matters: without it a server
        stopped mid-round would aggregate a partial, truncated federation on its
        way out.
        """
        self.connect()
        try:
            while not self.stop_event.is_set():
                try:
                    cycle_id = new_cycle_id(self.config.cluster_id)
                    log.info("Starting federated cycle %s", cycle_id)
                    with self.lock:
                        self.current_cycle_id = cycle_id
                        self.updates = {}
                    publish_cycle(self.client, self.config, self.model, cycle_id)
                    updates = self.wait_for_updates()
                    if self.stop_event.is_set():
                        log.info("Federated cycle %s interrupted before aggregation", cycle_id)
                        with self.lock:
                            self.current_cycle_id = None
                        break
                    self.aggregate_cycle(cycle_id, updates)
                    with self.lock:
                        self.current_cycle_id = None
                    self.sleep_until_next_cycle()
                except Exception:
                    log.exception("Federated cycle failed, will retry after interval")
                    with self.lock:
                        self.current_cycle_id = None
                        self.updates = {}
                    self.sleep_until_next_cycle()
        finally:
            self.close()

    def sleep_until_next_cycle(self) -> None:
        """Wait out the inter-cycle interval, interruptibly.

        Ticks at most once a second on ``stop_event`` instead of sleeping for the
        whole interval, so a long ``TRAINING_INTERVAL_MINUTES`` does not delay
        shutdown by minutes.
        """
        interval = self.config.training_interval_seconds
        log.info("Next federated cycle in %s seconds", interval)
        deadline = time.time() + interval
        while time.time() < deadline and not self.stop_event.is_set():
            remaining = deadline - time.time()
            self.stop_event.wait(min(1.0, remaining))
        if self.stop_event.is_set():
            log.info("Stop requested while waiting for next federated cycle")


def _optional_float(value) -> float | None:
    """Coerce a JSON value to ``float``, preserving ``None``.

    Clients report ``null`` for metrics they could not compute, and that must stay
    distinguishable from a genuine ``0.0``.
    """
    if value is None:
        return None
    return float(value)


def _optional_int(value) -> int | None:
    """Coerce a JSON value to ``int``, preserving ``None``."""
    if value is None:
        return None
    return int(value)


def main() -> None:
    """Entry point: build the server, install signal handlers, run the loop.

    SIGINT and SIGTERM both set ``stop_event`` rather than terminating outright,
    which lets the current cycle unwind and the MQTT connection close cleanly --
    the graceful stop ``docker compose down`` depends on.
    """
    config = load_config()
    server = ClusterServer(config)

    def stop(_signum, _frame) -> None:
        """Request a graceful shutdown; the server unwinds on its own."""
        log.info("Stopping cluster server")
        server.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    server.run_forever()


if __name__ == "__main__":
    main()
