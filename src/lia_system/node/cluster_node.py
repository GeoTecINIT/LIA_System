"""The federated client runtime: an MQTT-driven state machine.

Unlike the server, a node has no loop of its own -- it is purely reactive. After
connecting it announces itself and then waits, reacting to four kinds of inbound
message: a cycle announcement, a global-model chunk, an aggregated-model
announcement, and an aggregated-model chunk.

Two protocol realities shape the design:

* **Chunks can overtake their announcement.** MQTT guarantees no ordering across
  topics, so model chunks for a cycle routinely arrive before the ``start``
  message that describes them. They are parked in ``pending_chunks`` and adopted
  when the announcement catches up. Without this a node would silently miss the
  beginning of most cycles.
* **Either message can be the one that completes the payload.** Whichever arrives
  last discovers the model is fully assembled, so both handlers can start
  training. ``ActiveCycle.processing_started`` and ``self.busy`` ensure exactly
  one training thread is launched per cycle.

**Concurrency.** The paho network thread runs all four handlers; each completed
cycle spawns a short-lived daemon thread for training, so the network thread is
never blocked by a multi-second ``model.fit`` and the node keeps acknowledging
broker traffic while it trains. ``self.lock`` guards ``active``,
``pending_chunks``, ``aggregated_downloads`` and ``busy``.

Run with ``SENSOR_ID=<id> python -m lia_system.node.cluster_node``.
"""
from __future__ import annotations

import logging
import signal
import threading
import time

import paho.mqtt.client as mqtt

from lia_system.node.aggregated import save_aggregated_model as persist_aggregated_model
from lia_system.node.models import (
    EXPORT_TFLITE,
    LOCAL_MODEL_PATH,
    LOG_LEVEL,
    MQTT_MAX_PAYLOAD_BYTES,
    MQTT_QOS,
    SENSOR_DB_PATH,
    TEST_RATIO,
    TRAINING_MAX_READINGS,
    TRAINING_STRIDE,
    ActiveCycle,
    AggregatedModelDownload,
    NodeConfig,
    load_config,
)
from lia_system.node.publisher import publish_hello, publish_status, short_hash
from lia_system.node.training import train_and_publish_update
from lia_system.shared.protocol import (
    ARCHITECTURE,
    aggregated_model_subscription,
    aggregated_start_subscription,
    json_loads,
    model_subscription,
    require_base_message,
    start_subscription,
)
from lia_system.shared.weights_codec import ChunkBuffer

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("node")


class ClusterNode:
    """A federated client participating in one cluster.

    Attributes:
        config: Resolved runtime configuration.
        stop_event: Set by the signal handlers to end :meth:`run_forever`.
        lock: Guards all mutable state against the paho network thread and the
            spawned training threads.
        active: The cycle currently being processed, or ``None`` when idle.
        aggregated_downloads: In-progress aggregated-model downloads, keyed by
            cycle id. A dict rather than a single slot because an aggregated model
            may still be arriving when the next cycle begins.
        pending_chunks: Model chunks that arrived before their ``start``
            announcement, keyed by cycle id.
        busy: Whether a training thread is running. A node accepts one cycle at a
            time and declines any other while training.
        client: The paho MQTT client.
    """

    def __init__(self, config: NodeConfig) -> None:
        """Wire up MQTT callbacks and log the resolved configuration.

        The client id is deterministic (``fl-node-{cluster}-{sensor}``) rather
        than randomized as on the server: it makes a node identifiable on the
        broker, and reconnecting under the same id lets the broker retire the old
        session.

        Args:
            config: The configuration from
                :func:`lia_system.node.models.load_config`.
        """
        self.config = config
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.active: ActiveCycle | None = None
        self.aggregated_downloads: dict[str, AggregatedModelDownload] = {}
        self.pending_chunks: dict[str, ChunkBuffer] = {}
        self.busy = False
        self.client = mqtt.Client(client_id=f"fl-node-{config.cluster_id}-{config.sensor_id}")
        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message
        log.info(
            "Node configured sensor=%s cluster=%s broker=%s:%s db=%s local_model=%s "
            "stride=%s max_readings=%s test_ratio=%s qos=%s max_payload_bytes=%s tflite=%s",
            config.sensor_id,
            config.cluster_id,
            config.broker_host,
            config.broker_port,
            SENSOR_DB_PATH,
            LOCAL_MODEL_PATH,
            TRAINING_STRIDE,
            TRAINING_MAX_READINGS,
            TEST_RATIO,
            MQTT_QOS,
            MQTT_MAX_PAYLOAD_BYTES,
            EXPORT_TFLITE,
        )

    def on_connect(self, client: mqtt.Client, _userdata, _flags, rc: int) -> None:
        """Subscribe to all four cycle topics and announce this node.

        Runs again on every automatic reconnection, so subscriptions and the
        ``hello`` announcement are both restored after a broker outage.

        Args:
            client: The connected client, passed by paho.
            _userdata: Unused paho callback argument.
            _flags: Unused paho callback argument.
            rc: Connection result code; ``0`` means success.
        """
        if rc != 0:
            log.error("MQTT connection failed with rc=%s", rc)
            return
        start_sub = start_subscription(self.config.cluster_id)
        model_sub = model_subscription(self.config.cluster_id)
        aggregated_start_sub = aggregated_start_subscription(self.config.cluster_id)
        aggregated_model_sub = aggregated_model_subscription(self.config.cluster_id)
        log.info("Connected to MQTT broker %s:%s", self.config.broker_host, self.config.broker_port)
        client.subscribe(start_sub, qos=MQTT_QOS)
        client.subscribe(model_sub, qos=MQTT_QOS)
        client.subscribe(aggregated_start_sub, qos=MQTT_QOS)
        client.subscribe(aggregated_model_sub, qos=MQTT_QOS)
        log.info(
            "Subscribed to topics start=%s model=%s aggregated_start=%s aggregated_model=%s",
            start_sub,
            model_sub,
            aggregated_start_sub,
            aggregated_model_sub,
        )
        self.publish_hello()

    def on_disconnect(self, _client: mqtt.Client, _userdata, rc: int) -> None:
        """Log a disconnection; paho handles reconnecting on its own.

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

        Segment counts disambiguate the four subscriptions, which all overlap
        under ``fl/{cluster}/cycles/+/...``:

        * 5 segments ending ``start`` -- a new cycle announcement.
        * 6 segments with ``model`` in position 4 -- a global model chunk.
        * 6 segments ending ``aggregated/start`` -- an aggregated announcement.
        * 7 segments with ``aggregated/model`` -- an aggregated model chunk.

        Exceptions are caught and logged: this runs on paho's network thread,
        where an escaping exception would stop the node from receiving anything
        further.

        Args:
            _client: Unused paho callback argument.
            _userdata: Unused paho callback argument.
            msg: The received message.
        """
        parts = msg.topic.split("/")
        try:
            if len(parts) == 5 and parts[4] == "start":
                self.handle_start(parts, msg.payload)
            elif len(parts) == 6 and parts[4] == "model":
                self.handle_model_chunk(parts, msg.payload)
            elif len(parts) == 6 and parts[4] == "aggregated" and parts[5] == "start":
                self.handle_aggregated_start(parts, msg.payload)
            elif len(parts) == 7 and parts[4] == "aggregated" and parts[5] == "model":
                self.handle_aggregated_chunk(parts, msg.payload)
        except Exception:
            log.exception("Failed to process MQTT message on topic %s", msg.topic)

    def handle_start(self, parts: list[str], payload: bytes) -> None:
        """Accept or decline a newly announced cycle.

        A cycle is declined, with an explanatory ``skipped`` status, when the
        server advertises an architecture this node does not implement, or when
        the node is still training for an earlier cycle. Declining explicitly
        rather than staying silent is what lets the server distinguish a busy node
        from a dead one in its metadata.

        On acceptance, any chunks that arrived ahead of this announcement are
        adopted from ``pending_chunks``. If they already constitute the whole
        model, training starts immediately from here rather than waiting for a
        chunk that will never come.

        Args:
            parts: The topic split on ``/``.
            payload: The raw JSON payload.

        Raises:
            ValueError: Propagated from :func:`require_base_message`; caught and
                logged by :meth:`on_message`.
        """
        cluster_id, cycle_id = parts[1], parts[3]
        message = json_loads(payload)
        require_base_message(message, self.config.cluster_id, cycle_id)
        if message.get("architecture") != ARCHITECTURE:
            log.warning(
                "Skipping cycle %s because architecture=%s is unsupported",
                cycle_id,
                message.get("architecture"),
            )
            self.publish_status(cycle_id, "skipped", error="Unsupported architecture.")
            return

        with self.lock:
            if self.busy:
                log.warning("Skipping cycle %s because node is busy", cycle_id)
                self.publish_status(cycle_id, "skipped", error="Node is busy with another cycle.")
                return
            # Adopt any chunks that beat the announcement here; a fresh buffer if
            # none did.
            chunks = self.pending_chunks.pop(cycle_id, ChunkBuffer())
            self.active = ActiveCycle(
                cycle_id=cycle_id,
                local_epochs=int(message.get("local_epochs", 2)),
                batch_size=int(message.get("batch_size", 64)),
                total_chunks=int(message["total_chunks"]),
                payload_sha256=str(message["payload_sha256"]),
                chunks=chunks,
            )
            should_start = self.active.chunks.complete(self.active.total_chunks)
            if should_start:
                self.active.processing_started = True
                self.busy = True
        log.info(
            "Accepted cycle %s epochs=%s batch_size=%s chunks=%s payload_sha=%s pending_chunks_ready=%s",
            cycle_id,
            self.active.local_epochs if self.active else message.get("local_epochs"),
            self.active.batch_size if self.active else message.get("batch_size"),
            message["total_chunks"],
            short_hash(str(message["payload_sha256"])),
            should_start,
        )
        if should_start:
            # Train off the network thread so paho keeps servicing the broker.
            threading.Thread(target=self.process_cycle, args=(cycle_id,), daemon=True).start()

    def handle_model_chunk(self, parts: list[str], payload: bytes) -> None:
        """Store a global-model chunk, buffering it if the cycle is not yet known.

        Chunks whose cycle has not been announced go to ``pending_chunks`` for
        :meth:`handle_start` to adopt. Chunks for the active cycle go straight to
        its buffer, and the one that completes the payload starts training.

        Args:
            parts: The topic split on ``/``.
            payload: The raw chunk bytes.
        """
        cluster_id, cycle_id, chunk_index = parts[1], parts[3], int(parts[5])
        if cluster_id != self.config.cluster_id:
            return
        should_start = False
        with self.lock:
            if self.active is None or self.active.cycle_id != cycle_id:
                buffer = self.pending_chunks.setdefault(cycle_id, ChunkBuffer())
                buffer.add(chunk_index, payload)
                log.debug(
                    "Buffered early model chunk cycle=%s chunk=%s size=%s bytes",
                    cycle_id,
                    chunk_index,
                    len(payload),
                )
                return
            self.active.chunks.add(chunk_index, payload)
            log.debug(
                "Received model chunk cycle=%s chunk=%s/%s size=%s bytes",
                cycle_id,
                chunk_index + 1,
                self.active.total_chunks,
                len(payload),
            )
            # processing_started makes this a one-shot: with QoS 1 the final chunk
            # can be delivered more than once, and each delivery would otherwise
            # spawn its own training thread.
            if self.active.chunks.complete(self.active.total_chunks) and not self.active.processing_started:
                self.active.processing_started = True
                self.busy = True
                should_start = True
        if should_start:
            log.info("All model chunks received for cycle %s. Starting local training.", cycle_id)
            threading.Thread(target=self.process_cycle, args=(cycle_id,), daemon=True).start()

    def handle_aggregated_start(self, parts: list[str], payload: bytes) -> None:
        """Record the announcement of an aggregated model broadcast.

        Any chunks that arrived first are carried over into the newly created
        download record, and if they already complete the payload it is saved
        straight away.

        Args:
            parts: The topic split on ``/``.
            payload: The raw JSON payload.

        Raises:
            ValueError: Propagated from :func:`require_base_message`; caught and
                logged by :meth:`on_message`.
        """
        cluster_id, cycle_id = parts[1], parts[3]
        if cluster_id != self.config.cluster_id:
            return
        message = json_loads(payload)
        require_base_message(message, self.config.cluster_id, cycle_id)
        if message.get("architecture") != ARCHITECTURE:
            log.warning(
                "Ignoring aggregated model for cycle %s because architecture=%s is unsupported",
                cycle_id,
                message.get("architecture"),
            )
            return
        with self.lock:
            # Preserve chunks buffered by handle_aggregated_chunk before this
            # announcement arrived; only the metadata is new.
            existing = self.aggregated_downloads.get(cycle_id)
            chunks = existing.chunks if existing else ChunkBuffer()
            self.aggregated_downloads[cycle_id] = AggregatedModelDownload(
                cycle_id=cycle_id,
                total_chunks=int(message["total_chunks"]),
                payload_sha256=str(message["payload_sha256"]),
                chunks=chunks,
            )
            ready = chunks.complete(int(message["total_chunks"]))
        log.info(
            "Aggregated model announced cycle=%s chunks=%s payload_bytes=%s sha=%s ready=%s",
            cycle_id,
            message["total_chunks"],
            message.get("payload_size_bytes"),
            short_hash(str(message["payload_sha256"])),
            ready,
        )
        if ready:
            self.save_aggregated_model(cycle_id)

    def handle_aggregated_chunk(self, parts: list[str], payload: bytes) -> None:
        """Store an aggregated-model chunk, creating a placeholder if needed.

        When chunks precede the announcement, a placeholder download is created
        with ``total_chunks=0`` and an empty digest. Those sentinel values mean
        "metadata not yet known", so saving is deferred until
        :meth:`handle_aggregated_start` supplies them -- the payload can never be
        saved unverified.

        Args:
            parts: The topic split on ``/``.
            payload: The raw chunk bytes.
        """
        cluster_id, cycle_id, chunk_index = parts[1], parts[3], int(parts[6])
        if cluster_id != self.config.cluster_id:
            return
        should_save = False
        with self.lock:
            download = self.aggregated_downloads.get(cycle_id)
            if download is None:
                download = AggregatedModelDownload(
                    cycle_id=cycle_id,
                    total_chunks=0,
                    payload_sha256="",
                    chunks=ChunkBuffer(),
                )
                self.aggregated_downloads[cycle_id] = download
            download.chunks.add(chunk_index, payload)
            log.debug(
                "Received aggregated chunk cycle=%s chunk=%s total=%s size=%s bytes",
                cycle_id,
                chunk_index,
                download.total_chunks or "unknown",
                len(payload),
            )
            should_save = download.total_chunks > 0 and download.chunks.complete(download.total_chunks)
        if should_save:
            self.save_aggregated_model(cycle_id)

    def save_aggregated_model(self, cycle_id: str) -> None:
        """Persist a completed aggregated-model download and drop its state.

        The record is removed from ``aggregated_downloads`` *before* the write, so
        a duplicate final chunk cannot trigger a second save, and so completed
        downloads do not accumulate over a long-running federation.

        The actual write happens outside the lock: it deserializes weights and
        touches the disk, and holding the lock across that would stall the network
        thread.

        Args:
            cycle_id: The cycle whose aggregated model should be saved. Ignored if
                its metadata has not arrived yet.
        """
        with self.lock:
            download = self.aggregated_downloads.get(cycle_id)
            if download is None or download.total_chunks <= 0 or not download.payload_sha256:
                return
            del self.aggregated_downloads[cycle_id]
        persist_aggregated_model(download)

    def process_cycle(self, cycle_id: str) -> None:
        """Run one cycle's local training on a worker thread and report the result.

        Failures are classified deliberately, because the server treats the two
        differently in its metadata:

        * :class:`ValueError` -- an expected local-data condition (no database,
          too few readings, a digest mismatch). Reported as ``"skipped"`` at
          warning level, without a stack trace.
        * Any other exception -- an unexpected fault. Reported as ``"error"`` with
          a full traceback.

        The ``finally`` block always clears ``busy``, so a node can never be
        wedged out of the federation by a failed round.

        Args:
            cycle_id: The cycle to process.
        """
        start_time = time.perf_counter()
        try:
            with self.lock:
                active = self.active
            # The active cycle can be replaced while this thread starts up; if so,
            # this work is stale and must not publish under the new cycle's id.
            if active is None or active.cycle_id != cycle_id:
                log.warning("Cannot process cycle %s because active cycle changed", cycle_id)
                return
            result = train_and_publish_update(self.client, self.config, active)
            self.publish_status(
                cycle_id,
                "ok",
                num_examples=result.num_examples,
                train_loss=result.train_loss,
                train_mae=result.train_mae,
                total_chunks=result.total_chunks,
                payload_sha256=result.payload_sha256,
            )
            log.info("Finished cycle %s with %s samples", cycle_id, result.num_examples)
        except ValueError as exc:
            log.warning("Skipping cycle %s: %s", cycle_id, exc)
            self.publish_status(cycle_id, "skipped", error=str(exc))
        except Exception as exc:
            log.exception("Cycle %s failed", cycle_id)
            self.publish_status(cycle_id, "error", error=str(exc))
        finally:
            elapsed = time.perf_counter() - start_time
            log.info("Cycle %s local processing finished in %.2fs", cycle_id, elapsed)
            with self.lock:
                if self.active and self.active.cycle_id == cycle_id:
                    self.active = None
                self.busy = False

    def publish_hello(self) -> None:
        """Announce this node on the cluster's hello topic."""
        publish_hello(self.client, self.config)

    def publish_status(
        self,
        cycle_id: str,
        status: str,
        *,
        num_examples: int = 0,
        train_loss: float | None = None,
        train_mae: float | None = None,
        total_chunks: int | None = None,
        payload_sha256: str | None = None,
        error: str | None = None,
    ) -> None:
        """Report a cycle outcome, binding this node's client and config.

        See :func:`lia_system.node.publisher.publish_status` for the meaning of
        each argument.
        """
        publish_status(
            self.client,
            self.config,
            cycle_id,
            status,
            num_examples=num_examples,
            train_loss=train_loss,
            train_mae=train_mae,
            total_chunks=total_chunks,
            payload_sha256=payload_sha256,
            error=error,
        )

    def _connect_with_retry(self) -> None:
        """Connect to the broker, retrying with exponential backoff up to 30s.

        Nodes routinely start before the broker is ready under Docker Compose, and
        an edge deployment may boot before the network is up. The backoff waits on
        ``stop_event`` so shutdown stays responsive.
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

    def run_forever(self) -> None:
        """Connect and idle until shutdown, letting the callbacks do the work.

        The main thread only parks here: paho's network thread drives every
        handler, and training runs on threads those handlers spawn. It ticks on
        ``stop_event`` once a second rather than blocking indefinitely so that
        signals are handled promptly.
        """
        log.info("Starting node MQTT loop")
        self._connect_with_retry()
        self.client.loop_start()
        try:
            while not self.stop_event.wait(1.0):
                pass
        finally:
            log.info("Stopping node MQTT loop")
            self.client.loop_stop()
            self.client.disconnect()


def main() -> None:
    """Entry point: build the node, install signal handlers, run until stopped.

    Note that an in-flight training round is not waited for: training threads are
    daemons, so a stop during local training ends the process without publishing
    that round's update. The server simply counts the node as absent for that
    cycle.

    Raises:
        ValueError: From :func:`lia_system.node.models.load_config` if
            ``SENSOR_ID`` is not set.
    """
    config = load_config()
    node = ClusterNode(config)

    def stop(_signum, _frame) -> None:
        """Request a graceful shutdown; the node unwinds on its own."""
        log.info("Stopping cluster node")
        node.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    node.run_forever()


if __name__ == "__main__":
    main()
