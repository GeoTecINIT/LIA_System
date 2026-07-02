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
    def __init__(self, config: NodeConfig) -> None:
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
        if rc != 0:
            log.warning("Unexpected MQTT disconnection (rc=%s), auto-reconnect enabled", rc)
        else:
            log.info("MQTT disconnected cleanly")

    def on_message(self, _client: mqtt.Client, _userdata, msg: mqtt.MQTTMessage) -> None:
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
            threading.Thread(target=self.process_cycle, args=(cycle_id,), daemon=True).start()

    def handle_model_chunk(self, parts: list[str], payload: bytes) -> None:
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
            if self.active.chunks.complete(self.active.total_chunks) and not self.active.processing_started:
                self.active.processing_started = True
                self.busy = True
                should_start = True
        if should_start:
            log.info("All model chunks received for cycle %s. Starting local training.", cycle_id)
            threading.Thread(target=self.process_cycle, args=(cycle_id,), daemon=True).start()

    def handle_aggregated_start(self, parts: list[str], payload: bytes) -> None:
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
        with self.lock:
            download = self.aggregated_downloads.get(cycle_id)
            if download is None or download.total_chunks <= 0 or not download.payload_sha256:
                return
            del self.aggregated_downloads[cycle_id]
        persist_aggregated_model(download)

    def process_cycle(self, cycle_id: str) -> None:
        start_time = time.perf_counter()
        try:
            with self.lock:
                active = self.active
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
    config = load_config()
    node = ClusterNode(config)

    def stop(_signum, _frame) -> None:
        log.info("Stopping cluster node")
        node.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    node.run_forever()


if __name__ == "__main__":
    main()
