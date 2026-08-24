"""Asynchronous tailing of container logs, for an external platform's log viewer.

Like :mod:`lia_system.platform_adapter`, this module is an integration helper: it
is imported by nothing in the federated runtime and is not used by the Docker
Compose demo, where ``docker compose logs`` already serves the purpose. It exists
so that a host platform with an async web layer can offer a live log view of the
federation's containers.

Each watched container gets one background task that reads the Docker log stream
and does two things with every line: appends it to ``logs/{container}.log`` as
JSON Lines, so history survives a page reload, and fans it out to any live
subscribers for streaming to a browser over WebSocket or SSE.

Streams are reference-counted: several viewers can subscribe to the same
container, and the underlying Docker stream is only torn down when the last one
leaves.

**This module is not thread-safe and assumes a single asyncio event loop.** The
module-level registries are plain dicts with no locking, so all calls must come
from the same loop. Note also that ``LOG_DIR`` is a relative path, resolved
against the host process's working directory.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import docker
import docker.errors

# Destination for persisted log files, relative to the process working directory.
LOG_DIR = Path("logs")


@dataclass
class _StreamHandle:
    """A running tail task and how many subscribers depend on it.

    Attributes:
        task: The asyncio task running :func:`_tail_container`.
        refcount: Number of outstanding :func:`start_stream` calls. The task is
            cancelled when this reaches zero.
    """

    task: asyncio.Task
    refcount: int = 1


# Active tail tasks, keyed by container name.
_streams: dict[str, _StreamHandle] = {}

# Live subscriber queues, keyed by container name. Independent of _streams: a
# subscriber may attach before the stream starts, or linger after it ends.
_live_queues: dict[str, set[asyncio.Queue]] = {}


def log_path(container_name: str) -> Path:
    """Return the on-disk log file path for a container.

    Args:
        container_name: Name of the container.

    Returns:
        The ``logs/{container_name}.log`` path.
    """
    return LOG_DIR / f"{container_name}.log"


def subscribe(container_name: str) -> asyncio.Queue:
    """Register a live subscriber for a container's log lines.

    The queue is bounded at 500 entries. A consumer that falls behind loses the
    oldest lines rather than blocking the tail task -- see :func:`_fanout`.

    Args:
        container_name: Container to subscribe to.

    Returns:
        A queue that will receive JSON-encoded log payloads. The caller must pass
        it back to :func:`unsubscribe` when finished.
    """
    queue: asyncio.Queue = asyncio.Queue(maxsize=500)
    _live_queues.setdefault(container_name, set()).add(queue)
    return queue


def unsubscribe(container_name: str, queue: asyncio.Queue) -> None:
    """Remove a live subscriber. Safe to call for an unknown queue.

    Args:
        container_name: Container the queue was subscribed to.
        queue: The queue returned by :func:`subscribe`.
    """
    subs = _live_queues.get(container_name)
    if subs:
        subs.discard(queue)


async def start_stream(container_name: str) -> None:
    """Start tailing a container, or take a reference on an existing tail.

    Reference counting means several viewers watching the same container share one
    Docker log stream instead of opening one each.

    Args:
        container_name: Container to tail.
    """
    if container_name in _streams:
        _streams[container_name].refcount += 1
        return
    LOG_DIR.mkdir(exist_ok=True)
    task = asyncio.create_task(_tail_container(container_name))
    _streams[container_name] = _StreamHandle(task=task)


async def stop_stream(container_name: str) -> None:
    """Release a reference on a container's tail, cancelling it when unused.

    Awaits the cancelled task so the file handle is closed before returning.

    Args:
        container_name: Container to stop tailing. Unknown names are ignored.
    """
    handle = _streams.get(container_name)
    if handle is None:
        return
    handle.refcount -= 1
    if handle.refcount <= 0:
        handle.task.cancel()
        try:
            await handle.task
        except asyncio.CancelledError:
            pass
        _streams.pop(container_name, None)


async def cancel_all() -> None:
    """Cancel every running tail task, ignoring reference counts.

    Intended for application shutdown, where the goal is to stop everything
    regardless of who still holds a reference.
    """
    for handle in list(_streams.values()):
        handle.task.cancel()
        try:
            await handle.task
        except asyncio.CancelledError:
            pass
    _streams.clear()


def _ts() -> str:
    """Return the current UTC time as an ISO-8601 ``...Z`` string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_payload(line: str, stream: str) -> str:
    """Wrap one log line in the JSON envelope used on disk and on the wire.

    The same representation is used for both, so a client replaying the file and
    a client receiving live lines parse identical objects.

    Args:
        line: The decoded log line.
        stream: ``"stdout"`` or ``"stderr"``.

    Returns:
        A compact JSON object with ``ts``, ``line`` and ``stream`` keys.
    """
    return json.dumps({"ts": _ts(), "line": line, "stream": stream}, separators=(",", ":"))


def _demux(chunk: bytes) -> tuple[str, bytes]:
    """Best-effort strip of Docker's 8-byte multiplexed log frame header.

    When a container has no TTY, Docker prefixes each frame with a header whose
    first byte is the stream type (1 = stdout, 2 = stderr) and whose next three
    bytes are zero. TTY-attached containers send raw bytes with no header. The
    signature check distinguishes the two, so both cases work without the caller
    knowing which it has.

    Args:
        chunk: A raw chunk from the Docker log iterator.

    Returns:
        A ``(stream_name, payload)`` pair, with the header removed if one was
        present.
    """
    if len(chunk) >= 8 and chunk[0] in (1, 2) and chunk[1:4] == b"\x00\x00\x00":
        stream = "stderr" if chunk[0] == 2 else "stdout"
        return stream, chunk[8:]
    return "stdout", chunk


def _next_chunk(log_iter):
    """Pull the next chunk from a blocking Docker log iterator.

    Exists to be run via :func:`asyncio.to_thread`: the Docker SDK's iterator is
    synchronous and blocks, which would stall the event loop if called directly.

    Args:
        log_iter: The generator returned by ``container.logs(stream=True)``.

    Returns:
        The next chunk, or ``None`` when the stream ends. ``StopIteration`` is
        converted because it cannot cross an ``await`` boundary.
    """
    try:
        return next(log_iter)
    except StopIteration:
        return None


def _fanout(container_name: str, payload: str) -> None:
    """Deliver a payload to every live subscriber, dropping oldest on overflow.

    A full queue means that subscriber is not keeping up. The oldest entry is
    discarded to make room for the newest, so one slow browser tab cannot stall
    the tail task or delay delivery to everyone else. Live viewers are expected to
    want recent lines; the complete history is always on disk.

    Every queue operation is guarded, because a subscriber can be racing to
    unsubscribe as this runs.

    Args:
        container_name: Container whose subscribers should receive the payload.
        payload: The JSON-encoded log line.
    """
    subs = _live_queues.get(container_name, set())
    for queue in list(subs):
        if queue.full():
            try:
                queue.get_nowait()
            except Exception:
                pass
        try:
            queue.put_nowait(payload)
        except Exception:
            pass


async def _tail_container(container_name: str) -> None:
    """Follow one container's logs until cancelled or the stream ends.

    Starts from the last 200 lines so a viewer attaching to a running container
    sees immediate context rather than an empty pane. Every line is appended to
    disk and flushed before being fanned out, so a client that reloads and re-reads
    the file never misses a line it saw live.

    Terminal conditions are all reported *into* the log stream rather than raised:
    a missing container writes ``[container not found]``, an unexpected error
    writes ``[error: ...]``, and every exit writes ``[stream closed]``. A viewer
    therefore always learns why the stream stopped. Cancellation is deliberately
    re-raised so :func:`stop_stream` can await the task normally.

    Args:
        container_name: Container to tail.
    """
    log_iter = None
    log_file = log_path(container_name)
    LOG_DIR.mkdir(exist_ok=True)

    try:
        client = docker.from_env()
        try:
            container = client.containers.get(container_name)
        except docker.errors.NotFound:
            payload = _make_payload("[container not found]", "stderr")
            with open(log_file, "a") as f:
                f.write(payload + "\n")
            _fanout(container_name, payload)
            return

        log_iter = container.logs(
            stream=True, follow=True, stdout=True, stderr=True, tail=200
        )

        with open(log_file, "a") as f:
            while True:
                # The Docker iterator blocks, so step it on a worker thread to
                # keep the event loop free.
                chunk = await asyncio.to_thread(_next_chunk, log_iter)
                if chunk is None:
                    break
                stream, data = _demux(chunk)
                for raw_line in data.splitlines():
                    line = raw_line.decode("utf-8", errors="replace").rstrip()
                    if line:
                        payload = _make_payload(line, stream)
                        f.write(payload + "\n")
                        # Flush before fanning out so the file is never behind
                        # what a live subscriber has already seen.
                        f.flush()
                        _fanout(container_name, payload)

    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Report the failure through the log stream itself, and never let it
        # escape into the host application's event loop.
        try:
            payload = _make_payload(f"[error: {exc}]", "stderr")
            with open(log_file, "a") as f:
                f.write(payload + "\n")
            _fanout(container_name, payload)
        except Exception:
            pass
    finally:
        if log_iter is not None:
            try:
                log_iter.close()
            except Exception:
                pass
        try:
            payload = _make_payload("[stream closed]", "stdout")
            with open(log_file, "a") as f:
                f.write(payload + "\n")
            _fanout(container_name, payload)
        except Exception:
            pass
        # Deregister here as well as in stop_stream, so a stream that ends on its
        # own (container stopped) does not leave a dead handle behind.
        _streams.pop(container_name, None)
