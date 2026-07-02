from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import docker
import docker.errors

LOG_DIR = Path("logs")


@dataclass
class _StreamHandle:
    task: asyncio.Task
    refcount: int = 1


_streams: dict[str, _StreamHandle] = {}
_live_queues: dict[str, set[asyncio.Queue]] = {}


def log_path(container_name: str) -> Path:
    return LOG_DIR / f"{container_name}.log"


def subscribe(container_name: str) -> asyncio.Queue:
    queue: asyncio.Queue = asyncio.Queue(maxsize=500)
    _live_queues.setdefault(container_name, set()).add(queue)
    return queue


def unsubscribe(container_name: str, queue: asyncio.Queue) -> None:
    subs = _live_queues.get(container_name)
    if subs:
        subs.discard(queue)


async def start_stream(container_name: str) -> None:
    if container_name in _streams:
        _streams[container_name].refcount += 1
        return
    LOG_DIR.mkdir(exist_ok=True)
    task = asyncio.create_task(_tail_container(container_name))
    _streams[container_name] = _StreamHandle(task=task)


async def stop_stream(container_name: str) -> None:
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
    for handle in list(_streams.values()):
        handle.task.cancel()
        try:
            await handle.task
        except asyncio.CancelledError:
            pass
    _streams.clear()


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_payload(line: str, stream: str) -> str:
    return json.dumps({"ts": _ts(), "line": line, "stream": stream}, separators=(",", ":"))


def _demux(chunk: bytes) -> tuple[str, bytes]:
    """Best-effort strip Docker multiplexed log frame header (8 bytes)."""
    if len(chunk) >= 8 and chunk[0] in (1, 2) and chunk[1:4] == b"\x00\x00\x00":
        stream = "stderr" if chunk[0] == 2 else "stdout"
        return stream, chunk[8:]
    return "stdout", chunk


def _next_chunk(log_iter):
    try:
        return next(log_iter)
    except StopIteration:
        return None


def _fanout(container_name: str, payload: str) -> None:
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
                chunk = await asyncio.to_thread(_next_chunk, log_iter)
                if chunk is None:
                    break
                stream, data = _demux(chunk)
                for raw_line in data.splitlines():
                    line = raw_line.decode("utf-8", errors="replace").rstrip()
                    if line:
                        payload = _make_payload(line, stream)
                        f.write(payload + "\n")
                        f.flush()
                        _fanout(container_name, payload)

    except asyncio.CancelledError:
        raise
    except Exception as exc:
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
        _streams.pop(container_name, None)
