from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PayloadInfo:
    sha256: str
    size_bytes: int
    total_chunks: int


def serialize_weights(weights: list[np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    arrays = {f"arr_{idx}": weight for idx, weight in enumerate(weights)}
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def deserialize_weights(payload: bytes) -> list[np.ndarray]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        keys = sorted(data.files, key=lambda value: int(value.split("_")[1]))
        return [data[key] for key in keys]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def split_payload(payload: bytes, max_chunk_bytes: int) -> list[bytes]:
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive.")
    return [payload[i : i + max_chunk_bytes] for i in range(0, len(payload), max_chunk_bytes)] or [b""]


def payload_info(payload: bytes, max_chunk_bytes: int) -> PayloadInfo:
    return PayloadInfo(
        sha256=sha256_bytes(payload),
        size_bytes=len(payload),
        total_chunks=len(split_payload(payload, max_chunk_bytes)),
    )


class ChunkBuffer:
    def __init__(self) -> None:
        self._chunks: dict[int, bytes] = {}

    def add(self, index: int, payload: bytes) -> None:
        if index < 0:
            raise ValueError("chunk index must be non-negative.")
        self._chunks[index] = payload

    def complete(self, total_chunks: int) -> bool:
        return total_chunks > 0 and all(index in self._chunks for index in range(total_chunks))

    def assemble(self, total_chunks: int, expected_sha256: str | None = None) -> bytes:
        if not self.complete(total_chunks):
            raise ValueError("Cannot assemble incomplete payload.")
        payload = b"".join(self._chunks[index] for index in range(total_chunks))
        if expected_sha256 and sha256_bytes(payload) != expected_sha256:
            raise ValueError("Payload SHA256 mismatch.")
        return payload

