"""Serialization, integrity checking and chunked transport of model weights.

MQTT is a message bus, not a file transfer protocol: brokers impose a maximum
payload size, and a serialized GRU is far larger than any reasonable limit. This
module defines the transport both roles use to move a full set of model weights
across the bus.

The contract, in order:

1. :func:`serialize_weights` packs the layer arrays into one compressed ``npz``
   blob.
2. :func:`payload_info` records that blob's SHA-256, byte size and chunk count.
   Those three values are announced ahead of the data in the ``start`` /
   ``aggregated/start`` / ``status`` control message.
3. :func:`split_payload` slices the blob and each slice is published to its own
   indexed topic.
4. The receiver accumulates slices in a :class:`ChunkBuffer` and calls
   :meth:`ChunkBuffer.assemble`, which refuses to return anything until every
   index has arrived and the reassembled bytes hash to the announced digest.

Announcing the digest *before* the data is what makes the transport safe over an
unordered bus: a receiver can detect a truncated, duplicated or corrupted transfer
instead of feeding garbage weights into aggregation.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PayloadInfo:
    """The advertised description of a chunked weight payload.

    These fields travel in a control message so the receiver knows what to expect
    and how to verify it.

    Attributes:
        sha256: Hex SHA-256 digest of the complete, reassembled payload.
        size_bytes: Total payload size before chunking.
        total_chunks: Number of chunks the payload was split into; indices run
            from ``0`` to ``total_chunks - 1``.
    """

    sha256: str
    size_bytes: int
    total_chunks: int


def serialize_weights(weights: list[np.ndarray]) -> bytes:
    """Pack a list of layer arrays into a single compressed ``npz`` blob.

    Arrays are stored under the positional keys ``arr_0``, ``arr_1``, ... so that
    :func:`deserialize_weights` can restore the exact layer order that
    :meth:`keras.Model.set_weights` requires. Compression matters here: it
    typically shrinks the payload enough to cut the chunk count several-fold.

    Args:
        weights: Layer arrays, as returned by :meth:`keras.Model.get_weights`.

    Returns:
        The serialized bytes.
    """
    buffer = io.BytesIO()
    arrays = {f"arr_{idx}": weight for idx, weight in enumerate(weights)}
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def deserialize_weights(payload: bytes) -> list[np.ndarray]:
    """Restore the layer arrays from a blob produced by :func:`serialize_weights`.

    Keys are sorted by their numeric suffix rather than lexicographically, so
    ``arr_10`` correctly follows ``arr_9`` instead of ``arr_1``.

    ``allow_pickle=False`` is deliberate: weight payloads arrive from the network,
    and unpickling untrusted input would be arbitrary code execution.

    Args:
        payload: The complete, verified ``npz`` bytes.

    Returns:
        The layer arrays in their original order.
    """
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        keys = sorted(data.files, key=lambda value: int(value.split("_")[1]))
        return [data[key] for key in keys]


def sha256_bytes(payload: bytes) -> str:
    """Return the hex SHA-256 digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def split_payload(payload: bytes, max_chunk_bytes: int) -> list[bytes]:
    """Slice a payload into chunks no larger than the broker's message limit.

    Args:
        payload: The bytes to slice.
        max_chunk_bytes: Maximum size of each chunk. Comes from
            ``MQTT_MAX_PAYLOAD_BYTES`` and must stay below the broker's own
            message-size limit.

    Returns:
        The chunks in index order. An empty payload yields ``[b""]`` -- a single
        empty chunk rather than an empty list -- so that ``total_chunks`` is never
        ``0``. :meth:`ChunkBuffer.complete` treats ``0`` as "nothing announced
        yet", so a genuinely empty payload must still advertise one chunk to be
        distinguishable from an unannounced transfer.

    Raises:
        ValueError: If ``max_chunk_bytes`` is not positive.
    """
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive.")
    return [payload[i : i + max_chunk_bytes] for i in range(0, len(payload), max_chunk_bytes)] or [b""]


def payload_info(payload: bytes, max_chunk_bytes: int) -> PayloadInfo:
    """Describe a payload for announcement in a control message.

    Args:
        payload: The serialized weights.
        max_chunk_bytes: The chunk size that will be used to transmit them.

    Returns:
        The :class:`PayloadInfo` to advertise to receivers.
    """
    return PayloadInfo(
        sha256=sha256_bytes(payload),
        size_bytes=len(payload),
        total_chunks=len(split_payload(payload, max_chunk_bytes)),
    )


class ChunkBuffer:
    """Accumulates payload chunks that may arrive out of order or repeatedly.

    MQTT gives no cross-topic ordering guarantee and QoS 1 permits duplicate
    delivery, so chunks are stored in an index-keyed dictionary rather than
    appended to a list. Re-delivery of an index simply overwrites it, and
    completeness is decided by index coverage rather than by a count of messages
    received.

    Instances are **not** internally synchronized; callers that touch a buffer
    from more than one thread (both runtimes do) must hold their own lock.
    """

    def __init__(self) -> None:
        """Create an empty buffer."""
        self._chunks: dict[int, bytes] = {}

    def add(self, index: int, payload: bytes) -> None:
        """Store one chunk, replacing any previous chunk at the same index.

        Args:
            index: Zero-based chunk index, taken from the last topic segment.
            payload: The chunk bytes.

        Raises:
            ValueError: If ``index`` is negative.
        """
        if index < 0:
            raise ValueError("chunk index must be non-negative.")
        self._chunks[index] = payload

    def complete(self, total_chunks: int) -> bool:
        """Report whether every index in ``range(total_chunks)`` has arrived.

        Args:
            total_chunks: The announced chunk count. A non-positive value means no
                announcement has been received yet and always yields ``False``.

        Returns:
            ``True`` only if the payload can be assembled.
        """
        return total_chunks > 0 and all(index in self._chunks for index in range(total_chunks))

    def assemble(self, total_chunks: int, expected_sha256: str | None = None) -> bytes:
        """Concatenate the chunks in index order and verify their integrity.

        Args:
            total_chunks: The announced chunk count.
            expected_sha256: The announced digest. When provided, the reassembled
                bytes are hashed and compared before being returned, so a
                corrupted or mismatched transfer can never reach
                :func:`deserialize_weights`.

        Returns:
            The complete payload.

        Raises:
            ValueError: If chunks are still missing, or if the digest does not
                match.
        """
        if not self.complete(total_chunks):
            raise ValueError("Cannot assemble incomplete payload.")
        payload = b"".join(self._chunks[index] for index in range(total_chunks))
        if expected_sha256 and sha256_bytes(payload) != expected_sha256:
            raise ValueError("Payload SHA256 mismatch.")
        return payload
