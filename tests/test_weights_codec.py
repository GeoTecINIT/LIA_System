"""Tests for weight serialization and the chunked MQTT transport.

This is the layer that moves a model across the message bus, so the tests focus
on the properties the protocol depends on: a byte-exact round trip including
dtypes, correct layer ordering past ten layers, chunk reassembly when chunks
arrive out of order, and refusal to assemble anything incomplete or corrupted.
"""
from __future__ import annotations

import numpy as np
import pytest

from lia_system.shared.weights_codec import (
    ChunkBuffer,
    deserialize_weights,
    payload_info,
    serialize_weights,
    sha256_bytes,
    split_payload,
)


def test_serialize_deserialize_roundtrip_preserves_arrays() -> None:
    """A round trip preserves values, shapes and dtypes exactly.

    Mixed dtypes are used because a silent upcast to ``float64`` would inflate
    every payload, and a downcast would lose precision in the aggregated model.
    """
    weights = [
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        np.array([5, 6, 7], dtype=np.int64),
        np.array([[0.1], [0.2], [0.3]], dtype=np.float64),
    ]

    payload = serialize_weights(weights)
    restored = deserialize_weights(payload)

    assert len(restored) == len(weights)
    for original, recovered in zip(weights, restored):
        assert recovered.dtype == original.dtype
        assert recovered.shape == original.shape
        np.testing.assert_array_equal(recovered, original)


def test_serialize_deserialize_keeps_layer_order_for_more_than_ten_arrays() -> None:
    """Layer order survives past ten layers, where lexicographic sorting breaks.

    Guards the numeric key sort in :func:`deserialize_weights`: sorting the
    ``arr_N`` keys as strings would place ``arr_10`` before ``arr_2`` and silently
    permute the model's layers. The shared GRU has more than ten weight arrays, so
    this is a live hazard rather than a hypothetical one.
    """
    weights = [np.array([idx], dtype=np.float32) for idx in range(12)]

    restored = deserialize_weights(serialize_weights(weights))

    assert [float(layer[0]) for layer in restored] == list(range(12))


def test_payload_info_matches_payload_hash_size_and_chunks() -> None:
    """The announced digest, size and chunk count describe the real payload.

    26 bytes at 5 bytes per chunk is 6 chunks, exercising the trailing partial
    chunk. Receivers trust these announced values, so they must be exact.
    """
    payload = b"abcdefghijklmnopqrstuvwxyz"

    info = payload_info(payload, max_chunk_bytes=5)

    assert info.sha256 == sha256_bytes(payload)
    assert info.size_bytes == len(payload)
    assert info.total_chunks == 6


def test_split_payload_and_chunk_buffer_reassemble_payload_in_order() -> None:
    """Chunks arriving out of order still reassemble correctly.

    Deliberately added as 2, 0, 3, 1 because MQTT provides no cross-topic ordering
    guarantee, so out-of-order arrival is the normal case rather than an edge one.
    """
    payload = b"0123456789abcdef"
    chunks = split_payload(payload, max_chunk_bytes=4)
    buffer = ChunkBuffer()

    for index in [2, 0, 3, 1]:
        buffer.add(index, chunks[index])

    assert buffer.complete(total_chunks=4)
    assert buffer.assemble(total_chunks=4, expected_sha256=sha256_bytes(payload)) == payload


def test_chunk_buffer_rejects_incomplete_payload() -> None:
    """A missing chunk is detected rather than assembled into truncated weights."""
    buffer = ChunkBuffer()
    buffer.add(0, b"first")

    assert not buffer.complete(total_chunks=2)
    with pytest.raises(ValueError, match="incomplete"):
        buffer.assemble(total_chunks=2)


def test_chunk_buffer_rejects_payload_with_wrong_hash() -> None:
    """Digest verification rejects a corrupted payload.

    The integrity guarantee of the whole transport: without it, corrupted weights
    would reach FedAvg and poison the global model.
    """
    payload = b"valid payload"
    buffer = ChunkBuffer()
    buffer.add(0, payload)

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        buffer.assemble(total_chunks=1, expected_sha256=sha256_bytes(b"other payload"))


def test_split_payload_rejects_non_positive_chunk_size() -> None:
    """A non-positive chunk size raises instead of looping forever."""
    with pytest.raises(ValueError, match="positive"):
        split_payload(b"payload", max_chunk_bytes=0)


def test_split_payload_empty_payload_returns_one_empty_chunk() -> None:
    """An empty payload yields one empty chunk, never zero chunks.

    ``total_chunks == 0`` is the sentinel for "not announced yet" in
    :meth:`ChunkBuffer.complete`, so an empty payload must still advertise one
    chunk to remain distinguishable from an unannounced transfer.
    """
    assert split_payload(b"", max_chunk_bytes=10) == [b""]
