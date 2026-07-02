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

"""
Tests para la serialización y deserialización de pesos, así como la división y reensamblaje de payloads en chunks.
"""


def test_serialize_deserialize_roundtrip_preserves_arrays() -> None:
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
    weights = [np.array([idx], dtype=np.float32) for idx in range(12)]

    restored = deserialize_weights(serialize_weights(weights))

    assert [float(layer[0]) for layer in restored] == list(range(12))


def test_payload_info_matches_payload_hash_size_and_chunks() -> None:
    payload = b"abcdefghijklmnopqrstuvwxyz"

    info = payload_info(payload, max_chunk_bytes=5)

    assert info.sha256 == sha256_bytes(payload)
    assert info.size_bytes == len(payload)
    assert info.total_chunks == 6


def test_split_payload_and_chunk_buffer_reassemble_payload_in_order() -> None:
    payload = b"0123456789abcdef"
    chunks = split_payload(payload, max_chunk_bytes=4)
    buffer = ChunkBuffer()

    for index in [2, 0, 3, 1]:
        buffer.add(index, chunks[index])

    assert buffer.complete(total_chunks=4)
    assert buffer.assemble(total_chunks=4, expected_sha256=sha256_bytes(payload)) == payload


def test_chunk_buffer_rejects_incomplete_payload() -> None:
    buffer = ChunkBuffer()
    buffer.add(0, b"first")

    assert not buffer.complete(total_chunks=2)
    with pytest.raises(ValueError, match="incomplete"):
        buffer.assemble(total_chunks=2)


def test_chunk_buffer_rejects_payload_with_wrong_hash() -> None:
    payload = b"valid payload"
    buffer = ChunkBuffer()
    buffer.add(0, payload)

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        buffer.assemble(total_chunks=1, expected_sha256=sha256_bytes(b"other payload"))


def test_split_payload_rejects_non_positive_chunk_size() -> None:
    with pytest.raises(ValueError, match="positive"):
        split_payload(b"payload", max_chunk_bytes=0)


def test_split_payload_empty_payload_returns_one_empty_chunk() -> None:
    assert split_payload(b"", max_chunk_bytes=10) == [b""]
