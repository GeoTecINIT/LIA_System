"""Federated averaging (FedAvg) of client model weights.

This module holds the aggregation rule at the heart of the system. It is pure
NumPy with no MQTT, Keras or I/O dependencies, which keeps it directly unit
testable -- see ``tests/test_fedavg.py``.
"""
from __future__ import annotations

import numpy as np


def average_weights(weight_sets: list[list[np.ndarray]], sample_counts: list[int]) -> list[np.ndarray]:
    """Combine client model weights using sample-count-weighted FedAvg.

    Implements the FedAvg update of McMahan et al. (2017): the aggregated value of
    every parameter is the mean of the client values weighted by the number of
    local training examples each client used, i.e. for layer ``l``

    ``w_l = sum_k (n_k * w_l_k) / sum_k n_k``

    where ``n_k`` is the sample count reported by client ``k``. Clients holding
    more data therefore pull the global model proportionally further, which is
    what keeps aggregation unbiased when the federation is unbalanced.

    Accumulation is done in ``float32`` and the result is cast back to the dtype
    of the corresponding reference layer, so the returned list can be handed
    straight to :meth:`keras.Model.set_weights`.

    Args:
        weight_sets: One list of layer arrays per client. Every set must have the
            same number of layers, and matching per-layer shapes, as
            ``weight_sets[0]`` (the "reference" client).
        sample_counts: Number of local training examples per client, positionally
            aligned with ``weight_sets``.

    Returns:
        The averaged layer arrays, in the same order and with the same shapes and
        dtypes as ``weight_sets[0]``.

    Raises:
        ValueError: If ``weight_sets`` is empty, if the two arguments have
            different lengths, if any sample count is negative, if the counts sum
            to zero, or if the weight sets disagree on layer count or layer shape.
    """
    if not weight_sets:
        raise ValueError("Cannot aggregate an empty list of weight sets.")
    if len(weight_sets) != len(sample_counts):
        raise ValueError("weight_sets and sample_counts must have the same length.")
    if any(count < 0 for count in sample_counts):
        raise ValueError("sample counts must be non-negative.")

    total_samples = int(sum(sample_counts))
    if total_samples <= 0:
        raise ValueError("Cannot aggregate weights with zero total samples.")

    # The first client defines the expected layer count, shapes and dtypes; every
    # other client is validated against it as we go.
    reference = weight_sets[0]
    averaged: list[np.ndarray] = []
    for layer_idx, reference_layer in enumerate(reference):
        weighted_sum = np.zeros_like(reference_layer, dtype=np.float32)
        for weights, sample_count in zip(weight_sets, sample_counts):
            if len(weights) != len(reference):
                raise ValueError("All weight sets must have the same number of layers.")
            if weights[layer_idx].shape != reference_layer.shape:
                raise ValueError(f"Layer {layer_idx} shape mismatch.")
            weighted_sum += weights[layer_idx].astype(np.float32) * sample_count
        averaged.append((weighted_sum / total_samples).astype(reference_layer.dtype))
    return averaged
