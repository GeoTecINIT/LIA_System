from __future__ import annotations

import numpy as np


def average_weights(weight_sets: list[list[np.ndarray]], sample_counts: list[int]) -> list[np.ndarray]:
    if not weight_sets:
        raise ValueError("Cannot aggregate an empty list of weight sets.")
    if len(weight_sets) != len(sample_counts):
        raise ValueError("weight_sets and sample_counts must have the same length.")
    if any(count < 0 for count in sample_counts):
        raise ValueError("sample counts must be non-negative.")

    total_samples = int(sum(sample_counts))
    if total_samples <= 0:
        raise ValueError("Cannot aggregate weights with zero total samples.")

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

