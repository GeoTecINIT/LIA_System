"""Tests for the FedAvg aggregation rule.

Cover the two things that must hold for federated averaging to be correct: the
weighting is by sample count rather than uniform, and structurally invalid input
is rejected rather than silently producing a wrong model.
"""
from __future__ import annotations

import numpy as np
import pytest

from lia_system.shared.fedavg import average_weights


def test_average_weights_uses_sample_counts() -> None:
    """Clients are weighted by sample count, not averaged uniformly.

    With counts 1 and 3, the result must sit three quarters of the way towards
    client B: ``(1*1 + 3*5)/4 = 4`` and ``(1*3 + 3*7)/4 = 6``. A uniform mean
    would give ``[3, 5]``, so this distinguishes the two.
    """
    client_a = [np.array([1.0, 3.0], dtype=np.float32)]
    client_b = [np.array([5.0, 7.0], dtype=np.float32)]

    averaged = average_weights([client_a, client_b], [1, 3])

    np.testing.assert_allclose(averaged[0], np.array([4.0, 6.0], dtype=np.float32))


def test_average_weights_rejects_shape_mismatch() -> None:
    """Clients running a different architecture are rejected, not broadcast.

    Without this check NumPy broadcasting could quietly produce a nonsense model
    from mismatched layer shapes.
    """
    with pytest.raises(ValueError, match="shape mismatch"):
        average_weights(
            [
                [np.array([1.0], dtype=np.float32)],
                [np.array([1.0, 2.0], dtype=np.float32)],
            ],
            [1, 1],
        )


def test_average_weights_rejects_zero_total_samples() -> None:
    """A federation reporting no samples raises instead of dividing by zero."""
    with pytest.raises(ValueError, match="zero total samples"):
        average_weights([[np.array([1.0], dtype=np.float32)]], [0])
