from __future__ import annotations

import numpy as np
import pytest

from lia_system.shared.fedavg import average_weights


def test_average_weights_uses_sample_counts() -> None:
    client_a = [np.array([1.0, 3.0], dtype=np.float32)]
    client_b = [np.array([5.0, 7.0], dtype=np.float32)]

    averaged = average_weights([client_a, client_b], [1, 3])

    np.testing.assert_allclose(averaged[0], np.array([4.0, 6.0], dtype=np.float32))


def test_average_weights_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        average_weights(
            [
                [np.array([1.0], dtype=np.float32)],
                [np.array([1.0, 2.0], dtype=np.float32)],
            ],
            [1, 1],
        )


def test_average_weights_rejects_zero_total_samples() -> None:
    with pytest.raises(ValueError, match="zero total samples"):
        average_weights([[np.array([1.0], dtype=np.float32)]], [0])
