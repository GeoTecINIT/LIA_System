"""GRU forecasting architecture shared by the aggregation server and every node.

Federated averaging only makes sense if every participant instantiates *exactly*
the same architecture: :func:`lia_system.shared.fedavg.average_weights` matches
client weights positionally, layer by layer. That is why the architecture and all
of its hyperparameters live in this single module rather than being configurable
per role. Changing anything here changes the wire format of the weight payloads,
and every server and node in a cluster must be updated together.

The task is univariate temperature forecasting: given ``TIME_STEPS`` past readings
(plus their time encodings), predict the reading ``FORECAST_HORIZON`` steps ahead.
"""
from __future__ import annotations

import logging
from pathlib import Path

import keras
from keras import layers

# Length of the input window, in samples. At the 10-minute sampling interval used
# by the synthetic generator this is exactly 24 hours of history.
TIME_STEPS = 144

# How far ahead the model predicts, in samples (1 hour at 10-minute sampling).
FORECAST_HORIZON = 6

# Input features per time step: 1 normalized temperature + 6 cyclical time
# encodings (sin/cos of hour-of-day, day-of-week and month). Must match the
# output width of lia_system.shared.data.build_temporal_features plus one.
FEATURES = 7

# Physical bounds of the sensor range, in degrees Celsius. These define a FIXED
# normalization interval shared by every client -- see
# lia_system.shared.data.build_scaler for why that matters.
TEMP_MIN = -15.0
TEMP_MAX = 45.0

log = logging.getLogger(__name__)


def build_model() -> keras.Model:
    """Build and compile a fresh, randomly initialized GRU forecasting model.

    The architecture is a two-layer stacked GRU (128 then 64 units) with layer
    normalization and dropout after each recurrent block, followed by a small
    L2-regularized dense head that emits a single normalized value.

    ``recurrent_dropout`` is pinned to ``0.0`` on purpose: any non-zero value
    disables cuDNN's fused GRU kernel and makes training dramatically slower.
    The Adam optimizer uses ``clipnorm=1.0`` to keep the recurrent gradients
    stable, which matters because clients train on short, noisy local windows.

    Returns:
        A compiled model expecting inputs of shape
        ``(batch, TIME_STEPS, FEATURES)`` and producing one value per sample,
        optimizing MSE and reporting MAE.
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(TIME_STEPS, FEATURES)),
            layers.GRU(
                128,
                activation="tanh",
                recurrent_activation="sigmoid",
                return_sequences=True,
                recurrent_dropout=0.0,
            ),
            layers.LayerNormalization(),
            layers.Dropout(0.2),
            layers.GRU(64, activation="tanh", recurrent_activation="sigmoid"),
            layers.LayerNormalization(),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(5e-4)),
            layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
        loss="mse",
        metrics=["mae"],
    )
    return model


def load_or_create_model(model_path: Path) -> keras.Model:
    """Load a previously saved model, or build a new one if none exists.

    Used by the aggregation server at startup so that restarting the server
    resumes from the last aggregated model on disk instead of discarding all
    federated progress.

    Args:
        model_path: Path to a Keras ``.keras`` file.

    Returns:
        The deserialized model if ``model_path`` exists, otherwise a fresh model
        from :func:`build_model`.
    """
    if model_path.exists():
        log.info("Loading model from %s", model_path)
        return keras.models.load_model(model_path)
    log.info("Creating a new GRU model")
    return build_model()


def save_model(model: keras.Model, model_path: Path) -> None:
    """Persist a model to disk in the Keras v3 format, creating parent dirs.

    Args:
        model: The model to save.
        model_path: Destination path. Should end in ``.keras``.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    log.info("Saved Keras model to %s", model_path)
