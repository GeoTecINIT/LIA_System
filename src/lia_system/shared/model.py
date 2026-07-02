from __future__ import annotations

import logging
from pathlib import Path

import keras
from keras import layers

TIME_STEPS = 144
FORECAST_HORIZON = 6
FEATURES = 7
TEMP_MIN = -15.0
TEMP_MAX = 45.0

log = logging.getLogger(__name__)


def build_model() -> keras.Model:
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
    if model_path.exists():
        log.info("Loading model from %s", model_path)
        return keras.models.load_model(model_path)
    log.info("Creating a new GRU model")
    return build_model()


def save_model(model: keras.Model, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    log.info("Saved Keras model to %s", model_path)
