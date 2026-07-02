from __future__ import annotations

import logging
from pathlib import Path

import keras

log = logging.getLogger(__name__)

"""
AUN ESTOY TRABAJANDO EN ESTO, AUN NO ESTÁ LISTO.
"""


def export_tflite_best_effort(model: keras.Model, output_path: Path) -> bool:
    try:
        import tensorflow as tf

        output_path.parent.mkdir(parents=True, exist_ok=True)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        try:
            tflite_model = converter.convert()
        except Exception:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS,
                tf.lite.OpsSet.SELECT_TF_OPS,
            ]
            converter._experimental_lower_tensor_list_ops = False
            tflite_model = converter.convert()
        output_path.write_bytes(tflite_model)
        log.info("Exported TFLite model to %s", output_path)
        return True
    except Exception as exc: 
        log.warning("Could not export TFLite model to %s: %s", output_path, exc)
        return False
