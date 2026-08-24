"""Experimental, best-effort export of a trained Keras model to TensorFlow Lite.

This feature is **experimental and not part of the validated pipeline**. It exists
so that models trained by the federation can be trialled on constrained edge
hardware, but GRU layers are awkward to convert and the conversion is not
guaranteed to succeed on every TensorFlow version.

It is therefore disabled by default and only runs when the ``EXPORT_TFLITE``
environment variable is truthy. :func:`export_tflite_best_effort` never raises: a
failed export is logged as a warning and reported through its return value, so it
can never interrupt a federated training cycle. Nothing else in the system reads
the ``.tflite`` files it produces.
"""
from __future__ import annotations

import logging
from pathlib import Path

import keras

log = logging.getLogger(__name__)


def export_tflite_best_effort(model: keras.Model, output_path: Path) -> bool:
    """Try to convert a Keras model to TFLite and write it to disk.

    Conversion is attempted twice. The first attempt uses the default TFLite
    builtin operator set. GRU layers frequently fail there, so the second attempt
    additionally allows Select TF ops and disables tensor-list lowering, which
    produces a larger file that requires the Flex delegate at inference time but
    converts far more reliably.

    Args:
        model: The trained Keras model to convert.
        output_path: Destination ``.tflite`` file. Parent directories are created
            if needed.

    Returns:
        ``True`` if a file was written, ``False`` if conversion failed for any
        reason. This function never propagates an exception.
    """
    try:
        import tensorflow as tf

        output_path.parent.mkdir(parents=True, exist_ok=True)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        try:
            tflite_model = converter.convert()
        except Exception:
            # Default builtin ops usually cannot express a GRU. Retry with Select
            # TF ops enabled, which trades a larger artifact and a Flex-delegate
            # dependency for a much higher conversion success rate.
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
        # Deliberately broad: TFLite export is an optional extra, and a failure
        # here must never abort the federated cycle that triggered it.
        log.warning("Could not export TFLite model to %s: %s", output_path, exc)
        return False
