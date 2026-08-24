"""Optional MLflow experiment tracking for aggregation cycles.

Tracking is entirely optional and fails soft by design. Every entry point here
returns quietly unless three conditions hold: ``MLFLOW_TRACKING_URI`` is set, the
``mlflow`` package is importable, and :func:`init_mlflow` reached the server
successfully. Any error while logging is caught and warned about. The federated
loop must never stall or crash because an observability backend is unavailable,
so a failed log costs a warning line and nothing else.

``mlflow`` is imported lazily inside each function rather than at module scope,
which keeps the server startable without it.
"""
from __future__ import annotations

import logging
import socket
from pathlib import Path
from urllib.parse import urlparse

from lia_system.server.models import ClientUpdate, ServerConfig
from lia_system.shared.model import FEATURES, FORECAST_HORIZON, TIME_STEPS

log = logging.getLogger("server")

# Module-level state, resolved once. _mlflow_available caches the import probe;
# _mlflow_initialized records whether init_mlflow actually configured a reachable
# tracking server. Both must be true before anything is logged.
_mlflow_available: bool | None = None
_mlflow_initialized: bool = False


def _check_mlflow() -> bool:
    """Probe once whether the ``mlflow`` package can be imported, and cache it.

    Returns:
        ``True`` if MLflow is installed.
    """
    global _mlflow_available
    if _mlflow_available is not None:
        return _mlflow_available
    try:
        import mlflow

        _mlflow_available = True
    except ImportError:
        log.warning("mlflow is not installed; tracking is disabled")
        _mlflow_available = False
    return _mlflow_available


def _is_mlflow_reachable(uri: str, timeout: float = 3.0) -> bool:
    """Test whether a TCP connection to the tracking server can be opened.

    This cheap pre-flight exists because MLflow's own client retries at length
    against an unreachable server. Probing first means an absent tracking server
    costs a few seconds at startup instead of blocking every cycle.

    Args:
        uri: The tracking URI. The port defaults to 443 for ``https`` and 80
            otherwise when the URI omits one.
        timeout: Connection timeout in seconds.

    Returns:
        ``True`` if the socket opened.
    """
    try:
        parsed = urlparse(uri)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def init_mlflow(config: ServerConfig) -> None:
    """Configure MLflow tracking, if it is both requested and reachable.

    On success this sets the module-level ``_mlflow_initialized`` flag that gates
    all subsequent logging. On any failure it warns and leaves tracking disabled.

    The server calls this on a daemon thread at startup precisely because the
    reachability probe and MLflow's own setup can block; the federated loop starts
    immediately either way.

    Args:
        config: Server configuration supplying the tracking URI and experiment
            name.
    """
    global _mlflow_initialized
    if config.mlflow_tracking_uri is None:
        log.info("MLflow tracking URI not set; tracking is disabled")
        return
    if not _check_mlflow():
        return

    log.info("Checking MLflow server reachability at %s ...", config.mlflow_tracking_uri)
    if not _is_mlflow_reachable(config.mlflow_tracking_uri):
        log.warning(
            "MLflow tracking server at %s is not reachable; tracking is disabled",
            config.mlflow_tracking_uri,
        )
        return

    import mlflow

    try:
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.mlflow_experiment_name)
        _mlflow_initialized = True
        log.info(
            "MLflow configured tracking_uri=%s experiment=%s",
            config.mlflow_tracking_uri,
            config.mlflow_experiment_name,
        )
    except Exception as exc:
        log.warning(
            "Could not initialize MLflow tracking at %s; tracking is disabled (%s)",
            config.mlflow_tracking_uri,
            exc,
        )


def _weighted_mean(updates: list[ClientUpdate], field: str) -> float | None:
    """Average a client metric, weighted by each client's sample count.

    Uses the same weighting as FedAvg itself, so the reported figure reflects the
    aggregate the model actually saw rather than treating a client with 50 samples
    as equal to one with 5000. Clients that did not report the metric are excluded
    from both the numerator and the denominator.

    Args:
        updates: The accepted client updates.
        field: Attribute name of the metric, e.g. ``"train_loss"``.

    Returns:
        The weighted mean, or ``None`` if no client reported the metric.
    """
    total_samples = sum(u.num_examples for u in updates)
    if total_samples == 0:
        return None
    weighted = sum(getattr(u, field, 0) * u.num_examples for u in updates if getattr(u, field, None) is not None)
    used_samples = sum(u.num_examples for u in updates if getattr(u, field, None) is not None)
    if used_samples == 0:
        return None
    return float(weighted / used_samples)


def log_aggregation_cycle(
    config: ServerConfig,
    cycle_id: str,
    accepted: list[ClientUpdate],
    skipped: list[ClientUpdate],
    model_path: Path,
    tflite_path: Path | None,
    model=None,
) -> None:
    """Log one successful aggregation cycle as an MLflow run.

    Records the federation and architecture hyperparameters as params, the client
    counts and sample-weighted training metrics as metrics, per-client metrics as
    a step series, and the resulting model as an artifact. It then attempts to
    register the model in the MLflow Model Registry under
    ``"{cluster_id}-gru"``, which gives the cluster a versioned model lineage.

    Model logging degrades gracefully: the flavored ``mlflow.keras`` logger is
    tried first (it captures a signature, so the model is servable), and a plain
    file artifact is used if that is unavailable. Registration failure is warned
    about but does not fail the run.

    Does nothing at all if tracking is disabled or was never initialized.

    Args:
        config: Server configuration.
        cycle_id: The cycle being logged.
        accepted: Updates that entered aggregation.
        skipped: Updates that did not.
        model_path: Path of the saved aggregated ``.keras`` model.
        tflite_path: Path of the exported TFLite model, or ``None`` if export was
            disabled.
        model: The in-memory aggregated model. When provided, enables flavored
            logging with an inferred signature.
    """
    if config.mlflow_tracking_uri is None or not _check_mlflow() or not _mlflow_initialized:
        return
    import mlflow

    try:
        with mlflow.start_run(run_name=f"cycle-{cycle_id}") as run:
            mlflow.set_tag("aggregated", "true")
            mlflow.set_tag("cluster_id", config.cluster_id)

            mlflow.log_param("cluster_id", config.cluster_id)
            mlflow.log_param("cycle_id", cycle_id)
            mlflow.log_param("local_epochs", config.local_epochs)
            mlflow.log_param("batch_size", config.batch_size)
            mlflow.log_param("min_clients", config.min_clients)
            mlflow.log_param("architecture", "gru")
            mlflow.log_param("time_steps", TIME_STEPS)
            mlflow.log_param("forecast_horizon", FORECAST_HORIZON)
            mlflow.log_param("features", FEATURES)
            mlflow.log_param("learning_rate", 0.001)

            total_samples = sum(u.num_examples for u in accepted)
            mlflow.log_metric("num_accepted_clients", len(accepted))
            mlflow.log_metric("num_skipped_clients", len(skipped))
            mlflow.log_metric("total_samples", total_samples)

            mean_loss = _weighted_mean(accepted, "train_loss")
            mean_mae = _weighted_mean(accepted, "train_mae")
            if mean_loss is not None:
                mlflow.log_metric("mean_train_loss", mean_loss)
            if mean_mae is not None:
                mlflow.log_metric("mean_train_mae", mean_mae)

            # MLflow has no native per-entity metric, so the client index is
            # borrowed as the "step" axis to get one point per client.
            for idx, update in enumerate(accepted):
                if update.train_loss is not None:
                    mlflow.log_metric("per_client_loss", update.train_loss, step=idx)
                if update.train_mae is not None:
                    mlflow.log_metric("per_client_mae", update.train_mae, step=idx)

            if model is not None:
                try:
                    import mlflow.keras
                    from mlflow.models import infer_signature
                    import numpy as np
                    # A zero tensor of the right shape is enough to infer the
                    # signature; the values are irrelevant.
                    input_example = np.zeros((1, TIME_STEPS, FEATURES), dtype=np.float32)
                    signature = infer_signature(input_example, model.predict(input_example))
                    mlflow.keras.log_model(model, name="model", signature=signature)
                except Exception:
                    log.warning("mlflow.keras not available; logging model as artifact", exc_info=True)
                    if model_path.exists():
                        mlflow.log_artifact(str(model_path))
            elif model_path.exists():
                mlflow.log_artifact(str(model_path))

            if tflite_path is not None and tflite_path.exists():
                mlflow.log_artifact(str(tflite_path))

            model_name = f"{config.cluster_id}-gru"
            try:
                mlflow.register_model(
                    f"runs:/{run.info.run_id}/model",
                    model_name,
                )
                log.info("Registered model '%s' in MLflow Model Registry", model_name)
            except Exception:
                # A registry is not configured on every MLflow deployment; the run
                # itself is still fully logged without it.
                log.warning("Could not register model in MLflow Model Registry", exc_info=True)

        log.info("Logged aggregation cycle %s to MLflow (run_id=%s)", cycle_id, run.info.run_id)
    except Exception:
        # Observability must never break training.
        log.warning("Failed to log aggregation cycle %s to MLflow", cycle_id, exc_info=True)


def log_skipped_cycle(
    config: ServerConfig,
    cycle_id: str,
    accepted: list[ClientUpdate],
    skipped: list[ClientUpdate],
) -> None:
    """Log a cycle that fell below ``min_clients`` and did not aggregate.

    Recorded as its own run, tagged ``aggregated=false``, so that gaps in a
    federation's history are visible in MLflow rather than simply missing. No
    model or training metrics are logged, because none were produced.

    Args:
        config: Server configuration.
        cycle_id: The cycle that was skipped.
        accepted: Updates that would have been aggregated, had there been enough.
        skipped: Updates whose clients reported a failure.
    """
    if config.mlflow_tracking_uri is None or not _check_mlflow() or not _mlflow_initialized:
        return
    import mlflow

    try:
        with mlflow.start_run(run_name=f"cycle-{cycle_id}-skipped"):
            mlflow.set_tag("aggregated", "false")
            mlflow.set_tag("cluster_id", config.cluster_id)

            mlflow.log_param("cluster_id", config.cluster_id)
            mlflow.log_param("cycle_id", cycle_id)
            mlflow.log_metric("num_accepted_clients", len(accepted))
            mlflow.log_metric("num_skipped_clients", len(skipped))

        log.info("Logged skipped cycle %s to MLflow", cycle_id)
    except Exception:
        log.warning("Failed to log skipped cycle %s to MLflow", cycle_id, exc_info=True)
