"""
Shared utilities: MLflow helpers, VRAM cleanup, structured logging.
"""

import gc
import logging
import sys
from functools import wraps

import torch

try:
    # Works when imported as part of the package
    from .config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME
except ImportError:
    # Works when imported directly (e.g., from notebooks via sys.path)
    from config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME

# ── Logging ─────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently-formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ── VRAM Cleanup ────────────────────────────────────────────────

def clear_vram():
    """Release GPU memory and run garbage collection."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


# ── MLflow Helpers ──────────────────────────────────────────────

def get_or_create_experiment(experiment_name: str = MLFLOW_EXPERIMENT_NAME):
    """Return the MLflow experiment, creating it if needed."""
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name)
    mlflow.set_experiment(experiment_name)
    return experiment_name


def mlflow_stage(stage_name: str):
    """Decorator that wraps a pipeline stage in an MLflow run."""
    import mlflow

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            get_or_create_experiment()
            with mlflow.start_run(run_name=stage_name):
                mlflow.set_tag("stage", stage_name)
                result = func(*args, **kwargs)
            return result
        return wrapper
    return decorator
