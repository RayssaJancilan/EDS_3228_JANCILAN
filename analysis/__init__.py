"""AIP-02 research pipeline: GPU thermal throttling on Kaggle Tesla T4 telemetry.

This package is deliberately independent of Flask. Routes only call
``run_pipeline`` and ``load_cached_results``.
"""
from .errors import (
    DatasetNotFoundError,
    EmptySubsetError,
    InsufficientDataError,
    MissingColumnsError,
    PipelineError,
)
from .pipeline import load_cached_results, run_pipeline

__all__ = [
    "run_pipeline",
    "load_cached_results",
    "PipelineError",
    "DatasetNotFoundError",
    "MissingColumnsError",
    "EmptySubsetError",
    "InsufficientDataError",
]
