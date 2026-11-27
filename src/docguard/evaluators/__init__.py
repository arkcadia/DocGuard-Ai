"""Evaluators and technical metrics aggregators for DocGuard AI."""

from docguard.evaluators.deterministic import evaluate_deterministic
from docguard.evaluators.metrics import compute_technical_metrics
from docguard.evaluators.semantic import evaluate_semantic

__all__ = [
    "compute_technical_metrics",
    "evaluate_deterministic",
    "evaluate_semantic",
]
