"""Evaluation runner orchestration and baseline comparison engine."""

from docguard.engine.comparator import compare_reports
from docguard.engine.runner import EvaluationRunner, run_evaluation

__all__ = [
    "EvaluationRunner",
    "compare_reports",
    "run_evaluation",
]
