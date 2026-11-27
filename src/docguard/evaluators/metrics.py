"""Technical telemetry aggregator for evaluation case results."""

from __future__ import annotations

import math
from collections.abc import Sequence

from docguard.models.report import CaseResult, TechnicalMetrics


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Compute a linear-interpolated percentile on pre-sorted non-empty values."""
    count = len(sorted_values)
    if count == 0:
        return 0.0
    if count == 1:
        return float(sorted_values[0])

    rank = quantile * (count - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(sorted_values[lower])

    weight = rank - lower
    return float(sorted_values[lower] + weight * (sorted_values[upper] - sorted_values[lower]))


def compute_technical_metrics(results: Sequence[CaseResult]) -> TechnicalMetrics:
    """Aggregate pass/fail counts, errors, latency percentiles, and estimated tokens."""
    total_cases = len(results)
    if total_cases == 0:
        return TechnicalMetrics(
            total_cases=0,
            passed_cases=0,
            failed_cases=0,
            error_count=0,
            error_rate=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            total_estimated_tokens=0,
        )

    passed_cases = sum(1 for result in results if result.passed)
    failed_cases = total_cases - passed_cases
    error_count = sum(
        1
        for result in results
        if result.error is not None
        or (result.semantic is not None and result.semantic.error is not None)
    )
    error_rate = error_count / total_cases

    sorted_latencies = sorted(max(0.0, result.latency_ms) for result in results)
    latency_p50_ms = _percentile(sorted_latencies, 0.50)
    latency_p95_ms = _percentile(sorted_latencies, 0.95)
    total_estimated_tokens = sum(
        result.semantic.estimated_tokens for result in results if result.semantic is not None
    )

    return TechnicalMetrics(
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        error_count=error_count,
        error_rate=error_rate,
        latency_p50_ms=latency_p50_ms,
        latency_p95_ms=latency_p95_ms,
        total_estimated_tokens=total_estimated_tokens,
    )
