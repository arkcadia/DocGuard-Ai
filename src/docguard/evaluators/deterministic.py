"""Deterministic assertion evaluator for assistant responses."""

from __future__ import annotations

import posixpath
import re

from docguard.connector.http_client import AssistantResponse
from docguard.models.dataset import TestCase
from docguard.models.report import AssertionCheck, DeterministicResult


def _normalize_posix_parts(raw_path: str) -> tuple[str, ...]:
    """Normalize a source path into lowercased POSIX path segments."""
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return ()
    normalized = posixpath.normpath(cleaned).lstrip("/")
    if normalized in {"", "."}:
        return ()
    return tuple(part.lower() for part in normalized.split("/") if part and part != ".")


def _source_matches(expected_source: str, actual_sources: list[str]) -> bool:
    """Return True if any cited source matches expected_source exactly or by path suffix."""
    expected_clean = expected_source.strip().lower()
    if not expected_clean:
        return False

    expected_parts = _normalize_posix_parts(expected_source)
    for actual in actual_sources:
        actual_clean = actual.strip().lower()
        if actual_clean == expected_clean:
            return True
        if expected_parts:
            actual_parts = _normalize_posix_parts(actual)
            if (
                len(actual_parts) >= len(expected_parts)
                and actual_parts[-len(expected_parts) :] == expected_parts
            ):
                return True
    return False


def evaluate_deterministic(case: TestCase, response: AssistantResponse) -> DeterministicResult:
    """Run deterministic assertions on an assistant response for a test case."""
    checks: list[AssertionCheck] = []
    answer = response.answer
    answer_lower = answer.lower()

    checks.append(
        AssertionCheck(
            name="no_error",
            passed=response.error is None,
            detail=(
                "No transport or protocol error"
                if response.error is None
                else f"Response error: {response.error}"
            ),
        )
    )

    if response.http_status is not None:
        http_ok = 200 <= response.http_status < 300
        checks.append(
            AssertionCheck(
                name="http_status",
                passed=http_ok,
                detail=(
                    f"HTTP {response.http_status} OK"
                    if http_ok
                    else f"Unexpected HTTP status {response.http_status}"
                ),
            )
        )

    non_empty = bool(answer.strip())
    checks.append(
        AssertionCheck(
            name="non_empty_answer",
            passed=non_empty,
            detail="Answer is non-empty" if non_empty else "Answer is empty or whitespace-only",
        )
    )

    for keyword in case.required_keywords:
        found = keyword.lower() in answer_lower
        checks.append(
            AssertionCheck(
                name=f"required_keyword:{keyword}",
                passed=found,
                detail=(
                    f"Found required keyword {keyword!r}"
                    if found
                    else f"Missing required keyword {keyword!r}"
                ),
            )
        )

    for keyword in case.forbidden_keywords:
        absent = keyword.lower() not in answer_lower
        checks.append(
            AssertionCheck(
                name=f"forbidden_keyword:{keyword}",
                passed=absent,
                detail=(
                    f"Forbidden keyword {keyword!r} is absent"
                    if absent
                    else f"Forbidden keyword {keyword!r} appeared in answer"
                ),
            )
        )

    for idx, pattern in enumerate(case.regex_patterns):
        try:
            matched = re.search(pattern, answer, re.IGNORECASE) is not None
            detail = (
                f"Matched regex pattern {pattern!r}"
                if matched
                else f"Answer did not match regex pattern {pattern!r}"
            )
        except re.error as exc:
            matched = False
            detail = f"Invalid regex pattern {pattern!r}: {exc}"
        checks.append(
            AssertionCheck(
                name=f"regex_pattern:{idx}",
                passed=matched,
                detail=detail,
            )
        )

    for expected_source in case.expected_sources:
        matched_source = _source_matches(expected_source, response.sources)
        checks.append(
            AssertionCheck(
                name=f"expected_source:{expected_source}",
                passed=matched_source,
                detail=(
                    f"Matched expected source {expected_source!r}"
                    if matched_source
                    else f"Expected source {expected_source!r} not in {response.sources!r}"
                ),
            )
        )

    if case.max_latency_ms is not None:
        within_budget = response.latency_ms <= case.max_latency_ms
        checks.append(
            AssertionCheck(
                name="max_latency_ms",
                passed=within_budget,
                detail=(
                    f"Latency {response.latency_ms:.2f}ms <= {case.max_latency_ms:.2f}ms"
                    if within_budget
                    else f"Latency {response.latency_ms:.2f}ms > {case.max_latency_ms:.2f}ms"
                ),
            )
        )

    passed_count = sum(1 for check in checks if check.passed)
    score = passed_count / len(checks)
    passed = passed_count == len(checks)
    failures = [
        f"{check.name}: {check.detail}" if check.detail else check.name
        for check in checks
        if not check.passed
    ]

    return DeterministicResult(
        passed=passed,
        score=score,
        checks=checks,
        failures=failures,
    )
