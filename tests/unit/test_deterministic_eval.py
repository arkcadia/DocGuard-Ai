"""Unit tests for deterministic evaluator and technical metrics aggregator."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from docguard.connector.http_client import AssistantResponse
from docguard.evaluators import compute_technical_metrics, evaluate_deterministic
from docguard.models.dataset import TestCase
from docguard.models.report import CaseResult, DeterministicResult, SemanticResult


def _make_response(
    *,
    answer: str = "CloudPulse Free plan allows 100 daily requests.",
    sources: list[str] | None = None,
    http_status: int | None = 200,
    latency_ms: float = 25.0,
    error: str | None = None,
) -> AssistantResponse:
    return AssistantResponse(
        answer=answer,
        sources=["pricing.md"] if sources is None else sources,
        http_status=http_status,
        latency_ms=latency_ms,
        error=error,
    )


def test_evaluate_deterministic_all_checks_pass(make_test_case: Callable[..., TestCase]) -> None:
    case = make_test_case(
        required_keywords=["100", "Free"],
        forbidden_keywords=["500", "unlimited"],
        regex_patterns=[r"\b100\b", r"daily\s+requests"],
        expected_sources=["pricing.md"],
        max_latency_ms=100.0,
    )
    resp = _make_response(latency_ms=42.0)

    res = evaluate_deterministic(case, resp)

    assert res.passed is True
    assert res.score == 1.0
    assert res.failures == []
    check_names = {chk.name for chk in res.checks}
    assert {
        "no_error",
        "http_status",
        "non_empty_answer",
        "required_keyword:100",
        "required_keyword:Free",
        "forbidden_keyword:500",
        "forbidden_keyword:unlimited",
        "regex_pattern:0",
        "regex_pattern:1",
        "expected_source:pricing.md",
        "max_latency_ms",
    }.issubset(check_names)
    assert all(chk.passed for chk in res.checks)


def test_evaluate_deterministic_case_insensitive_keywords(
    make_test_case: Callable[..., TestCase],
) -> None:
    case = make_test_case(
        required_keywords=["bearer", "authorization"],
        forbidden_keywords=["basic auth"],
        regex_patterns=[],
        expected_sources=[],
        max_latency_ms=None,
    )
    passing = evaluate_deterministic(
        case,
        _make_response(answer="Send an AUTHORIZATION: Bearer token."),
    )
    assert passing.passed is True
    assert passing.score == 1.0

    failing = evaluate_deterministic(
        case,
        _make_response(answer="Send an AUTHORIZATION: Bearer token, not BASIC AUTH."),
    )
    assert failing.passed is False
    assert 0.0 < failing.score < 1.0
    assert any("forbidden_keyword:basic auth" in failure for failure in failing.failures)


@pytest.mark.parametrize(
    ("answer", "http_status", "error", "failed_check_name"),
    [
        ("", 200, None, "non_empty_answer"),
        ("   \n\t ", 200, None, "non_empty_answer"),
        ("100 Free requests", 500, None, "http_status"),
        ("100 Free requests", 302, "Redirect blocked", "no_error"),
        ("", None, "ReadTimeout: timed out", "no_error"),
    ],
)
def test_evaluate_deterministic_error_empty_and_http_status(
    make_test_case: Callable[..., TestCase],
    answer: str,
    http_status: int | None,
    error: str | None,
    failed_check_name: str,
) -> None:
    case = make_test_case(
        required_keywords=["100"],
        forbidden_keywords=[],
        regex_patterns=[],
        expected_sources=[],
        max_latency_ms=None,
    )
    res = evaluate_deterministic(
        case,
        _make_response(answer=answer, http_status=http_status, error=error),
    )
    assert res.passed is False
    assert res.score < 1.0
    assert any(chk.name == failed_check_name and not chk.passed for chk in res.checks)
    assert res.failures


def test_evaluate_deterministic_http_2xx_passes_and_none_omits_http_check(
    make_test_case: Callable[..., TestCase],
) -> None:
    case = make_test_case(
        required_keywords=["100"],
        forbidden_keywords=[],
        regex_patterns=[],
        expected_sources=[],
        max_latency_ms=None,
    )
    res_201 = evaluate_deterministic(
        case, _make_response(answer="100 requests", http_status=201)
    )
    assert res_201.passed is True

    res_none = evaluate_deterministic(
        case, _make_response(answer="100 requests", http_status=None)
    )
    assert res_none.passed is True
    assert all(chk.name != "http_status" for chk in res_none.checks)


def test_evaluate_deterministic_regex_valid_unmatched_and_invalid(
    make_test_case: Callable[..., TestCase],
) -> None:
    case_unmatched = make_test_case(
        required_keywords=[],
        forbidden_keywords=[],
        regex_patterns=[r"\b500\b"],
        expected_sources=[],
        max_latency_ms=None,
    )
    res_unmatched = evaluate_deterministic(
        case_unmatched,
        _make_response(answer="100 daily requests."),
    )
    assert res_unmatched.passed is False
    assert 0.0 < res_unmatched.score < 1.0

    case_invalid = make_test_case(
        required_keywords=[],
        forbidden_keywords=[],
        regex_patterns=["[unclosed("],
        expected_sources=[],
        max_latency_ms=None,
    )
    res_invalid = evaluate_deterministic(
        case_invalid,
        _make_response(answer="100 daily requests."),
    )
    assert res_invalid.passed is False
    assert any(
        chk.name == "regex_pattern:0" and not chk.passed and "Invalid regex" in chk.detail
        for chk in res_invalid.checks
    )


@pytest.mark.parametrize(
    ("expected_source", "actual_sources", "should_match"),
    [
        ("pricing.md", ["pricing.md"], True),
        ("pricing.md", ["PRICING.MD"], True),
        ("pricing.md", ["docs/v1/pricing.md"], True),
        ("pricing.md", ["./docs/v1/pricing.md"], True),
        ("pricing.md", [r"docs\v1\pricing.md"], True),
        ("v1/pricing.md", ["docs/v1/pricing.md"], True),
        ("pricing.md", ["other.md"], False),
        ("pricing.md", ["my_pricing.md"], False),
        ("pricing.md", ["pricing.md/section"], False),
        ("v1/pricing.md", ["docs/v2/pricing.md"], False),
        ("v1/pricing.md", ["pricing.md"], False),
        ("pricing.md", [], False),
    ],
)
def test_evaluate_deterministic_expected_source_matching(
    make_test_case: Callable[..., TestCase],
    expected_source: str,
    actual_sources: list[str],
    should_match: bool,
) -> None:
    case = make_test_case(
        required_keywords=["100"],
        forbidden_keywords=[],
        regex_patterns=[],
        expected_sources=[expected_source],
        max_latency_ms=None,
    )
    res = evaluate_deterministic(
        case,
        _make_response(answer="100 daily requests.", sources=actual_sources),
    )
    assert res.passed is should_match
    if not should_match:
        assert 0.0 < res.score < 1.0


def test_evaluate_deterministic_max_latency_boundary(
    make_test_case: Callable[..., TestCase],
) -> None:
    case = make_test_case(
        required_keywords=["100"],
        forbidden_keywords=[],
        regex_patterns=[],
        expected_sources=[],
        max_latency_ms=100.0,
    )
    assert evaluate_deterministic(case, _make_response(latency_ms=99.9)).passed is True
    assert evaluate_deterministic(case, _make_response(latency_ms=100.0)).passed is True
    fail = evaluate_deterministic(case, _make_response(latency_ms=100.1))
    assert fail.passed is False
    assert any(chk.name == "max_latency_ms" and not chk.passed for chk in fail.checks)


def test_compute_technical_metrics_empty_single_and_multi() -> None:
    empty = compute_technical_metrics([])
    assert empty.total_cases == 0
    assert empty.passed_cases == 0
    assert empty.failed_cases == 0
    assert empty.error_count == 0
    assert empty.error_rate == 0.0
    assert empty.latency_p50_ms == 0.0
    assert empty.latency_p95_ms == 0.0
    assert empty.total_estimated_tokens == 0

    single = CaseResult(
        case_id="only",
        question="Q?",
        source_revision="v1",
        latency_ms=42.5,
        deterministic=DeterministicResult(passed=True, score=1.0),
        semantic=None,
        passed=True,
        score=1.0,
    )
    one = compute_technical_metrics([single])
    assert one.total_cases == 1
    assert one.passed_cases == 1
    assert one.failed_cases == 0
    assert one.error_count == 0
    assert one.error_rate == 0.0
    assert one.latency_p50_ms == pytest.approx(42.5)
    assert one.latency_p95_ms == pytest.approx(42.5)
    assert one.total_estimated_tokens == 0

    latencies = [100.0, 20.0, 40.0, 10.0, 30.0]
    multi_cases = [
        CaseResult(
            case_id=f"c-{i}",
            question="Q?",
            source_revision="v1",
            latency_ms=lat,
            error="HTTP 500" if i == 0 else None,
            deterministic=DeterministicResult(passed=(i >= 2), score=1.0 if i >= 2 else 0.0),
            semantic=SemanticResult(
                passed=(i >= 2),
                score=0.9,
                estimated_tokens=20,
                error="Judge timeout" if i == 1 else None,
            ),
            passed=(i >= 2),
            score=0.9 if i >= 2 else 0.0,
        )
        for i, lat in enumerate(latencies)
    ]
    multi = compute_technical_metrics(multi_cases)
    assert multi.total_cases == 5
    assert multi.passed_cases == 3
    assert multi.failed_cases == 2
    assert multi.error_count == 2
    assert multi.error_rate == pytest.approx(0.4)
    assert multi.latency_p50_ms == pytest.approx(30.0)
    assert multi.latency_p95_ms == pytest.approx(88.0)
    assert multi.total_estimated_tokens == 100
