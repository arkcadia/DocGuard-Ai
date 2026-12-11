"""Unit tests for DocGuard AI Health Pulse analytics, plain diagnosis, and HTML export."""

from __future__ import annotations

from datetime import UTC, datetime

from docguard.models.report import (
    AssertionCheck,
    CaseResult,
    CaseVerdict,
    DeterministicResult,
    RunReport,
    SemanticResult,
    TechnicalMetrics,
)
from docguard.ui.analytics import build_dashboard_payload
from docguard.ui.export import render_standalone_html


def _make_case(
    *,
    case_id: str,
    source_doc: str = "pricing.md",
    source_revision: str = "v2",
    passed: bool = True,
    score: float = 0.95,
    det_score: float = 1.0,
    sem_score: float | None = 0.95,
    checks: list[AssertionCheck] | None = None,
    answer: str = "The CloudPulse Free plan includes 500 daily API requests.",
    sources: list[str] | None = None,
    latency_ms: float = 12.0,
    http_status: int | None = 200,
    error: str | None = None,
    sem_passed: bool = True,
    sem_reasoning: str = "Matches documentation.",
    sem_error: str | None = None,
) -> CaseResult:
    det_checks = checks if checks is not None else [AssertionCheck(name="no_error", passed=True)]
    det = DeterministicResult(
        passed=all(c.passed for c in det_checks),
        score=det_score,
        checks=det_checks,
        failures=[f"{c.name}: {c.detail}" for c in det_checks if not c.passed],
    )
    sem = (
        SemanticResult(
            passed=sem_passed,
            score=sem_score,
            reasoning=sem_reasoning,
            judge_model="fake-qwen2.5:7b",
            estimated_tokens=120,
            error=sem_error,
        )
        if sem_score is not None
        else None
    )
    return CaseResult(
        case_id=case_id,
        question=f"Question for {case_id}?",
        source_doc=source_doc,
        source_revision=source_revision,
        answer=answer,
        sources=sources if sources is not None else [source_doc],
        http_status=http_status,
        latency_ms=latency_ms,
        error=error,
        deterministic=det,
        semantic=sem,
        passed=passed,
        score=score,
    )


def _make_report(
    run_id: str,
    results: list[CaseResult],
    *,
    source_revision: str = "v2",
) -> RunReport:
    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    errors = sum(1 for r in results if r.error is not None)
    overall = sum(r.score for r in results) / len(results) if results else 0.0
    return RunReport(
        run_id=run_id,
        timestamp=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        dataset_name="cloudpulse",
        dataset_version="2.0",
        source_revision=source_revision,
        target_url="http://127.0.0.1:8000",
        llm_model="fake-qwen2.5:7b",
        metrics=TechnicalMetrics(
            total_cases=len(results),
            passed_cases=passed,
            failed_cases=failed,
            error_count=errors,
            error_rate=errors / len(results) if results else 0.0,
            latency_p50_ms=14.0,
            latency_p95_ms=25.0,
            total_estimated_tokens=sum(
                r.semantic.estimated_tokens for r in results if r.semantic is not None
            ),
        ),
        pass_rate=passed / len(results) if results else 0.0,
        overall_score=overall,
        results=results,
    )


def test_empty_dashboard_payload() -> None:
    """Empty payload returns mode='empty' cleanly without crashing."""
    payload = build_dashboard_payload(candidate=None)
    assert payload.mode == "empty"
    assert payload.gate is None
    assert payload.cases == []


def test_compare_true_regression_and_plain_diagnosis_buckets() -> None:
    """Analytics diagnoses stale facts, missing citations, latency breaches, and HTTP errors."""
    baseline = _make_report(
        "run-base",
        [
            _make_case(case_id="cp-01", source_doc="pricing.md", source_revision="v2"),
            _make_case(case_id="cp-02", source_doc="auth.md", source_revision="v2"),
            _make_case(case_id="cp-03", source_doc="rate_limits.md", source_revision="v2"),
            _make_case(case_id="cp-04", source_doc="sla.md", source_revision="v2"),
            _make_case(case_id="cp-05", source_doc="webhooks.md", source_revision="v1"),
        ],
    )
    candidate = _make_report(
        "run-cand",
        [
            _make_case(
                case_id="cp-01",
                source_doc="pricing.md",
                source_revision="v2",
                passed=False,
                score=0.25,
                det_score=0.33,
                sem_score=0.20,
                sem_passed=False,
                answer="Free plan includes 100 daily requests.",
                checks=[
                    AssertionCheck(
                        name="required_keyword:500",
                        passed=False,
                        detail="Missing required keyword '500'",
                    ),
                    AssertionCheck(
                        name="forbidden_keyword:100",
                        passed=False,
                        detail="Forbidden keyword '100' appeared",
                    ),
                ],
            ),
            _make_case(
                case_id="cp-02",
                source_doc="auth.md",
                source_revision="v2",
                passed=False,
                score=0.60,
                det_score=0.50,
                sem_score=0.90,
                sources=[],
                checks=[
                    AssertionCheck(
                        name="expected_source:auth.md",
                        passed=False,
                        detail="Expected source 'auth.md' not in []",
                    )
                ],
            ),
            _make_case(
                case_id="cp-03",
                source_doc="rate_limits.md",
                source_revision="v2",
                passed=False,
                score=0.72,
                det_score=0.50,
                sem_score=0.95,
                latency_ms=1650.0,
                checks=[
                    AssertionCheck(
                        name="max_latency_ms",
                        passed=False,
                        detail="Latency 1650.00ms > 500.00ms",
                    )
                ],
            ),
            _make_case(
                case_id="cp-04",
                source_doc="sla.md",
                source_revision="v2",
                passed=False,
                score=0.0,
                det_score=0.0,
                sem_score=None,
                http_status=500,
                error="HTTP 500 Internal Server Error",
                answer="",
                checks=[
                    AssertionCheck(name="no_error", passed=False, detail="HTTP 500"),
                    AssertionCheck(name="http_status", passed=False, detail="HTTP 500"),
                ],
            ),
            _make_case(
                case_id="cp-05",
                source_doc="webhooks.md",
                source_revision="v2",
                passed=True,
                score=0.97,
            ),
        ],
    )

    payload = build_dashboard_payload(candidate=candidate, baseline=baseline)
    assert payload.mode == "compare"
    assert payload.gate is not None
    assert payload.gate.status == "blocked"
    assert payload.gate.exit_code == 1
    assert payload.gate.true_regressions == 4
    assert payload.gate.doc_evolutions == 1

    by_id = {c.case_id: c for c in payload.cases}
    assert by_id["cp-01"].verdict == CaseVerdict.TRUE_REGRESSION.value
    assert "'100'" in by_id["cp-01"].plain_title and "'500'" in by_id["cp-01"].plain_title
    assert "stale_or_wrong_fact" in by_id["cp-01"].failure_categories

    assert "cite" in by_id["cp-02"].plain_title.lower()
    assert "missing_citation" in by_id["cp-02"].failure_categories

    assert "slow" in by_id["cp-03"].plain_title.lower()
    assert "latency_breach" in by_id["cp-03"].failure_categories

    assert "500" in by_id["cp-04"].plain_title
    assert by_id["cp-04"].sem_score is None
    assert "http_or_transport_error" in by_id["cp-04"].failure_categories

    assert by_id["cp-05"].verdict == CaseVerdict.DOC_EVOLUTION.value
    assert by_id["cp-05"].severity == "safe_evolution"

    bucket_keys = {b.key for b in payload.failure_buckets}
    assert {
        "stale_or_wrong_fact",
        "missing_citation",
        "latency_breach",
        "http_or_transport_error",
    }.issubset(bucket_keys)
    # Critical docs sort before evolution/healthy docs
    assert payload.doc_health[0].status == "critical"
    assert payload.doc_health[-1].doc == "webhooks.md"


def test_single_run_and_standalone_html_escapes_script_tags() -> None:
    """Standalone HTML safely escapes </script> sequences inside assistant responses."""
    malicious_answer = "Answer with </script><script>alert('xss')</script> payload"
    rep = _make_report(
        "run-xss",
        [_make_case(case_id="cp-xss", answer=malicious_answer, sem_score=None)],
    )
    html = render_standalone_html(candidate=rep)
    assert "<!DOCTYPE html>" in html
    assert '"static_mode": true' in html
    assert "</script><script>alert('xss')</script>" not in html
    assert "\\u003c/script\\u003e" in html
