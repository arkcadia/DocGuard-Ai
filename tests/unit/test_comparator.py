"""Unit tests for the baseline vs. candidate report comparator."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from docguard.engine import compare_reports
from docguard.evaluators.metrics import compute_technical_metrics
from docguard.models import (
    CaseResult,
    CaseVerdict,
    DeterministicResult,
    DiffReport,
    RunReport,
    SemanticResult,
)


def _make_case_result(
    case_id: str,
    *,
    passed: bool = True,
    score: float = 0.95,
    source_revision: str = "v1",
    latency_ms: float = 25.0,
    error: str | None = None,
    estimated_tokens: int = 100,
) -> CaseResult:
    det = DeterministicResult(passed=passed, score=score)
    sem = SemanticResult(
        passed=passed,
        score=score,
        reasoning="ok" if passed else "failed",
        judge_model="fake-qwen2.5:7b",
        estimated_tokens=estimated_tokens,
    )
    return CaseResult(
        case_id=case_id,
        question=f"Question for {case_id}",
        source_doc="pricing.md",
        source_revision=source_revision,
        answer="Answer text",
        sources=["pricing.md"],
        http_status=200,
        latency_ms=latency_ms,
        error=error,
        deterministic=det,
        semantic=sem,
        passed=passed,
        score=score,
    )


def _make_report(
    run_id: str,
    *,
    source_revision: str = "v1",
    results: list[CaseResult] | None = None,
) -> RunReport:
    case_results = results if results is not None else []
    metrics = compute_technical_metrics(case_results)
    total = len(case_results)
    pass_rate = (metrics.passed_cases / total) if total > 0 else 0.0
    overall_score = (sum(r.score for r in case_results) / total) if total > 0 else 0.0
    return RunReport(
        run_id=run_id,
        timestamp=datetime(2026, 11, 26, 10, 0, 0, tzinfo=UTC),
        dataset_name="cloudpulse",
        dataset_version="1.0.0",
        source_revision=source_revision,
        target_url="http://127.0.0.1:8000",
        llm_model="fake-qwen2.5:7b",
        metrics=metrics,
        pass_rate=pass_rate,
        overall_score=overall_score,
        results=case_results,
    )


def test_compare_reports_all_seven_verdict_states() -> None:
    """compare_reports classifies all 7 CaseVerdict states and populates summary."""
    baseline = _make_report(
        "run-base",
        source_revision="v1",
        results=[
            _make_case_result("c-unchanged-pass", passed=True, score=0.95, source_revision="v1"),
            _make_case_result("c-unchanged-fail", passed=False, score=0.30, source_revision="v1"),
            _make_case_result("c-improvement", passed=False, score=0.40, source_revision="v1"),
            _make_case_result("c-regression", passed=True, score=0.90, source_revision="v1"),
            _make_case_result("c-evolution", passed=True, score=0.95, source_revision="v1"),
            _make_case_result("c-removed", passed=True, score=0.90, source_revision="v1"),
        ],
    )
    candidate = _make_report(
        "run-cand",
        source_revision="v2",
        results=[
            _make_case_result("c-unchanged-pass", passed=True, score=0.94, source_revision="v1"),
            _make_case_result("c-unchanged-fail", passed=False, score=0.35, source_revision="v1"),
            _make_case_result("c-improvement", passed=True, score=0.92, source_revision="v1"),
            _make_case_result("c-regression", passed=False, score=0.25, source_revision="v1"),
            _make_case_result("c-evolution", passed=False, score=0.40, source_revision="v2"),
            _make_case_result("c-added", passed=True, score=0.88, source_revision="v2"),
        ],
    )

    diff = compare_reports(baseline, candidate)

    assert diff.baseline_run_id == "run-base"
    assert diff.candidate_run_id == "run-cand"
    assert diff.has_true_regression is True
    assert diff.true_regressions == 1
    assert diff.doc_evolutions == 1
    assert diff.improvements == 1
    assert diff.unchanged_pass == 1
    assert diff.unchanged_fail == 1
    assert diff.added == 1
    assert diff.removed == 1

    assert [d.case_id for d in diff.case_diffs] == [
        "c-unchanged-pass",
        "c-unchanged-fail",
        "c-improvement",
        "c-regression",
        "c-evolution",
        "c-removed",
        "c-added",
    ]

    verdicts = {d.case_id: d for d in diff.case_diffs}
    assert verdicts["c-unchanged-pass"].verdict == CaseVerdict.UNCHANGED_PASS
    assert verdicts["c-unchanged-fail"].verdict == CaseVerdict.UNCHANGED_FAIL
    assert verdicts["c-improvement"].verdict == CaseVerdict.IMPROVEMENT
    assert verdicts["c-regression"].verdict == CaseVerdict.TRUE_REGRESSION
    assert verdicts["c-evolution"].verdict == CaseVerdict.DOC_EVOLUTION
    assert "v1 -> v2" in verdicts["c-evolution"].reason
    assert verdicts["c-removed"].verdict == CaseVerdict.REMOVED
    assert verdicts["c-removed"].candidate_passed is None
    assert verdicts["c-removed"].candidate_revision is None
    assert verdicts["c-added"].verdict == CaseVerdict.ADDED
    assert verdicts["c-added"].baseline_passed is None
    assert verdicts["c-added"].baseline_revision is None

    assert diff.summary == {
        "unchanged_pass": 1,
        "unchanged_fail": 1,
        "improvement": 1,
        "true_regression": 1,
        "doc_evolution": 1,
        "added": 1,
        "removed": 1,
    }

    round_trip = DiffReport.model_validate_json(diff.model_dump_json())
    assert round_trip == diff


def test_compare_reports_score_drop_threshold_boundary() -> None:
    """Drop of 0.14 vs 0.16 at threshold 0.15 classifies accurately."""
    base = _make_report(
        "b",
        results=[_make_case_result("c1", passed=True, score=0.90, source_revision="v1")],
    )
    ok_cand = _make_report(
        "c-ok",
        results=[_make_case_result("c1", passed=True, score=0.76, source_revision="v1")],
    )
    exact_cand = _make_report(
        "c-exact",
        results=[_make_case_result("c1", passed=True, score=0.75, source_revision="v1")],
    )
    reg_cand = _make_report(
        "c-reg",
        results=[_make_case_result("c1", passed=True, score=0.74, source_revision="v1")],
    )

    ok_diff = compare_reports(base, ok_cand, score_drop_threshold=0.15)
    assert ok_diff.has_true_regression is False
    assert ok_diff.true_regressions == 0
    assert ok_diff.unchanged_pass == 1
    assert ok_diff.case_diffs[0].verdict == CaseVerdict.UNCHANGED_PASS

    exact_diff = compare_reports(base, exact_cand, score_drop_threshold=0.15)
    assert exact_diff.has_true_regression is False
    assert exact_diff.case_diffs[0].verdict == CaseVerdict.UNCHANGED_PASS

    reg_diff = compare_reports(base, reg_cand, score_drop_threshold=0.15)
    assert reg_diff.has_true_regression is True
    assert reg_diff.true_regressions == 1
    assert reg_diff.case_diffs[0].verdict == CaseVerdict.TRUE_REGRESSION


def test_compare_reports_mixed_per_case_revisions_cloudpulse_v2_pattern() -> None:
    """Mixed revisions: v1->v2 is DOC_EVOLUTION while unchanged v1 failure is TRUE_REGRESSION."""
    baseline = _make_report(
        "run-v1",
        source_revision="v1",
        results=[
            _make_case_result("cp-01", passed=True, score=0.96, source_revision="v1"),
            _make_case_result("cp-02", passed=True, score=0.96, source_revision="v1"),
            _make_case_result("cp-11", passed=True, score=0.96, source_revision="v1"),
        ],
    )
    # Both changed cases pass on v2 docs (DOC_EVOLUTION), while unchanged cp-02 regresses
    candidate_with_regression = _make_report(
        "run-v2-bug",
        source_revision="v2",
        results=[
            _make_case_result("cp-01", passed=True, score=0.96, source_revision="v2"),
            _make_case_result("cp-02", passed=False, score=0.35, source_revision="v1"),
            _make_case_result("cp-11", passed=True, score=0.96, source_revision="v2"),
        ],
    )

    diff = compare_reports(baseline, candidate_with_regression)
    assert diff.has_true_regression is True
    assert diff.true_regressions == 1
    assert diff.doc_evolutions == 2
    verdicts = {d.case_id: d.verdict for d in diff.case_diffs}
    assert verdicts["cp-01"] == CaseVerdict.DOC_EVOLUTION
    assert verdicts["cp-02"] == CaseVerdict.TRUE_REGRESSION
    assert verdicts["cp-11"] == CaseVerdict.DOC_EVOLUTION


def test_compare_reports_empty_reports_and_metrics_delta() -> None:
    """Empty reports return zeroed DiffReport; metrics_delta computes exact differences."""
    empty_a = _make_report("empty-a", results=[])
    empty_b = _make_report("empty-b", results=[])
    empty_diff = compare_reports(empty_a, empty_b)

    assert empty_diff.has_true_regression is False
    assert empty_diff.true_regressions == 0
    assert empty_diff.case_diffs == []
    assert all(count == 0 for count in empty_diff.summary.values())
    assert set(empty_diff.summary.keys()) == {v.value for v in CaseVerdict}
    assert empty_diff.metrics_delta == {
        "pass_rate_delta": 0.0,
        "overall_score_delta": 0.0,
        "error_rate_delta": 0.0,
        "latency_p50_ms_delta": 0.0,
        "latency_p95_ms_delta": 0.0,
        "total_estimated_tokens_delta": 0.0,
    }

    base = _make_report(
        "b",
        results=[
            _make_case_result(
                "c1", passed=True, score=0.80, latency_ms=20.0, estimated_tokens=100
            ),
            _make_case_result(
                "c2", passed=True, score=1.00, latency_ms=40.0, estimated_tokens=150
            ),
        ],
    )
    cand = _make_report(
        "c",
        results=[
            _make_case_result(
                "c1",
                passed=False,
                score=0.40,
                latency_ms=60.0,
                error="HTTP 500",
                estimated_tokens=50,
            ),
            _make_case_result(
                "c2", passed=True, score=1.00, latency_ms=80.0, estimated_tokens=200
            ),
        ],
    )
    delta_diff = compare_reports(base, cand)
    assert delta_diff.metrics_delta["pass_rate_delta"] == pytest.approx(-0.5)
    assert delta_diff.metrics_delta["overall_score_delta"] == pytest.approx(-0.2)
    assert delta_diff.metrics_delta["error_rate_delta"] == pytest.approx(0.5)
    assert delta_diff.metrics_delta["latency_p50_ms_delta"] == pytest.approx(40.0)
    assert delta_diff.metrics_delta["latency_p95_ms_delta"] == pytest.approx(40.0)
    assert delta_diff.metrics_delta["total_estimated_tokens_delta"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "bad_threshold",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_compare_reports_invalid_threshold_raises(bad_threshold: object) -> None:
    """Out-of-range, non-finite, or boolean score_drop_threshold raises ValueError."""
    base = _make_report("b", results=[])
    cand = _make_report("c", results=[])
    with pytest.raises(ValueError, match="score_drop_threshold"):
        compare_reports(base, cand, score_drop_threshold=bad_threshold)  # type: ignore[arg-type]
