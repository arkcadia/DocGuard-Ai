"""Unit tests for GitHub-flavored Markdown CI reporters."""

from __future__ import annotations

from docguard.engine.comparator import compare_reports
from docguard.models.report import (
    AssertionCheck,
    CaseResult,
    DeterministicResult,
    RunReport,
    SemanticResult,
    TechnicalMetrics,
)
from docguard.reporters.markdown import render_diff_markdown, render_run_markdown


def _make_case(
    case_id: str,
    *,
    passed: bool,
    score: float,
    source_doc: str = "pricing.md",
    source_revision: str = "v2",
    failures: list[str] | None = None,
    error: str | None = None,
    sem_score: float | None = 0.95,
) -> CaseResult:
    det = DeterministicResult(
        passed=passed,
        score=1.0 if passed else 0.5,
        checks=[
            AssertionCheck(
                name="required_keyword:500",
                passed=passed,
                detail="Found" if passed else "Missing '500'",
            )
        ],
        failures=failures or ([] if passed else ["Missing required keyword '500'"]),
    )
    sem = (
        SemanticResult(
            passed=passed,
            score=sem_score,
            reasoning="Matches docs" if passed else "Outdated quota",
            judge_model="fake-qwen2.5:7b",
            estimated_tokens=120,
        )
        if sem_score is not None
        else None
    )
    return CaseResult(
        case_id=case_id,
        question=f"Question for {case_id}?",
        source_doc=source_doc,
        source_revision=source_revision,
        answer="500 requests/day" if passed else "100 requests/day",
        sources=[source_doc],
        http_status=200,
        latency_ms=12.4,
        error=error,
        deterministic=det,
        semantic=sem,
        passed=passed,
        score=score,
    )


def _make_report(
    run_id: str,
    cases: list[CaseResult],
    *,
    source_revision: str = "v2",
    dataset_name: str = "cloudpulse",
) -> RunReport:
    passed = sum(1 for c in cases if c.passed)
    failed = len(cases) - passed
    errors = sum(1 for c in cases if c.error is not None)
    total = len(cases)
    return RunReport(
        run_id=run_id,
        dataset_name=dataset_name,
        dataset_version="2.0",
        source_revision=source_revision,
        target_url="http://127.0.0.1:8000",
        llm_model="fake-qwen2.5:7b",
        metrics=TechnicalMetrics(
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            error_count=errors,
            error_rate=(errors / total) if total else 0.0,
            latency_p50_ms=4.2,
            latency_p95_ms=12.4,
            total_estimated_tokens=120 * total,
        ),
        pass_rate=(passed / total) if total else 0.0,
        overall_score=(sum(c.score for c in cases) / total) if total else 0.0,
        results=cases,
    )


def test_render_run_markdown_all_passing() -> None:
    report = _make_report("run-pass", [_make_case("cp-01", passed=True, score=0.97)])
    md = render_run_markdown(report)
    assert "## DocGuard Evaluation — All Passing" in md
    assert "| Pass rate | 100% (1/1) |" in md
    assert "| Overall score | 0.97 |" in md
    assert "<summary>Passing cases (1)</summary>" in md
    assert "### Failing Cases" not in md


def test_render_run_markdown_escapes_pipes_newlines_and_html() -> None:
    case = _make_case(
        "cp-01",
        passed=False,
        score=0.40,
        failures=["Got <script> | bad\nline"],
    )
    report = _make_report("run-fail", [case])
    md = render_run_markdown(report)
    assert "### Failing Cases (1)" in md
    assert "&lt;script&gt; \\| bad line" in md
    assert "<script>" not in md


def test_render_diff_markdown_regression_vs_evolution() -> None:
    base = _make_report(
        "run-base",
        [
            _make_case("cp-01", passed=True, score=0.97, source_revision="v2"),
            _make_case("cp-02", passed=True, score=0.95, source_revision="v1"),
            _make_case("cp-03", passed=True, score=0.96, source_revision="v2"),
        ],
    )
    cand = _make_report(
        "run-cand",
        [
            _make_case("cp-01", passed=False, score=0.43, source_revision="v2"),
            _make_case("cp-02", passed=True, score=0.98, source_revision="v2"),
            _make_case("cp-03", passed=True, score=0.96, source_revision="v2"),
        ],
    )
    diff = compare_reports(base, cand, score_drop_threshold=0.15)
    md = render_diff_markdown(diff, baseline=base, candidate=cand, threshold=0.15)

    assert "## DocGuard Comparison — Blocked (Exit 1)" in md
    assert "| True regressions | 1 | — |" in md
    assert "| Doc evolutions | 1 | — |" in md
    assert "### Regressions & Failures (1)" in md
    assert "`cp-01`" in md
    assert "0.97 → 0.43 (-0.54)" in md
    assert "Documentation evolutions (1)" in md
    assert "`cp-02`" in md
    assert "Passing &amp; other cases (1)" in md


def test_render_diff_markdown_ready_without_reports() -> None:
    base = _make_report(
        "run-v1",
        [_make_case("cp-01", passed=True, score=0.95, source_revision="v1")],
        source_revision="v1",
    )
    cand = _make_report(
        "run-v2",
        [_make_case("cp-01", passed=True, score=0.97, source_revision="v2")],
        source_revision="v2",
    )
    diff = compare_reports(base, cand)
    md = render_diff_markdown(diff)
    assert "## DocGuard Comparison — Ready (Exit 0)" in md
    assert "Documentation evolutions (1)" in md
