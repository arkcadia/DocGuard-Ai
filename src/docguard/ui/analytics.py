"""Analytics aggregation and plain-language diagnosis engine for DocGuard AI UI."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from docguard.engine.comparator import compare_reports
from docguard.models.report import (
    AssertionCheck,
    CaseDiff,
    CaseResult,
    CaseVerdict,
    DiffReport,
    RunReport,
    TrialSummary,
)

SeverityLevel = Literal["critical", "warning", "safe_evolution", "improved", "healthy"]
GateStatus = Literal["blocked", "warning", "ready"]


class CaseDiagnosis(BaseModel):
    """Dual-audience representation of a single evaluated (and optionally compared) test case."""

    model_config = ConfigDict(allow_inf_nan=False)

    case_id: str
    question: str
    source_doc: str
    verdict: str
    severity: SeverityLevel
    passed: bool
    baseline_passed: bool | None = None
    candidate_passed: bool | None = None
    baseline_revision: str | None = None
    candidate_revision: str | None = None
    baseline_score: float | None = None
    candidate_score: float | None = None
    score_delta: float | None = None
    det_score: float | None = None
    sem_score: float | None = None
    latency_ms: float = 0.0
    http_status: int | None = None
    estimated_tokens: int = 0
    error: str | None = None

    # Plain-language layer (for everyday / non-expert users)
    plain_title: str
    plain_summary: str
    suggested_action: str
    failure_categories: list[str] = Field(default_factory=list)

    # Expert forensics layer (for engineers)
    baseline_answer: str | None = None
    candidate_answer: str = ""
    baseline_sources: list[str] = Field(default_factory=list)
    candidate_sources: list[str] = Field(default_factory=list)
    checks: list[AssertionCheck] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    judge_model: str | None = None
    judge_reasoning: str | None = None
    judge_error: str | None = None
    retrieval_recall: float | None = None
    retrieval_precision: float | None = None
    faithfulness_score: float | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    trial_summary: TrialSummary | None = None
    diff_reason: str | None = None
    cli_repro: str = ""
    raw_case_result: dict[str, Any] | None = None
    raw_case_diff: dict[str, Any] | None = None


class DocHealthSummary(BaseModel):
    """Per-documentation-file health rollup."""

    model_config = ConfigDict(allow_inf_nan=False)

    doc: str
    total: int
    passed: int
    failed: int
    regressions: int
    evolutions: int
    avg_score: float
    avg_det_score: float
    avg_sem_score: float | None = None
    avg_latency_ms: float
    status: Literal["critical", "warning", "evolution", "healthy"]


class FailureBucket(BaseModel):
    """Human-readable grouping of failure causes across the run."""

    model_config = ConfigDict(allow_inf_nan=False)

    key: str
    label: str
    description: str
    count: int
    case_ids: list[str] = Field(default_factory=list)


class CaseOutcomePoint(BaseModel):
    """Compact per-case score/pass snapshot embedded in a RunTrendPoint for matrix views."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    score: float
    source_revision: str = ""
    is_flaky: bool = False


class RunTrendPoint(BaseModel):
    """Single run summary point for score/pass-rate trend visualization."""

    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    label: str
    timestamp: str
    dataset_name: str
    dataset_version: str
    source_revision: str
    llm_model: str
    pass_rate: float
    overall_score: float
    passed_cases: int
    total_cases: int
    error_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    total_estimated_tokens: int
    is_baseline: bool = False
    is_candidate: bool = False
    case_outcomes: dict[str, CaseOutcomePoint] = Field(default_factory=dict)


class GateSummary(BaseModel):
    """Top-level release readiness verdict and KPI summary."""

    model_config = ConfigDict(allow_inf_nan=False)

    status: GateStatus
    exit_code: int
    badge_text: str
    headline: str
    subtitle: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    overall_score: float
    true_regressions: int = 0
    doc_evolutions: int = 0
    flaky_cases: int = 0
    improvements: int = 0
    unchanged_pass: int = 0
    unchanged_fail: int = 0
    added: int = 0
    removed: int = 0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    error_count: int = 0
    error_rate: float = 0.0
    total_estimated_tokens: int = 0
    metrics_delta: dict[str, float] = Field(default_factory=dict)


class DashboardPayload(BaseModel):
    """Complete payload powering the Option A Health Pulse UI."""

    model_config = ConfigDict(allow_inf_nan=False)

    mode: Literal["compare", "single", "empty"]
    threshold: float = 0.15
    baseline_run_id: str | None = None
    candidate_run_id: str | None = None
    dataset_name: str = ""
    dataset_version: str = ""
    source_revision: str = ""
    target_url: str = ""
    llm_model: str = ""
    gate: GateSummary | None = None
    doc_health: list[DocHealthSummary] = Field(default_factory=list)
    failure_buckets: list[FailureBucket] = Field(default_factory=list)
    trend: list[RunTrendPoint] = Field(default_factory=list)
    cases: list[CaseDiagnosis] = Field(default_factory=list)


_FAILURE_BUCKET_META: dict[str, tuple[str, str]] = {
    "stale_or_wrong_fact": (
        "Stale or Wrong Fact",
        "Answer missed required terms, included outdated/forbidden text, or broke a pattern check.",
    ),
    "missing_citation": (
        "Missing Source Citation",
        "Answer did not cite the expected Markdown documentation file.",
    ),
    "latency_breach": (
        "Latency SLA Breach",
        "Response exceeded the test case maximum latency budget.",
    ),
    "http_or_transport_error": (
        "HTTP / Transport Error",
        "Assistant returned a non-2xx HTTP status or network error.",
    ),
    "empty_answer": (
        "Empty Answer",
        "Assistant returned a blank or whitespace-only response.",
    ),
    "semantic_mismatch": (
        "Semantic Judge Failure",
        "LLM-as-a-Judge flagged meaning drift, inaccuracy, or a judge error.",
    ),
    "score_drop": (
        "Quality Score Drop",
        "Case still passed checks, but its overall score dropped past the regression threshold.",
    ),
    "flaky_behavior": (
        "Flaky Multi-Trial Output",
        "Case produced inconsistent pass/fail outcomes across repeated trials.",
    ),
}


def _classify_failure_categories(
    result: CaseResult | None,
    diff: CaseDiff | None,
) -> list[str]:
    """Identify human-meaningful failure categories from checks, semantic judge, and diff."""
    if result is None:
        return []

    categories: list[str] = []

    def _add(cat: str) -> None:
        if cat not in categories:
            categories.append(cat)

    for check in result.deterministic.checks:
        if check.passed:
            continue
        if check.name in {"no_error", "http_status"}:
            _add("http_or_transport_error")
        elif check.name == "non_empty_answer":
            _add("empty_answer")
        elif check.name.startswith(("required_keyword:", "forbidden_keyword:", "regex_pattern:")):
            _add("stale_or_wrong_fact")
        elif check.name.startswith("expected_source:"):
            _add("missing_citation")
        elif check.name == "max_latency_ms":
            _add("latency_breach")

    if result.error is not None:
        _add("http_or_transport_error")

    if result.semantic is not None and (not result.semantic.passed or result.semantic.error):
        _add("semantic_mismatch")

    if result.trial_summary is not None and result.trial_summary.is_flaky:
        _add("flaky_behavior")

    if (
        not categories
        and diff is not None
        and diff.verdict == CaseVerdict.TRUE_REGRESSION
        and result.passed
    ):
        _add("score_drop")

    return categories


def _extract_check_items(result: CaseResult, prefix: str) -> list[str]:
    """Extract failing check target suffixes matching `prefix`."""
    return [
        check.name[len(prefix) :]
        for check in result.deterministic.checks
        if not check.passed and check.name.startswith(prefix)
    ]


def _build_plain_language(
    *,
    case_id: str,
    source_doc: str,
    base: CaseResult | None,
    cand: CaseResult | None,
    diff: CaseDiff | None,
    categories: list[str],
) -> tuple[str, str, str]:
    """Translate structured evaluation artifacts into plain-English title, summary, and action."""
    doc_label = source_doc or "documentation"
    verdict = diff.verdict if diff is not None else None

    if verdict == CaseVerdict.REMOVED:
        return (
            f"Test {case_id} was removed from the suite",
            f"This case existed in the baseline run ({base.source_revision if base else '?'}) "
            "but is no longer present in the candidate run.",
            "Confirm the test removal was intentional and not an accidental dataset edit.",
        )

    if verdict == CaseVerdict.DOC_EVOLUTION:
        b_rev = diff.baseline_revision if diff else "?"
        c_rev = diff.candidate_revision if diff else "?"
        if cand is not None and not cand.passed:
            return (
                f"Doc updated ({b_rev} -> {c_rev}), but candidate still failed checks",
                f"{doc_label} moved from {b_rev} to {c_rev}, so DocGuard marked it as "
                "documentation evolution rather than a regression, but new checks failed.",
                "Review the updated test expectations and verify the assistant serves the new doc.",
            )
        return (
            f"Safely adapted to updated {doc_label} ({b_rev} -> {c_rev})",
            f"Documentation revision changed from {b_rev} to {c_rev}. DocGuard recognized this as "
            "legitimate documentation evolution instead of triggering a false CI failure.",
            "No action required — optionally run `docguard propose` when further docs change.",
        )

    if verdict == CaseVerdict.FLAKY or (
        cand is not None and cand.trial_summary is not None and cand.trial_summary.is_flaky
    ):
        ts = cand.trial_summary if cand is not None else None
        ratio = f"{ts.passed_trials}/{ts.trials}" if ts is not None else "mixed"
        spread = f" (mean {ts.score_mean:.2f}, std {ts.score_std:.2f})" if ts is not None else ""
        return (
            f"Flaky output on {doc_label} ({ratio} trials passed)",
            f"Repeated trials produced non-deterministic results{spread} on unchanged {doc_label}.",
            (
                "Lower generation temperature, tighten retriever determinism, "
                "or inspect trial variance."
            ),
        )

    if verdict == CaseVerdict.IMPROVEMENT:
        return (
            f"Previously failing test in {doc_label} is now passing",
            f"{case_id} recovered from a failure in the baseline run and now passes all checks "
            f"(score {base.score:.2f} -> {cand.score:.2f})."
            if base and cand
            else f"{case_id} recovered and is now passing.",
            "Great progress — consider promoting this candidate run as the new baseline.",
        )

    active = cand if cand is not None else base
    if active is None:
        return (
            f"No details available for {case_id}",
            "Neither baseline nor candidate contained result details.",
            "Re-run the evaluation suite to capture full telemetry.",
        )

    if active.passed and verdict != CaseVerdict.TRUE_REGRESSION:
        if verdict == CaseVerdict.ADDED:
            return (
                f"New test {case_id} passed on {doc_label}",
                f"Added in revision {active.source_revision} with score {active.score:.2f} "
                f"({active.latency_ms:.0f} ms).",
                "No action required.",
            )
        return (
            f"Passing cleanly on {doc_label}",
            f"All deterministic checks"
            f"{' and semantic grading' if active.semantic is not None else ''} passed "
            f"(score {active.score:.2f}, {active.latency_ms:.0f} ms).",
            "No action required.",
        )

    # Failure or regression diagnosis
    if "http_or_transport_error" in categories:
        status_note = f"HTTP {active.http_status}" if active.http_status else "network error"
        err_text = active.error or f"Assistant returned {status_note}"
        return (
            f"Assistant request failed ({status_note})",
            f"DocGuard could not get a healthy response for this question: {err_text}.",
            "Check assistant server logs, health endpoint, and fault-injection headers.",
        )

    if "empty_answer" in categories:
        return (
            f"Assistant returned an empty answer for {doc_label}",
            "The endpoint responded without throwing an exception, but the answer text was blank.",
            "Inspect the generation prompt, model output parsing, or empty_answer fault mode.",
        )

    if "stale_or_wrong_fact" in categories:
        missing = _extract_check_items(active, "required_keyword:")
        forbidden = _extract_check_items(active, "forbidden_keyword:")
        parts: list[str] = []
        if forbidden:
            parts.append(f"included outdated/forbidden text ({', '.join(forbidden)})")
        if missing:
            parts.append(f"missed expected fact(s) ({', '.join(missing)})")
        detail_phrase = " and ".join(parts) if parts else "failed factual assertion checks"

        if forbidden and missing:
            title = (
                f"Outdated answer on {doc_label}: said {forbidden[0]!r} instead of {missing[0]!r}"
            )
        elif missing:
            title = f"Missing expected detail on {doc_label}: {missing[0]!r}"
        elif forbidden:
            title = f"Outdated or forbidden term appeared on {doc_label}: {forbidden[0]!r}"
        else:
            title = f"Factual assertion failed on {doc_label}"

        rev_note = (
            f" while {doc_label} stayed at revision {active.source_revision}"
            if verdict == CaseVerdict.TRUE_REGRESSION
            else ""
        )
        summary = f"The assistant {detail_phrase}{rev_note}."
        action = (
            f"Verify your retriever index serves the current {active.source_revision} version of "
            f"{doc_label} and check for stale caches or prompt regressions."
        )
        return (title, summary, action)

    if "missing_citation" in categories:
        missing_src = _extract_check_items(active, "expected_source:")
        expected_str = ", ".join(missing_src) if missing_src else doc_label
        cited_str = ", ".join(active.sources) if active.sources else "none"
        return (
            f"Right topic, but forgot to cite {expected_str}",
            f"Expected the assistant to reference {expected_str}, but returned sources: "
            f"{cited_str}. Users cannot verify where this answer came from.",
            "Ensure the RAG pipeline preserves retrieved chunk filenames in response.sources.",
        )

    if "latency_breach" in categories:
        lat_check = next(
            (c for c in active.deterministic.checks if c.name == "max_latency_ms"),
            None,
        )
        detail = lat_check.detail if lat_check else f"{active.latency_ms:.0f} ms"
        return (
            f"Response was too slow ({active.latency_ms:.0f} ms)",
            f"Answer content checks passed, but response time exceeded budget ({detail}).",
            "Profile retriever lookup and model inference time, or check high_latency fault mode.",
        )

    if "semantic_mismatch" in categories and active.semantic is not None:
        if active.semantic.error:
            return (
                f"Semantic judge encountered an error on {case_id}",
                f"Judge model ({active.semantic.judge_model}) failed: {active.semantic.error}.",
                "Verify Ollama is running and the configured judge model is pulled.",
            )
        reason = active.semantic.reasoning or "Answer meaning diverged from expected documentation."
        return (
            f"Meaning drifted from {doc_label} (judge score {active.semantic.score:.2f})",
            reason,
            "Compare the candidate answer against expected_answer in Expert Diagnostics.",
        )

    if "score_drop" in categories and diff is not None:
        b_s = diff.baseline_score or 0.0
        c_s = diff.candidate_score or 0.0
        return (
            f"Quality score dropped significantly on {doc_label} ({b_s:.2f} -> {c_s:.2f})",
            diff.reason,
            "Inspect semantic judge reasoning and answer differences in Expert Diagnostics.",
        )

    return (
        f"Check failed on {doc_label}",
        diff.reason if diff is not None else "One or more evaluation checks did not pass.",
        "Switch to Expert Diagnostics to inspect full assertion checks and raw response.",
    )


def _severity_for_case(
    *,
    passed: bool,
    verdict: str,
) -> SeverityLevel:
    if verdict == CaseVerdict.TRUE_REGRESSION.value:
        return "critical"
    if verdict == CaseVerdict.DOC_EVOLUTION.value:
        return "safe_evolution" if passed else "warning"
    if verdict == CaseVerdict.IMPROVEMENT.value:
        return "improved"
    if (
        verdict == CaseVerdict.UNCHANGED_FAIL.value
        or verdict == CaseVerdict.FLAKY.value
        or not passed
    ):
        return "warning"
    return "healthy"


def _cli_repro_command(
    *,
    baseline: RunReport | None,
    candidate: RunReport,
    threshold: float,
) -> str:
    dataset_hint = f"datasets/{candidate.dataset_name}_v{candidate.dataset_version}.json"
    run_cmd = (
        f"docguard run --dataset {dataset_hint} "
        f"--target {candidate.target_url} --allow-localhost --output candidate.json"
    )
    if baseline is not None:
        return (
            f"{run_cmd} && docguard compare --baseline baseline.json "
            f"--candidate candidate.json --threshold {threshold:.2f}"
        )
    return run_cmd


def _build_doc_health(cases: Sequence[CaseDiagnosis]) -> list[DocHealthSummary]:
    grouped: dict[str, list[CaseDiagnosis]] = defaultdict(list)
    for item in cases:
        doc_key = item.source_doc or "(unspecified)"
        grouped[doc_key].append(item)

    summaries: list[DocHealthSummary] = []
    for doc, items in grouped.items():
        total = len(items)
        passed = sum(1 for c in items if c.passed)
        failed = total - passed
        regressions = sum(1 for c in items if c.verdict == CaseVerdict.TRUE_REGRESSION.value)
        evolutions = sum(1 for c in items if c.verdict == CaseVerdict.DOC_EVOLUTION.value)
        scores = [c.candidate_score for c in items if c.candidate_score is not None]
        det_scores = [c.det_score for c in items if c.det_score is not None]
        sem_scores = [c.sem_score for c in items if c.sem_score is not None]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        avg_det = sum(det_scores) / len(det_scores) if det_scores else 0.0
        avg_sem = sum(sem_scores) / len(sem_scores) if sem_scores else None
        avg_lat = sum(c.latency_ms for c in items) / total if total else 0.0

        status: Literal["critical", "warning", "evolution", "healthy"]
        if regressions > 0:
            status = "critical"
        elif failed > 0:
            status = "warning"
        elif evolutions > 0:
            status = "evolution"
        else:
            status = "healthy"

        summaries.append(
            DocHealthSummary(
                doc=doc,
                total=total,
                passed=passed,
                failed=failed,
                regressions=regressions,
                evolutions=evolutions,
                avg_score=round(avg_score, 4),
                avg_det_score=round(avg_det, 4),
                avg_sem_score=round(avg_sem, 4) if avg_sem is not None else None,
                avg_latency_ms=round(avg_lat, 2),
                status=status,
            )
        )

    status_rank = {"critical": 0, "warning": 1, "evolution": 2, "healthy": 3}
    summaries.sort(key=lambda s: (status_rank[s.status], s.avg_score, s.doc))
    return summaries


def _build_failure_buckets(cases: Sequence[CaseDiagnosis]) -> list[FailureBucket]:
    by_cat: dict[str, list[str]] = defaultdict(list)
    for item in cases:
        for cat in item.failure_categories:
            by_cat[cat].append(item.case_id)

    buckets: list[FailureBucket] = []
    for key, case_ids in by_cat.items():
        label, desc = _FAILURE_BUCKET_META.get(
            key,
            (key.replace("_", " ").title(), "Cases exhibiting this failure pattern."),
        )
        buckets.append(
            FailureBucket(
                key=key,
                label=label,
                description=desc,
                count=len(case_ids),
                case_ids=case_ids,
            )
        )
    buckets.sort(key=lambda b: (-b.count, b.label))
    return buckets


def _build_trend(
    runs: Sequence[tuple[str, RunReport]],
    *,
    baseline_id: str | None,
    candidate_id: str | None,
) -> list[RunTrendPoint]:
    points: list[RunTrendPoint] = []
    for label, rep in runs:
        points.append(
            RunTrendPoint(
                run_id=rep.run_id,
                label=label,
                timestamp=rep.timestamp.isoformat(),
                dataset_name=rep.dataset_name,
                dataset_version=rep.dataset_version,
                source_revision=rep.source_revision,
                llm_model=rep.llm_model,
                pass_rate=rep.pass_rate,
                overall_score=rep.overall_score,
                passed_cases=rep.metrics.passed_cases,
                total_cases=rep.metrics.total_cases,
                error_rate=rep.metrics.error_rate,
                latency_p50_ms=rep.metrics.latency_p50_ms,
                latency_p95_ms=rep.metrics.latency_p95_ms,
                total_estimated_tokens=rep.metrics.total_estimated_tokens,
                is_baseline=rep.run_id == baseline_id,
                is_candidate=rep.run_id == candidate_id,
                case_outcomes={
                    r.case_id: CaseOutcomePoint(
                        passed=r.passed,
                        score=round(r.score, 4),
                        source_revision=r.source_revision,
                        is_flaky=bool(r.trial_summary and r.trial_summary.is_flaky),
                    )
                    for r in rep.results
                },
            )
        )
    return points


def build_dashboard_payload(
    *,
    candidate: RunReport | None,
    baseline: RunReport | None = None,
    diff: DiffReport | None = None,
    run_history: Sequence[tuple[str, RunReport]] = (),
    threshold: float = 0.15,
) -> DashboardPayload:
    """Build a complete Option A Health Pulse payload from RunReports and optional DiffReport."""
    if candidate is None:
        return DashboardPayload(
            mode="empty",
            threshold=threshold,
            trend=_build_trend(run_history, baseline_id=None, candidate_id=None),
        )

    history_entries: list[tuple[str, RunReport]] = list(run_history)
    existing_ids = {rep.run_id for _, rep in history_entries}
    if baseline is not None and baseline.run_id not in existing_ids:
        history_entries.append((f"{baseline.source_revision} (baseline)", baseline))
        existing_ids.add(baseline.run_id)
    if candidate.run_id not in existing_ids:
        history_entries.append((f"{candidate.source_revision} (candidate)", candidate))

    resolved_diff: DiffReport | None = diff
    if resolved_diff is None and baseline is not None:
        resolved_diff = compare_reports(baseline, candidate, score_drop_threshold=threshold)

    base_by_id: dict[str, CaseResult] = (
        {r.case_id: r for r in baseline.results} if baseline is not None else {}
    )
    cand_by_id: dict[str, CaseResult] = {r.case_id: r for r in candidate.results}
    repro = _cli_repro_command(baseline=baseline, candidate=candidate, threshold=threshold)

    diagnoses: list[CaseDiagnosis] = []

    if resolved_diff is not None:
        for cd in resolved_diff.case_diffs:
            base_res = base_by_id.get(cd.case_id)
            cand_res = cand_by_id.get(cd.case_id)
            active = cand_res if cand_res is not None else base_res
            source_doc = active.source_doc if active is not None else ""
            question = active.question if active is not None else cd.case_id
            categories = _classify_failure_categories(cand_res, cd)
            plain_title, plain_summary, suggested_action = _build_plain_language(
                case_id=cd.case_id,
                source_doc=source_doc,
                base=base_res,
                cand=cand_res,
                diff=cd,
                categories=categories,
            )
            passed_flag = (
                cand_res.passed
                if cand_res is not None
                else (base_res.passed if base_res is not None else False)
            )
            severity = _severity_for_case(passed=passed_flag, verdict=cd.verdict.value)
            score_delta = (
                round(cd.candidate_score - cd.baseline_score, 4)
                if cd.baseline_score is not None and cd.candidate_score is not None
                else None
            )
            diagnoses.append(
                CaseDiagnosis(
                    case_id=cd.case_id,
                    question=question,
                    source_doc=source_doc,
                    verdict=cd.verdict.value,
                    severity=severity,
                    passed=passed_flag,
                    baseline_passed=cd.baseline_passed,
                    candidate_passed=cd.candidate_passed,
                    baseline_revision=cd.baseline_revision,
                    candidate_revision=cd.candidate_revision,
                    baseline_score=cd.baseline_score,
                    candidate_score=cd.candidate_score,
                    score_delta=score_delta,
                    det_score=cand_res.deterministic.score if cand_res is not None else None,
                    sem_score=(
                        cand_res.semantic.score
                        if cand_res is not None and cand_res.semantic is not None
                        else None
                    ),
                    latency_ms=cand_res.latency_ms if cand_res is not None else 0.0,
                    http_status=cand_res.http_status if cand_res is not None else None,
                    estimated_tokens=(
                        cand_res.semantic.estimated_tokens
                        if cand_res is not None and cand_res.semantic is not None
                        else 0
                    ),
                    error=cand_res.error if cand_res is not None else None,
                    plain_title=plain_title,
                    plain_summary=plain_summary,
                    suggested_action=suggested_action,
                    failure_categories=categories,
                    baseline_answer=base_res.answer if base_res is not None else None,
                    candidate_answer=cand_res.answer if cand_res is not None else "",
                    baseline_sources=list(base_res.sources) if base_res is not None else [],
                    candidate_sources=list(cand_res.sources) if cand_res is not None else [],
                    checks=list(cand_res.deterministic.checks) if cand_res is not None else [],
                    failures=list(cand_res.deterministic.failures) if cand_res is not None else [],
                    judge_model=(
                        cand_res.semantic.judge_model
                        if cand_res is not None and cand_res.semantic is not None
                        else None
                    ),
                    judge_reasoning=(
                        cand_res.semantic.reasoning
                        if cand_res is not None and cand_res.semantic is not None
                        else None
                    ),
                    judge_error=(
                        cand_res.semantic.error
                        if cand_res is not None and cand_res.semantic is not None
                        else None
                    ),
                    retrieval_recall=(
                        cand_res.rag_diagnostics.retrieval_recall
                        if cand_res is not None and cand_res.rag_diagnostics is not None
                        else None
                    ),
                    retrieval_precision=(
                        cand_res.rag_diagnostics.retrieval_precision
                        if cand_res is not None and cand_res.rag_diagnostics is not None
                        else None
                    ),
                    faithfulness_score=(
                        cand_res.rag_diagnostics.faithfulness_score
                        if cand_res is not None and cand_res.rag_diagnostics is not None
                        else None
                    ),
                    unsupported_claims=(
                        list(cand_res.rag_diagnostics.unsupported_claims)
                        if cand_res is not None and cand_res.rag_diagnostics is not None
                        else []
                    ),
                    trial_summary=cand_res.trial_summary if cand_res is not None else None,
                    diff_reason=cd.reason,
                    cli_repro=repro,
                    raw_case_result=cand_res.model_dump(mode="json") if cand_res else None,
                    raw_case_diff=cd.model_dump(mode="json"),
                )
            )
    else:
        for res in candidate.results:
            verdict_str = (
                CaseVerdict.FLAKY.value
                if (res.trial_summary is not None and res.trial_summary.is_flaky)
                else (
                    CaseVerdict.UNCHANGED_PASS.value
                    if res.passed
                    else CaseVerdict.UNCHANGED_FAIL.value
                )
            )
            categories = _classify_failure_categories(res, None)
            plain_title, plain_summary, suggested_action = _build_plain_language(
                case_id=res.case_id,
                source_doc=res.source_doc,
                base=None,
                cand=res,
                diff=None,
                categories=categories,
            )
            severity = _severity_for_case(passed=res.passed, verdict=verdict_str)
            diagnoses.append(
                CaseDiagnosis(
                    case_id=res.case_id,
                    question=res.question,
                    source_doc=res.source_doc,
                    verdict=verdict_str,
                    severity=severity,
                    passed=res.passed,
                    candidate_passed=res.passed,
                    candidate_revision=res.source_revision,
                    candidate_score=res.score,
                    det_score=res.deterministic.score,
                    sem_score=res.semantic.score if res.semantic is not None else None,
                    latency_ms=res.latency_ms,
                    http_status=res.http_status,
                    estimated_tokens=(
                        res.semantic.estimated_tokens if res.semantic is not None else 0
                    ),
                    error=res.error,
                    plain_title=plain_title,
                    plain_summary=plain_summary,
                    suggested_action=suggested_action,
                    failure_categories=categories,
                    candidate_answer=res.answer,
                    candidate_sources=list(res.sources),
                    checks=list(res.deterministic.checks),
                    failures=list(res.deterministic.failures),
                    judge_model=res.semantic.judge_model if res.semantic is not None else None,
                    judge_reasoning=res.semantic.reasoning if res.semantic is not None else None,
                    judge_error=res.semantic.error if res.semantic is not None else None,
                    retrieval_recall=(
                        res.rag_diagnostics.retrieval_recall
                        if res.rag_diagnostics is not None
                        else None
                    ),
                    retrieval_precision=(
                        res.rag_diagnostics.retrieval_precision
                        if res.rag_diagnostics is not None
                        else None
                    ),
                    faithfulness_score=(
                        res.rag_diagnostics.faithfulness_score
                        if res.rag_diagnostics is not None
                        else None
                    ),
                    unsupported_claims=(
                        list(res.rag_diagnostics.unsupported_claims)
                        if res.rag_diagnostics is not None
                        else []
                    ),
                    trial_summary=res.trial_summary,
                    cli_repro=repro,
                    raw_case_result=res.model_dump(mode="json"),
                )
            )

    # Sort: critical regressions first, then warnings, then doc evolution, improved, healthy
    sev_order: dict[SeverityLevel, int] = {
        "critical": 0,
        "warning": 1,
        "safe_evolution": 2,
        "improved": 3,
        "healthy": 4,
    }
    diagnoses.sort(key=lambda d: (sev_order[d.severity], d.case_id))

    # Build top-level GateSummary
    if resolved_diff is not None:
        if resolved_diff.has_true_regression:
            gate_status: GateStatus = "blocked"
            exit_code = 1
            badge_text = "EXIT 1 · RELEASE BLOCKED"
            reg_n = resolved_diff.true_regressions
            headline = f"Action Needed: {reg_n} True Regression{'s' if reg_n != 1 else ''} Detected"
            subtitle = (
                f"{reg_n} case{'s' if reg_n != 1 else ''} broke or dropped significantly on "
                f"unchanged documentation ({candidate.source_revision})."
            )
            if resolved_diff.doc_evolutions > 0:
                subtitle += (
                    f" {resolved_diff.doc_evolutions} expected doc update(s) were safely "
                    "classified as Doc Evolution."
                )
        elif resolved_diff.unchanged_fail > 0:
            gate_status = "warning"
            exit_code = 0
            badge_text = "EXIT 0 · PRE-EXISTING FAILURES"
            headline = (
                f"No New Regressions, but {resolved_diff.unchanged_fail} Existing Failure(s) Remain"
            )
            subtitle = (
                "CI gate passes because no previously passing cases regressed, "
                "but unresolved baseline failures need review."
            )
        else:
            gate_status = "ready"
            exit_code = 0
            badge_text = "EXIT 0 · READY TO SHIP"
            if resolved_diff.doc_evolutions > 0:
                evo_n = resolved_diff.doc_evolutions
                headline = (
                    f"Ready to Ship: 0 Regressions · {evo_n} Safe Doc "
                    f"Evolution{'s' if evo_n != 1 else ''}"
                )
                subtitle = (
                    f"All {candidate.metrics.passed_cases}/{candidate.metrics.total_cases} cases "
                    "passed. Answers shifted alongside documentation revision bumps and did not "
                    "trigger false CI failures."
                )
            else:
                headline = "Ready to Ship: All Checks Passing with Zero Regressions"
                passed_n = candidate.metrics.passed_cases
                total_n = candidate.metrics.total_cases
                subtitle = (
                    f"{passed_n}/{total_n} cases passed "
                    f"against baseline {resolved_diff.baseline_run_id}."
                )

        gate = GateSummary(
            status=gate_status,
            exit_code=exit_code,
            badge_text=badge_text,
            headline=headline,
            subtitle=subtitle,
            total_cases=candidate.metrics.total_cases,
            passed_cases=candidate.metrics.passed_cases,
            failed_cases=candidate.metrics.failed_cases,
            pass_rate=candidate.pass_rate,
            overall_score=candidate.overall_score,
            true_regressions=resolved_diff.true_regressions,
            doc_evolutions=resolved_diff.doc_evolutions,
            flaky_cases=resolved_diff.flaky_cases,
            improvements=resolved_diff.improvements,
            unchanged_pass=resolved_diff.unchanged_pass,
            unchanged_fail=resolved_diff.unchanged_fail,
            added=resolved_diff.added,
            removed=resolved_diff.removed,
            latency_p50_ms=candidate.metrics.latency_p50_ms,
            latency_p95_ms=candidate.metrics.latency_p95_ms,
            error_count=candidate.metrics.error_count,
            error_rate=candidate.metrics.error_rate,
            total_estimated_tokens=candidate.metrics.total_estimated_tokens,
            metrics_delta=dict(resolved_diff.metrics_delta),
        )
    else:
        if candidate.metrics.failed_cases > 0:
            gate_status = "blocked"
            exit_code = 1
            badge_text = f"{candidate.metrics.failed_cases} FAILING"
            headline = (
                f"{candidate.metrics.failed_cases} of {candidate.metrics.total_cases} Checks Failed"
            )
            subtitle = (
                f"Single-run report on {candidate.dataset_name} ({candidate.source_revision}). "
                "Select a baseline run to distinguish true regressions from doc evolution."
            )
        else:
            gate_status = "ready"
            exit_code = 0
            badge_text = "ALL PASSING"
            passed_n = candidate.metrics.passed_cases
            total_n = candidate.metrics.total_cases
            headline = f"All {passed_n}/{total_n} Checks Passed"
            subtitle = (
                f"Single-run report on {candidate.dataset_name} ({candidate.source_revision}) "
                f"with overall score {candidate.overall_score:.2f}."
            )

        gate = GateSummary(
            status=gate_status,
            exit_code=exit_code,
            badge_text=badge_text,
            headline=headline,
            subtitle=subtitle,
            total_cases=candidate.metrics.total_cases,
            passed_cases=candidate.metrics.passed_cases,
            failed_cases=candidate.metrics.failed_cases,
            pass_rate=candidate.pass_rate,
            overall_score=candidate.overall_score,
            unchanged_pass=candidate.metrics.passed_cases,
            unchanged_fail=candidate.metrics.failed_cases,
            latency_p50_ms=candidate.metrics.latency_p50_ms,
            latency_p95_ms=candidate.metrics.latency_p95_ms,
            error_count=candidate.metrics.error_count,
            error_rate=candidate.metrics.error_rate,
            total_estimated_tokens=candidate.metrics.total_estimated_tokens,
        )

    return DashboardPayload(
        mode="compare" if resolved_diff is not None else "single",
        threshold=threshold,
        baseline_run_id=baseline.run_id if baseline is not None else None,
        candidate_run_id=candidate.run_id,
        dataset_name=candidate.dataset_name,
        dataset_version=candidate.dataset_version,
        source_revision=candidate.source_revision,
        target_url=candidate.target_url,
        llm_model=candidate.llm_model,
        gate=gate,
        doc_health=_build_doc_health(diagnoses),
        failure_buckets=_build_failure_buckets(diagnoses),
        trend=_build_trend(
            history_entries,
            baseline_id=baseline.run_id if baseline is not None else None,
            candidate_id=candidate.run_id,
        ),
        cases=diagnoses,
    )
