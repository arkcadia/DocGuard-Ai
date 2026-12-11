"""Baseline vs. candidate report comparator distinguishing regressions from evolution."""

from __future__ import annotations

import math

from docguard.models.report import CaseDiff, CaseResult, CaseVerdict, DiffReport, RunReport

_FLOAT_EPSILON = 1e-9


def _classify_pair(
    base: CaseResult | None,
    cand: CaseResult | None,
    *,
    score_drop_threshold: float,
) -> CaseDiff:
    if base is None and cand is None:  # pragma: no cover - defensive invariant
        raise ValueError("Cannot classify a missing case pair")

    if base is None:
        assert cand is not None
        return CaseDiff(
            case_id=cand.case_id,
            verdict=CaseVerdict.ADDED,
            baseline_passed=None,
            candidate_passed=cand.passed,
            baseline_score=None,
            candidate_score=cand.score,
            baseline_revision=None,
            candidate_revision=cand.source_revision,
            reason=(
                f"Case added in candidate run (revision {cand.source_revision}, "
                f"passed={cand.passed}, score={cand.score:.3f})."
            ),
        )

    if cand is None:
        return CaseDiff(
            case_id=base.case_id,
            verdict=CaseVerdict.REMOVED,
            baseline_passed=base.passed,
            candidate_passed=None,
            baseline_score=base.score,
            candidate_score=None,
            baseline_revision=base.source_revision,
            candidate_revision=None,
            reason=(
                f"Case removed from candidate run (was revision {base.source_revision}, "
                f"passed={base.passed}, score={base.score:.3f})."
            ),
        )

    base_rev = base.source_revision
    cand_rev = cand.source_revision
    if base_rev != cand_rev:
        return CaseDiff(
            case_id=base.case_id,
            verdict=CaseVerdict.DOC_EVOLUTION,
            baseline_passed=base.passed,
            candidate_passed=cand.passed,
            baseline_score=base.score,
            candidate_score=cand.score,
            baseline_revision=base_rev,
            candidate_revision=cand_rev,
            reason=(
                f"Documentation revision changed ({base_rev} -> {cand_rev}); "
                f"classified as doc evolution (baseline passed={base.passed}, "
                f"candidate passed={cand.passed})."
            ),
        )

    if cand.trial_summary is not None and cand.trial_summary.is_flaky:
        ts = cand.trial_summary
        return CaseDiff(
            case_id=base.case_id,
            verdict=CaseVerdict.FLAKY,
            baseline_passed=base.passed,
            candidate_passed=cand.passed,
            baseline_score=base.score,
            candidate_score=cand.score,
            baseline_revision=base_rev,
            candidate_revision=cand_rev,
            reason=(
                f"Flaky candidate across {ts.trials} trials "
                f"({ts.passed_trials}/{ts.trials} passed, mean={ts.score_mean:.3f}, "
                f"std={ts.score_std:.3f}) on unchanged revision {base_rev}."
            ),
        )

    if base.passed and not cand.passed:
        verdict = CaseVerdict.TRUE_REGRESSION
        reason = (
            f"Pass-to-fail regression on unchanged revision {base_rev} "
            f"(score {base.score:.3f} -> {cand.score:.3f})."
        )
    elif not base.passed and cand.passed:
        verdict = CaseVerdict.IMPROVEMENT
        reason = (
            f"Fail-to-pass improvement on unchanged revision {base_rev} "
            f"(score {base.score:.3f} -> {cand.score:.3f})."
        )
    elif base.passed and cand.passed:
        score_drop = base.score - cand.score
        if score_drop > score_drop_threshold + _FLOAT_EPSILON:
            verdict = CaseVerdict.TRUE_REGRESSION
            reason = (
                f"Score dropped by {score_drop:.3f} (exceeding threshold "
                f"{score_drop_threshold:.3f}) on unchanged revision {base_rev} "
                f"({base.score:.3f} -> {cand.score:.3f})."
            )
        else:
            verdict = CaseVerdict.UNCHANGED_PASS
            reason = (
                f"Passed in both runs on unchanged revision {base_rev} "
                f"(score {base.score:.3f} -> {cand.score:.3f})."
            )
    else:
        verdict = CaseVerdict.UNCHANGED_FAIL
        reason = (
            f"Failed in both runs on unchanged revision {base_rev} "
            f"(score {base.score:.3f} -> {cand.score:.3f})."
        )

    return CaseDiff(
        case_id=base.case_id,
        verdict=verdict,
        baseline_passed=base.passed,
        candidate_passed=cand.passed,
        baseline_score=base.score,
        candidate_score=cand.score,
        baseline_revision=base_rev,
        candidate_revision=cand_rev,
        reason=reason,
    )


def _index_results_by_id(results: list[CaseResult], label: str) -> dict[str, CaseResult]:
    """Index CaseResults by case_id while rejecting duplicate IDs."""
    by_id: dict[str, CaseResult] = {}
    for result in results:
        if result.case_id in by_id:
            raise ValueError(f"Duplicate case_id {result.case_id!r} in {label} RunReport")
        by_id[result.case_id] = result
    return by_id


def compare_reports(
    baseline: RunReport,
    candidate: RunReport,
    *,
    score_drop_threshold: float = 0.15,
    fail_on_flaky: bool = False,
) -> DiffReport:
    """Compare a candidate RunReport against a baseline RunReport."""
    if (
        isinstance(score_drop_threshold, bool)
        or not isinstance(score_drop_threshold, (int, float))
        or not math.isfinite(score_drop_threshold)
        or not (0.0 <= float(score_drop_threshold) <= 1.0)
    ):
        raise ValueError("score_drop_threshold must be a finite number between 0.0 and 1.0")
    threshold = float(score_drop_threshold)

    baseline_by_id = _index_results_by_id(baseline.results, "baseline")
    candidate_by_id = _index_results_by_id(candidate.results, "candidate")

    ordered_ids: list[str] = list(baseline_by_id.keys())
    ordered_ids.extend(cid for cid in candidate_by_id if cid not in baseline_by_id)

    counts: dict[CaseVerdict, int] = dict.fromkeys(CaseVerdict, 0)
    case_diffs: list[CaseDiff] = []

    for cid in ordered_ids:
        diff = _classify_pair(
            baseline_by_id.get(cid),
            candidate_by_id.get(cid),
            score_drop_threshold=threshold,
        )
        counts[diff.verdict] += 1
        case_diffs.append(diff)

    true_regressions = counts[CaseVerdict.TRUE_REGRESSION]
    doc_evolutions = counts[CaseVerdict.DOC_EVOLUTION]
    improvements = counts[CaseVerdict.IMPROVEMENT]
    flaky_cases = counts[CaseVerdict.FLAKY]
    unchanged_pass = counts[CaseVerdict.UNCHANGED_PASS]
    unchanged_fail = counts[CaseVerdict.UNCHANGED_FAIL]
    added = counts[CaseVerdict.ADDED]
    removed = counts[CaseVerdict.REMOVED]

    summary: dict[str, int] = {verdict.value: counts[verdict] for verdict in CaseVerdict}
    metrics_delta: dict[str, float] = {
        "pass_rate_delta": candidate.pass_rate - baseline.pass_rate,
        "overall_score_delta": candidate.overall_score - baseline.overall_score,
        "error_rate_delta": candidate.metrics.error_rate - baseline.metrics.error_rate,
        "latency_p50_ms_delta": (
            candidate.metrics.latency_p50_ms - baseline.metrics.latency_p50_ms
        ),
        "latency_p95_ms_delta": (
            candidate.metrics.latency_p95_ms - baseline.metrics.latency_p95_ms
        ),
        "total_estimated_tokens_delta": float(
            candidate.metrics.total_estimated_tokens - baseline.metrics.total_estimated_tokens
        ),
    }

    return DiffReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        has_true_regression=(true_regressions > 0) or (fail_on_flaky and flaky_cases > 0),
        true_regressions=true_regressions,
        doc_evolutions=doc_evolutions,
        improvements=improvements,
        flaky_cases=flaky_cases,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
        added=added,
        removed=removed,
        summary=summary,
        metrics_delta=metrics_delta,
        case_diffs=case_diffs,
    )
