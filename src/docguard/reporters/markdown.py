"""GitHub-flavored Markdown reporters for CI summaries and PR comments."""

from __future__ import annotations

from docguard.models.report import CaseDiff, CaseResult, CaseVerdict, DiffReport, RunReport


def _escape_cell(value: str, *, max_len: int = 180) -> str:
    """Escape text for safe single-line rendering inside a Markdown table cell."""
    collapsed = " ".join(value.replace("\r", " ").replace("\n", " ").split())
    if len(collapsed) > max_len:
        collapsed = collapsed[: max_len - 1].rstrip() + "…"
    return (
        collapsed.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _fmt_pct(value: float) -> str:
    pct = value * 100.0
    if pct.is_integer():
        return f"{int(pct)}%"
    return f"{pct:.1f}%"


def _fmt_delta(value: float | None, *, unit: str = "") -> str:
    if value is None:
        return "—"
    sign = "+" if value > 0 else ""
    if unit == "%":
        return f"{sign}{value * 100.0:.1f}%"
    if unit == "ms":
        if abs(value) < 10.0:
            return f"{sign}{value:.1f}ms"
        return f"{sign}{round(value)}ms"
    return f"{sign}{value:.2f}{unit}"


def _fmt_ms(value: float) -> str:
    if value < 10.0:
        return f"{value:.1f}ms"
    return f"{round(value)}ms"


def _fmt_score(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2f}"


def _verdict_label(verdict: CaseVerdict) -> str:
    labels: dict[CaseVerdict, str] = {
        CaseVerdict.TRUE_REGRESSION: "True regression",
        CaseVerdict.DOC_EVOLUTION: "Doc evolution",
        CaseVerdict.FLAKY: "Flaky",
        CaseVerdict.IMPROVEMENT: "Improved",
        CaseVerdict.UNCHANGED_PASS: "Pass",
        CaseVerdict.UNCHANGED_FAIL: "Unchanged failure",
        CaseVerdict.ADDED: "Added",
        CaseVerdict.REMOVED: "Removed",
    }
    return labels.get(verdict, verdict.value)


def _summarize_case_failure(result: CaseResult) -> str:
    if result.error:
        return result.error
    if result.deterministic.failures:
        return "; ".join(result.deterministic.failures[:2])
    if result.semantic is not None and not result.semantic.passed:
        if result.semantic.error:
            return f"Semantic judge error: {result.semantic.error}"
        if result.semantic.reasoning:
            return result.semantic.reasoning
        return f"Semantic score {result.semantic.score:.2f} below threshold"
    return "Passed"


def render_run_markdown(report: RunReport) -> str:
    """Render a single RunReport as concise GitHub-flavored Markdown."""
    m = report.metrics
    status = "All Passing" if m.failed_cases == 0 else f"Failing Checks ({m.failed_cases} failed)"
    lines: list[str] = [
        f"## DocGuard Evaluation — {status}",
        "",
        (
            f"**Dataset:** `{_escape_cell(report.dataset_name)}` "
            f"(v`{_escape_cell(report.dataset_version)}`, "
            f"rev `{_escape_cell(report.source_revision)}`) · "
            f"**Run:** `{_escape_cell(report.run_id)}` · "
            f"**Judge:** `{_escape_cell(report.llm_model)}`"
        ),
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Pass rate | {_fmt_pct(report.pass_rate)} ({m.passed_cases}/{m.total_cases}) |",
        f"| Overall score | {report.overall_score:.2f} |",
        f"| Errors | {m.error_count} ({_fmt_pct(m.error_rate)}) |",
        f"| Latency (p50 / p95) | {_fmt_ms(m.latency_p50_ms)} / {_fmt_ms(m.latency_p95_ms)} |",
        f"| Estimated tokens | {m.total_estimated_tokens:,} |",
        "",
    ]

    failing = [r for r in report.results if not r.passed]
    passing = [r for r in report.results if r.passed]

    if failing:
        lines.extend(
            [
                f"### Failing Cases ({len(failing)})",
                "",
                "| Case | Document | Det | Sem | Score | Summary |",
                "| --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for item in failing:
            sem_txt = _fmt_score(item.semantic.score) if item.semantic is not None else "—"
            lines.append(
                f"| `{_escape_cell(item.case_id)}` "
                f"| `{_escape_cell(item.source_doc or '—')}` "
                f"| {_fmt_score(item.deterministic.score)} "
                f"| {sem_txt} "
                f"| {_fmt_score(item.score)} "
                f"| {_escape_cell(_summarize_case_failure(item))} |"
            )
        lines.append("")

    if passing:
        lines.extend(
            [
                "<details>",
                f"<summary>Passing cases ({len(passing)})</summary>",
                "",
                "| Case | Document | Score | Latency |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for item in passing:
            lines.append(
                f"| `{_escape_cell(item.case_id)}` "
                f"| `{_escape_cell(item.source_doc or '—')}` "
                f"| {_fmt_score(item.score)} "
                f"| {_fmt_ms(item.latency_ms)} |"
            )
        lines.extend(["", "</details>", ""])

    return "\n".join(lines).rstrip() + "\n"


def render_diff_markdown(
    diff: DiffReport,
    *,
    baseline: RunReport | None = None,
    candidate: RunReport | None = None,
    threshold: float = 0.15,
) -> str:
    """Render a DiffReport comparison as concise GitHub PR comment Markdown."""
    if diff.has_true_regression:
        gate_heading = "Blocked (Exit 1)"
    elif diff.unchanged_fail > 0:
        gate_heading = "Existing Failures (Exit 0)"
    else:
        gate_heading = "Ready (Exit 0)"

    meta_parts: list[str] = [
        f"**Candidate:** `{_escape_cell(diff.candidate_run_id)}`",
        f"**Baseline:** `{_escape_cell(diff.baseline_run_id)}`",
        f"**Threshold:** `±{threshold:.2f}`",
    ]
    if candidate is not None:
        rev = candidate.source_revision
        if baseline is not None and baseline.source_revision != candidate.source_revision:
            rev = f"{baseline.source_revision} -> {candidate.source_revision}"
        meta_parts.insert(
            0,
            f"**Dataset:** `{_escape_cell(candidate.dataset_name)}` (rev `{_escape_cell(rev)}`)",
        )

    pass_delta = diff.metrics_delta.get("pass_rate_delta")
    score_delta = diff.metrics_delta.get("overall_score_delta")
    p95_delta = diff.metrics_delta.get("latency_p95_ms_delta")

    pass_value = (
        f"{_fmt_pct(candidate.pass_rate)} "
        f"({candidate.metrics.passed_cases}/{candidate.metrics.total_cases})"
        if candidate is not None
        else "—"
    )
    score_value = f"{candidate.overall_score:.2f}" if candidate is not None else "—"
    latency_value = (
        f"{_fmt_ms(candidate.metrics.latency_p50_ms)} / {_fmt_ms(candidate.metrics.latency_p95_ms)}"
        if candidate is not None
        else "—"
    )

    lines: list[str] = [
        f"## DocGuard Comparison — {gate_heading}",
        "",
        " · ".join(meta_parts),
        "",
        "| Metric | Value | Delta |",
        "| --- | ---: | ---: |",
        f"| Pass rate | {pass_value} | {_fmt_delta(pass_delta, unit='%')} |",
        f"| Overall score | {score_value} | {_fmt_delta(score_delta)} |",
        f"| True regressions | {diff.true_regressions} | — |",
        f"| Doc evolutions | {diff.doc_evolutions} | — |",
        f"| Improvements | {diff.improvements} | — |",
        f"| Latency (p50 / p95) | {latency_value} | {_fmt_delta(p95_delta, unit='ms')} |",
        "",
    ]

    cand_by_id: dict[str, CaseResult] = (
        {r.case_id: r for r in candidate.results} if candidate is not None else {}
    )
    base_by_id: dict[str, CaseResult] = (
        {r.case_id: r for r in baseline.results} if baseline is not None else {}
    )

    def _doc_for(case_diff: CaseDiff) -> str:
        cand_res = cand_by_id.get(case_diff.case_id)
        if cand_res is not None and cand_res.source_doc:
            return cand_res.source_doc
        base_res = base_by_id.get(case_diff.case_id)
        if base_res is not None and base_res.source_doc:
            return base_res.source_doc
        return "—"

    def _score_cell(case_diff: CaseDiff) -> str:
        if case_diff.baseline_score is not None and case_diff.candidate_score is not None:
            delta = case_diff.candidate_score - case_diff.baseline_score
            return (
                f"{_fmt_score(case_diff.baseline_score)} → "
                f"{_fmt_score(case_diff.candidate_score)} ({_fmt_delta(delta)})"
            )
        if case_diff.candidate_score is not None:
            return _fmt_score(case_diff.candidate_score)
        return _fmt_score(case_diff.baseline_score)

    attention = [
        cd
        for cd in diff.case_diffs
        if cd.verdict
        in (CaseVerdict.TRUE_REGRESSION, CaseVerdict.FLAKY, CaseVerdict.UNCHANGED_FAIL)
    ]
    evolutions = [cd for cd in diff.case_diffs if cd.verdict == CaseVerdict.DOC_EVOLUTION]
    others = [
        cd
        for cd in diff.case_diffs
        if cd.verdict
        not in (
            CaseVerdict.TRUE_REGRESSION,
            CaseVerdict.FLAKY,
            CaseVerdict.UNCHANGED_FAIL,
            CaseVerdict.DOC_EVOLUTION,
        )
    ]

    if attention:
        lines.extend(
            [
                f"### Regressions & Failures ({len(attention)})",
                "",
                "| Case | Document | Verdict | Score | Reason |",
                "| --- | --- | --- | ---: | --- |",
            ]
        )
        for cd in attention:
            lines.append(
                f"| `{_escape_cell(cd.case_id)}` "
                f"| `{_escape_cell(_doc_for(cd))}` "
                f"| {_verdict_label(cd.verdict)} "
                f"| {_score_cell(cd)} "
                f"| {_escape_cell(cd.reason)} |"
            )
        lines.append("")

    if evolutions:
        lines.extend(
            [
                "<details>",
                f"<summary>Documentation evolutions ({len(evolutions)}) — non-blocking</summary>",
                "",
                "| Case | Document | Revisions | Score | Reason |",
                "| --- | --- | --- | ---: | --- |",
            ]
        )
        for cd in evolutions:
            revs = f"{cd.baseline_revision or '—'} → {cd.candidate_revision or '—'}"
            lines.append(
                f"| `{_escape_cell(cd.case_id)}` "
                f"| `{_escape_cell(_doc_for(cd))}` "
                f"| `{_escape_cell(revs)}` "
                f"| {_score_cell(cd)} "
                f"| {_escape_cell(cd.reason)} |"
            )
        lines.extend(["", "</details>", ""])

    if others:
        lines.extend(
            [
                "<details>",
                f"<summary>Passing &amp; other cases ({len(others)})</summary>",
                "",
                "| Case | Document | Verdict | Score |",
                "| --- | --- | --- | ---: |",
            ]
        )
        for cd in others:
            lines.append(
                f"| `{_escape_cell(cd.case_id)}` "
                f"| `{_escape_cell(_doc_for(cd))}` "
                f"| {_verdict_label(cd.verdict)} "
                f"| {_score_cell(cd)} |"
            )
        lines.extend(["", "</details>", ""])

    return "\n".join(lines).rstrip() + "\n"
