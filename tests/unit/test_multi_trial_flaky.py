"""Unit tests for multi-trial execution, flake detection, and comparator/UI integration."""

from __future__ import annotations

import httpx

from docguard.connector.http_client import SafeAssistantClient
from docguard.engine.comparator import compare_reports
from docguard.engine.runner import run_evaluation
from docguard.models.dataset import Dataset, TestCase
from docguard.models.report import CaseVerdict
from docguard.reporters.markdown import render_diff_markdown
from docguard.ui.analytics import build_dashboard_payload


def _single_case_dataset() -> Dataset:
    return Dataset(
        name="flaky-suite",
        version="2.0",
        source_revision="v2",
        cases=[
            TestCase(
                id="cp-01",
                question="What is the Free plan daily request quota?",
                expected_answer="500 daily API requests.",
                source_doc="pricing.md",
                source_revision="v2",
                required_keywords=["500"],
                forbidden_keywords=["100"],
                expected_sources=["pricing.md"],
            )
        ],
    )


def test_multi_trial_detects_flaky_and_comparator_distinguishes_from_regression() -> None:
    ds = _single_case_dataset()

    # Clean baseline (all 3 trials pass)
    def clean_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer": "Free plan includes 500 daily API requests.",
                "sources": ["pricing.md"],
                "retrieved_chunks": [{"source": "pricing.md", "text": "500 daily API requests."}],
            },
        )

    with SafeAssistantClient(
        "https://assistant.example.com",
        transport=httpx.MockTransport(clean_handler),
        resolve_dns=False,
    ) as base_client:
        baseline = run_evaluation(ds, base_client, use_semantic=False, trials=3)

    assert baseline.results[0].trial_summary is not None
    assert baseline.results[0].trial_summary.passed_trials == 3
    assert baseline.results[0].trial_summary.is_flaky is False
    assert baseline.results[0].passed is True

    # Flaky candidate: 2 pass, 1 stale fail across 3 trials
    call_count = 0

    def flaky_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            return httpx.Response(
                200,
                json={
                    "answer": "Free plan includes 100 daily API requests.",
                    "sources": ["pricing.md"],
                    "retrieved_chunks": [
                        {"source": "pricing.md", "text": "500 daily API requests."}
                    ],
                },
            )
        return clean_handler(_req)

    with SafeAssistantClient(
        "https://assistant.example.com",
        transport=httpx.MockTransport(flaky_handler),
        resolve_dns=False,
    ) as flaky_client:
        candidate = run_evaluation(ds, flaky_client, use_semantic=False, trials=3)

    cand_res = candidate.results[0]
    assert cand_res.trial_summary is not None
    assert cand_res.trial_summary.trials == 3
    assert cand_res.trial_summary.passed_trials == 2
    assert cand_res.trial_summary.failed_trials == 1
    assert cand_res.trial_summary.is_flaky is True
    assert cand_res.trial_summary.score_std > 0.0
    assert cand_res.rag_diagnostics is not None
    assert any("100" in c for c in cand_res.rag_diagnostics.unsupported_claims)

    # Default compare: classified as FLAKY, non-blocking (has_true_regression=False)
    diff_warn = compare_reports(baseline, candidate)
    assert diff_warn.flaky_cases == 1
    assert diff_warn.true_regressions == 0
    assert diff_warn.has_true_regression is False
    assert diff_warn.case_diffs[0].verdict == CaseVerdict.FLAKY

    # Strict compare with fail_on_flaky=True blocks CI
    diff_strict = compare_reports(baseline, candidate, fail_on_flaky=True)
    assert diff_strict.flaky_cases == 1
    assert diff_strict.has_true_regression is True

    # Markdown and UI analytics surface FLAKY and RAG diagnostics cleanly
    md = render_diff_markdown(diff_warn, baseline=baseline, candidate=candidate)
    assert "Flaky" in md

    payload = build_dashboard_payload(candidate=candidate, baseline=baseline, diff=diff_warn)
    assert payload.gate is not None
    assert payload.gate.flaky_cases == 1
    diag = payload.cases[0]
    assert diag.verdict == "flaky"
    assert diag.trial_summary is not None
    assert diag.trial_summary.is_flaky is True
    assert diag.retrieval_recall == 1.0
    assert "flaky_behavior" in diag.failure_categories
