"""Unit tests for split retrieval accuracy vs. answer faithfulness diagnostics."""

from __future__ import annotations

from docguard.connector.http_client import AssistantResponse
from docguard.evaluators.faithfulness import evaluate_rag_diagnostics
from docguard.models.dataset import TestCase


def _make_pricing_case() -> TestCase:
    return TestCase(
        id="cp-01",
        question="How many daily API requests are included in the CloudPulse Free plan?",
        expected_answer="500 daily API requests.",
        source_doc="pricing.md",
        source_revision="v2",
        required_keywords=["500", "Free"],
        expected_sources=["pricing.md"],
    )


def test_rag_diagnostics_grounded_answer_scores_high() -> None:
    case = _make_pricing_case()
    resp = AssistantResponse(
        answer="The CloudPulse Free plan costs $0 per month and includes 500 daily API requests.",
        sources=["pricing.md"],
        retrieved_chunks=[
            {
                "source": "docs/v2/pricing.md",
                "text": (
                    "Free Plan: CloudPulse Free plan costs $0 per month and includes "
                    "500 daily API requests."
                ),
            }
        ],
        http_status=200,
    )
    diag = evaluate_rag_diagnostics(case, resp)
    assert diag.retrieval_recall == 1.0
    assert diag.retrieval_precision == 1.0
    assert diag.faithfulness_score is not None
    assert diag.faithfulness_score >= 0.85
    assert diag.unsupported_claims == []


def test_rag_diagnostics_flags_unsupported_stale_numeric_claim() -> None:
    case = _make_pricing_case()
    resp = AssistantResponse(
        answer="The CloudPulse Free plan costs $0 per month and includes 100 daily API requests.",
        sources=["pricing.md", "faq.md"],
        retrieved_chunks=[
            {
                "source": "pricing.md",
                "text": (
                    "Free Plan: CloudPulse Free plan costs $0 per month and includes "
                    "500 daily API requests."
                ),
            }
        ],
        http_status=200,
    )
    diag = evaluate_rag_diagnostics(case, resp)
    assert diag.retrieval_recall == 1.0
    assert diag.retrieval_precision == 0.5
    assert diag.faithfulness_score is not None
    assert diag.faithfulness_score <= 0.5
    assert any("100" in claim for claim in diag.unsupported_claims)


def test_rag_diagnostics_handles_missing_chunks_and_missed_retrieval() -> None:
    case = _make_pricing_case()
    resp = AssistantResponse(
        answer="Free plan includes 500 daily API requests.",
        sources=["quickstart.md"],
        retrieved_chunks=[],
        http_status=200,
    )
    diag = evaluate_rag_diagnostics(case, resp)
    assert diag.retrieval_recall == 0.0
    assert diag.retrieval_precision == 0.0
    assert diag.faithfulness_score is None
    assert diag.unsupported_claims == []
