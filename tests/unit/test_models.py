"""Unit tests for DocGuard AI core Pydantic schemas and exports."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import docguard
import docguard.models as models
from docguard.models import (
    AssertionCheck,
    CaseDiff,
    CaseResult,
    CaseVerdict,
    Dataset,
    DeterministicResult,
    DiffReport,
    ProposalBatch,
    RunReport,
    SemanticResult,
    TechnicalMetrics,
    TestCase,
    TestProposal,
)


def test_package_version_and_model_exports() -> None:
    """Package exposes __version__ and docguard.models exports all 13 public types."""
    assert docguard.__version__ == "0.1.0"
    expected_exports = {
        "AssertionCheck",
        "CaseDiff",
        "CaseResult",
        "CaseVerdict",
        "Dataset",
        "DeterministicResult",
        "DiffReport",
        "ProposalBatch",
        "RunReport",
        "SemanticResult",
        "TechnicalMetrics",
        "TestCase",
        "TestProposal",
    }
    assert set(models.__all__) == expected_exports
    for name in expected_exports:
        assert hasattr(models, name)


def test_test_case_minimal_defaults_and_mutable_isolation() -> None:
    """TestCase applies defaults cleanly and isolates mutable list/dict defaults per instance."""
    case_a = TestCase(
        id="tc-1",
        question="What is the limit?",
        expected_answer="100 requests per day.",
        source_doc="pricing.md",
        source_revision="v1",
    )
    case_b = TestCase(
        id="tc-2",
        question="What is the auth method?",
        expected_answer="Bearer token.",
        source_doc="auth.md",
        source_revision="v1",
    )

    assert case_a.required_keywords == []
    assert case_a.forbidden_keywords == []
    assert case_a.regex_patterns == []
    assert case_a.expected_sources == []
    assert case_a.min_semantic_score == 0.7
    assert case_a.max_latency_ms is None
    assert case_a.tags == []
    assert case_a.metadata == {}

    case_a.required_keywords.append("100")
    case_a.metadata["k"] = "v"
    assert case_b.required_keywords == []
    assert case_b.metadata == {}


def test_test_case_preserves_keyword_whitespace_and_allows_uncompiled_regex() -> None:
    """TestCase does not strip intentional whitespace from keywords/regex or pre-compile regex."""
    case = TestCase(
        id="tc-ws",
        question="How is CLI invoked?",
        expected_answer="Run docguard run.",
        source_doc="cli.md",
        source_revision="v1",
        required_keywords=[" docguard "],
        forbidden_keywords=[" deprecated "],
        regex_patterns=["[unclosed-regex"],
    )
    assert case.required_keywords == [" docguard "]
    assert case.forbidden_keywords == [" deprecated "]
    assert case.regex_patterns == ["[unclosed-regex"]


@pytest.mark.parametrize(
    "field_name",
    ["id", "question", "expected_answer", "source_doc", "source_revision"],
)
@pytest.mark.parametrize("bad_value", ["", "   ", "\t\n"])
def test_test_case_rejects_empty_or_whitespace_required_strings(
    field_name: str,
    bad_value: str,
) -> None:
    """TestCase rejects empty or whitespace-only values for required string fields."""
    payload: dict[str, Any] = {
        "id": "tc-1",
        "question": "What is the limit?",
        "expected_answer": "100 requests per day.",
        "source_doc": "pricing.md",
        "source_revision": "v1",
    }
    payload[field_name] = bad_value
    with pytest.raises(ValidationError):
        TestCase(**payload)


def test_test_case_missing_required_field_raises_validation_error() -> None:
    """TestCase requires all core fields."""
    with pytest.raises(ValidationError):
        TestCase(  # type: ignore[call-arg]
            id="tc-1",
            question="Missing expected_answer",
            source_doc="pricing.md",
            source_revision="v1",
        )


@pytest.mark.parametrize("score", [0.0, 0.7, 1.0])
def test_test_case_accepts_valid_min_semantic_score_bounds(score: float) -> None:
    """TestCase accepts min_semantic_score within [0.0, 1.0]."""
    case = TestCase(
        id="tc-1",
        question="Q?",
        expected_answer="A.",
        source_doc="doc.md",
        source_revision="v1",
        min_semantic_score=score,
    )
    assert case.min_semantic_score == score


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_test_case_rejects_out_of_bounds_min_semantic_score(score: float) -> None:
    """TestCase rejects min_semantic_score outside [0.0, 1.0]."""
    with pytest.raises(ValidationError):
        TestCase(
            id="tc-1",
            question="Q?",
            expected_answer="A.",
            source_doc="doc.md",
            source_revision="v1",
            min_semantic_score=score,
        )


@pytest.mark.parametrize("latency", [None, 0.1, 2500.0])
def test_test_case_accepts_valid_max_latency_ms(latency: float | None) -> None:
    """TestCase accepts None or strictly positive max_latency_ms."""
    case = TestCase(
        id="tc-1",
        question="Q?",
        expected_answer="A.",
        source_doc="doc.md",
        source_revision="v1",
        max_latency_ms=latency,
    )
    assert case.max_latency_ms == latency


@pytest.mark.parametrize("latency", [0.0, -1.0])
def test_test_case_rejects_non_positive_max_latency_ms(latency: float) -> None:
    """TestCase rejects max_latency_ms <= 0."""
    with pytest.raises(ValidationError):
        TestCase(
            id="tc-1",
            question="Q?",
            expected_answer="A.",
            source_doc="doc.md",
            source_revision="v1",
            max_latency_ms=latency,
        )


def test_dataset_valid_round_trip_and_empty_cases_allowed(sample_dataset: Dataset) -> None:
    """Dataset serializes/deserializes cleanly and permits an explicit empty cases list."""
    raw = sample_dataset.model_dump_json()
    restored = Dataset.model_validate_json(raw)
    assert restored == sample_dataset
    assert restored.cases[0].id == "cp-001"
    assert restored.cases[1].id == "cp-002"

    empty_ds = Dataset(name="empty", version="1.0", source_revision="v1", cases=[])
    assert empty_ds.description == ""
    assert empty_ds.cases == []


def test_dataset_rejects_missing_cases_duplicate_ids_and_blank_metadata() -> None:
    """Dataset enforces presence of cases, unique case.id values, and non-blank strings."""
    with pytest.raises(ValidationError):
        Dataset(name="ds", version="1.0", source_revision="v1")  # type: ignore[call-arg]

    c1 = TestCase(
        id="dup-1",
        question="Q1?",
        expected_answer="A1.",
        source_doc="a.md",
        source_revision="v1",
    )
    c2 = TestCase(
        id="dup-1",
        question="Q2?",
        expected_answer="A2.",
        source_doc="b.md",
        source_revision="v1",
    )
    with pytest.raises(ValidationError, match="dup-1"):
        Dataset(name="ds", version="1.0", source_revision="v1", cases=[c1, c2])

    for field_name in ("name", "version", "source_revision"):
        payload: dict[str, Any] = {
            "name": "ds",
            "version": "1.0",
            "source_revision": "v1",
            "cases": [],
        }
        payload[field_name] = "  "
        with pytest.raises(ValidationError):
            Dataset(**payload)


def test_assertion_check_and_deterministic_result_validation() -> None:
    """AssertionCheck and DeterministicResult validate names, defaults, and score bounds."""
    check = AssertionCheck(name="non_empty", passed=True)
    assert check.detail == ""

    with pytest.raises(ValidationError):
        AssertionCheck(name="   ", passed=True)

    det = DeterministicResult(passed=False, score=0.5, checks=[check], failures=["missing kw"])
    assert det.score == 0.5

    with pytest.raises(ValidationError):
        DeterministicResult(passed=True, score=1.2)
    with pytest.raises(ValidationError):
        DeterministicResult(passed=False, score=-0.1)


def test_semantic_result_and_case_result_validation(
    sample_deterministic_result: DeterministicResult,
    sample_case_result: CaseResult,
) -> None:
    """SemanticResult and CaseResult validate bounds, optional fields, and JSON round-trip."""
    sem = SemanticResult(passed=True, score=0.85, error="partial warning")
    assert sem.estimated_tokens == 0
    assert sem.error == "partial warning"

    with pytest.raises(ValidationError):
        SemanticResult(passed=True, score=1.5)
    with pytest.raises(ValidationError):
        SemanticResult(passed=True, score=0.5, estimated_tokens=-1)

    no_sem = CaseResult(
        case_id="cp-001",
        question="Q?",
        source_revision="v1",
        deterministic=sample_deterministic_result,
        semantic=None,
        passed=True,
        score=1.0,
    )
    assert no_sem.semantic is None
    assert no_sem.latency_ms == 0.0

    with pytest.raises(ValidationError):
        CaseResult(
            case_id=" ",
            question="Q?",
            source_revision="v1",
            deterministic=sample_deterministic_result,
            passed=True,
            score=1.0,
        )
    with pytest.raises(ValidationError):
        CaseResult(
            case_id="cp-001",
            question="Q?",
            source_revision="v1",
            deterministic=sample_deterministic_result,
            latency_ms=-5.0,
            passed=True,
            score=1.0,
        )
    with pytest.raises(ValidationError):
        CaseResult(
            case_id="cp-001",
            question="Q?",
            source_revision="v1",
            deterministic=sample_deterministic_result,
            passed=True,
            score=1.1,
        )

    restored = CaseResult.model_validate_json(sample_case_result.model_dump_json())
    assert restored == sample_case_result


def test_technical_metrics_bounds_and_zero_values() -> None:
    """TechnicalMetrics allows zero counts/latencies and rejects negative or invalid rates."""
    zero_metrics = TechnicalMetrics(
        total_cases=0,
        passed_cases=0,
        failed_cases=0,
        error_count=0,
        error_rate=0.0,
        latency_p50_ms=0.0,
        latency_p95_ms=0.0,
        total_estimated_tokens=0,
    )
    assert zero_metrics.total_cases == 0

    for bad_kwargs in (
        {"total_cases": -1},
        {"passed_cases": -1},
        {"failed_cases": -1},
        {"error_count": -1},
        {"total_estimated_tokens": -1},
        {"latency_p50_ms": -0.1},
        {"latency_p95_ms": -0.1},
        {"error_rate": -0.01},
        {"error_rate": 1.01},
    ):
        payload: dict[str, Any] = zero_metrics.model_dump()
        payload.update(bad_kwargs)
        with pytest.raises(ValidationError):
            TechnicalMetrics(**payload)


def test_run_report_timestamp_utc_and_round_trip(
    sample_technical_metrics: TechnicalMetrics,
    sample_run_report: RunReport,
) -> None:
    """RunReport defaults and normalizes timestamps to UTC and round-trips cleanly."""
    defaulted = RunReport(
        run_id="run-default",
        dataset_name="cloudpulse",
        dataset_version="1.0",
        source_revision="v1",
        target_url="http://127.0.0.1:8000",
        llm_model="qwen2.5:7b",
        metrics=sample_technical_metrics,
        pass_rate=1.0,
        overall_score=1.0,
        results=[],
    )
    assert defaulted.timestamp.tzinfo == UTC
    assert defaulted.results == []

    naive = RunReport(
        run_id="run-naive",
        timestamp=datetime(2026, 11, 25, 16, 0, 0),
        dataset_name="cloudpulse",
        dataset_version="1.0",
        source_revision="v1",
        target_url="http://127.0.0.1:8000",
        llm_model="qwen2.5:7b",
        metrics=sample_technical_metrics,
        pass_rate=1.0,
        overall_score=1.0,
        results=[],
    )
    assert naive.timestamp == datetime(2026, 11, 25, 16, 0, 0, tzinfo=UTC)

    offset_tz = timezone(timedelta(hours=2))
    offset_report = RunReport(
        run_id="run-offset",
        timestamp=datetime(2026, 11, 25, 18, 0, 0, tzinfo=offset_tz),
        dataset_name="cloudpulse",
        dataset_version="1.0",
        source_revision="v1",
        target_url="http://127.0.0.1:8000",
        llm_model="qwen2.5:7b",
        metrics=sample_technical_metrics,
        pass_rate=1.0,
        overall_score=1.0,
        results=[],
    )
    assert offset_report.timestamp == datetime(2026, 11, 25, 16, 0, 0, tzinfo=UTC)

    iso_loaded = RunReport.model_validate(
        {
            **defaulted.model_dump(),
            "timestamp": "2026-11-25T16:00:00Z",
        }
    )
    assert iso_loaded.timestamp == datetime(2026, 11, 25, 16, 0, 0, tzinfo=UTC)

    restored = RunReport.model_validate_json(sample_run_report.model_dump_json())
    assert restored == sample_run_report

    with pytest.raises(ValidationError):
        RunReport(
            run_id="  ",
            dataset_name="cloudpulse",
            dataset_version="1.0",
            source_revision="v1",
            target_url="http://127.0.0.1:8000",
            llm_model="qwen2.5:7b",
            metrics=sample_technical_metrics,
            pass_rate=1.0,
            overall_score=1.0,
            results=[],
        )
    with pytest.raises(ValidationError):
        RunReport(
            run_id="run-bad-rate",
            dataset_name="cloudpulse",
            dataset_version="1.0",
            source_revision="v1",
            target_url="http://127.0.0.1:8000",
            llm_model="qwen2.5:7b",
            metrics=sample_technical_metrics,
            pass_rate=1.2,
            overall_score=0.5,
            results=[],
        )


def test_case_verdict_case_diff_and_diff_report_serialization() -> None:
    """CaseVerdict serializes as lowercase strings and round-trips back to Enum members."""
    expected_values = {
        CaseVerdict.UNCHANGED_PASS: "unchanged_pass",
        CaseVerdict.UNCHANGED_FAIL: "unchanged_fail",
        CaseVerdict.IMPROVEMENT: "improvement",
        CaseVerdict.TRUE_REGRESSION: "true_regression",
        CaseVerdict.DOC_EVOLUTION: "doc_evolution",
        CaseVerdict.ADDED: "added",
        CaseVerdict.REMOVED: "removed",
    }
    for member, raw_val in expected_values.items():
        assert isinstance(member, str)
        assert member == raw_val
        assert member.value == raw_val

    added_diff = CaseDiff(
        case_id="cp-016",
        verdict=CaseVerdict.ADDED,
        reason="New case added for v2 endpoint.",
    )
    assert added_diff.baseline_passed is None
    assert added_diff.candidate_score is None

    reg_diff = CaseDiff(
        case_id="cp-001",
        verdict=CaseVerdict.TRUE_REGRESSION,
        baseline_passed=True,
        candidate_passed=False,
        baseline_score=1.0,
        candidate_score=0.2,
        baseline_revision="v1",
        candidate_revision="v1",
        reason="Returned stale 100 quota while source_revision remained v1.",
    )
    report = DiffReport(
        baseline_run_id="run-1",
        candidate_run_id="run-2",
        has_true_regression=True,
        true_regressions=1,
        doc_evolutions=0,
        improvements=0,
        added=1,
        summary={"true_regression": 1, "added": 1},
        metrics_delta={"pass_rate": -0.5},
        case_diffs=[reg_diff, added_diff],
    )
    assert report.unchanged_pass == 0
    assert report.unchanged_fail == 0
    assert report.removed == 0

    dumped = report.model_dump(mode="json")
    assert dumped["case_diffs"][0]["verdict"] == "true_regression"

    restored = DiffReport.model_validate_json(report.model_dump_json())
    assert restored == report
    assert isinstance(restored.case_diffs[0].verdict, CaseVerdict)
    assert restored.case_diffs[0].verdict is CaseVerdict.TRUE_REGRESSION

    with pytest.raises(ValidationError):
        CaseDiff(
            case_id="cp-001",
            verdict="not_a_verdict",  # type: ignore[arg-type]
            reason="Invalid enum value",
        )
    with pytest.raises(ValidationError):
        CaseDiff(
            case_id="cp-001",
            verdict=CaseVerdict.IMPROVEMENT,
            baseline_score=1.5,
            reason="Score out of range",
        )
    with pytest.raises(ValidationError):
        DiffReport(
            baseline_run_id="run-1",
            candidate_run_id="run-2",
            has_true_regression=False,
            true_regressions=-1,
            doc_evolutions=0,
            improvements=0,
        )


def test_test_proposal_and_proposal_batch_validation(sample_test_proposal: TestProposal) -> None:
    """TestProposal and ProposalBatch enforce Literal change_type, non-blank strings, round-trip."""
    for change_type in ("added", "modified", "deleted"):
        prop = TestProposal(
            proposal_id=f"p-{change_type}",
            source_file="pricing.md",
            change_type=change_type,
            source_revision="v2",
            question="What changed?",
            expected_answer="Updated plan details.",
            rationale="Markdown section changed.",
        )
        assert prop.section is None
        assert prop.diff_excerpt == ""

    with pytest.raises(ValidationError):
        TestProposal(
            proposal_id="p-bad",
            source_file="pricing.md",
            change_type="renamed",  # type: ignore[arg-type]
            source_revision="v2",
            question="What changed?",
            expected_answer="Updated plan details.",
            rationale="Invalid change_type",
        )

    with pytest.raises(ValidationError):
        TestProposal(
            proposal_id="  ",
            source_file="pricing.md",
            change_type="added",
            source_revision="v2",
            question="What changed?",
            expected_answer="Updated plan details.",
            rationale="Blank proposal_id",
        )

    batch = ProposalBatch(
        source_revision="v2",
        changed_files=["pricing.md"],
        proposals=[sample_test_proposal],
    )
    restored = ProposalBatch.model_validate_json(batch.model_dump_json())
    assert restored == batch

    empty_batch = ProposalBatch(source_revision="v2")
    assert empty_batch.changed_files == []
    assert empty_batch.proposals == []

    with pytest.raises(ValidationError):
        ProposalBatch(source_revision=" ")


@pytest.mark.parametrize("bad_float", [float("inf"), float("-inf"), float("nan")])
def test_models_reject_non_finite_floats(
    bad_float: float,
    sample_deterministic_result: DeterministicResult,
    sample_technical_metrics: TechnicalMetrics,
) -> None:
    """Models reject inf, -inf, and nan across float fields and metrics_delta."""
    with pytest.raises(ValidationError):
        TestCase(
            id="tc-inf",
            question="Q?",
            expected_answer="A.",
            source_doc="doc.md",
            source_revision="v1",
            max_latency_ms=bad_float,
        )

    with pytest.raises(ValidationError):
        TestCase(
            id="tc-sem-inf",
            question="Q?",
            expected_answer="A.",
            source_doc="doc.md",
            source_revision="v1",
            min_semantic_score=bad_float,
        )

    with pytest.raises(ValidationError):
        CaseResult(
            case_id="cp-001",
            question="Q?",
            source_revision="v1",
            latency_ms=bad_float,
            deterministic=sample_deterministic_result,
            passed=True,
            score=1.0,
        )

    with pytest.raises(ValidationError):
        TechnicalMetrics(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            error_count=0,
            error_rate=0.0,
            latency_p50_ms=bad_float,
            latency_p95_ms=10.0,
            total_estimated_tokens=10,
        )

    with pytest.raises(ValidationError):
        TechnicalMetrics(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            error_count=0,
            error_rate=0.0,
            latency_p50_ms=10.0,
            latency_p95_ms=bad_float,
            total_estimated_tokens=10,
        )

    with pytest.raises(ValidationError):
        RunReport(
            run_id="run-bad-float",
            dataset_name="cloudpulse",
            dataset_version="1.0",
            source_revision="v1",
            target_url="http://127.0.0.1:8000",
            llm_model="qwen2.5:7b",
            metrics=sample_technical_metrics,
            pass_rate=bad_float,
            overall_score=1.0,
            results=[],
        )

    with pytest.raises(ValidationError):
        CaseDiff(
            case_id="cp-001",
            verdict=CaseVerdict.IMPROVEMENT,
            baseline_score=bad_float,
            reason="Non-finite baseline score",
        )

    with pytest.raises(ValidationError):
        DiffReport(
            baseline_run_id="run-1",
            candidate_run_id="run-2",
            has_true_regression=False,
            true_regressions=0,
            doc_evolutions=0,
            improvements=0,
            metrics_delta={"latency_p50_ms": bad_float},
        )


def test_test_case_metadata_accepts_normal_values() -> None:
    """TestCase.metadata preserves arbitrary normal key-value pairs."""
    case = TestCase(
        id="tc-meta",
        question="Q?",
        expected_answer="A.",
        source_doc="doc.md",
        source_revision="v1",
        metadata={"k": 1, "nested": {"flag": True}},
    )
    assert case.metadata == {"k": 1, "nested": {"flag": True}}


def test_conftest_marker_expr_selects_handles_hyphenated_and_colon_markers() -> None:
    """_marker_expr_selects parses hyphenated/colon marker tokens inside nested not(...)."""
    conftest_path = Path(__file__).resolve().parents[1] / "conftest.py"
    spec = importlib.util.spec_from_file_location("docguard_root_conftest", conftest_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    selects = module._marker_expr_selects

    assert (
        selects(
            "unit and not (foo-bar and live_ollama)",
            "live_ollama",
            {"live_ollama", "unit"},
        )
        is False
    )
    assert selects("foo-bar or live_ollama", "live_ollama", {"live_ollama", "unit"}) is True
    assert selects("not (foo-bar or live_ollama)", "live_ollama", {"live_ollama", "unit"}) is False
    assert selects("tier:1 and live_ollama", "live_ollama", {"tier:1", "live_ollama"}) is True
    assert (
        selects(
            "tier:1 and not (tier:2 or live_ollama)",
            "live_ollama",
            {"tier:1", "live_ollama"},
        )
        is False
    )
    assert selects("not (foo-bar and not live_ollama)", "live_ollama", {"live_ollama"}) is True
    assert selects("(", "live_ollama", {"live_ollama"}) is False
