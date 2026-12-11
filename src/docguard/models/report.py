"""Pydantic schemas for evaluation run reports and baseline comparisons."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _require_non_whitespace(value: str, info: ValidationInfo) -> str:
    if not value.strip():
        raise ValueError(f"{info.field_name} must not be empty or whitespace-only")
    return value


class AssertionCheck(BaseModel):
    """Outcome of a single deterministic assertion check."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = Field(min_length=1)
    passed: bool
    detail: str = ""

    @field_validator("name")
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)


class DeterministicResult(BaseModel):
    """Aggregated deterministic evaluation outcome for a test case."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    checks: list[AssertionCheck] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


class SemanticResult(BaseModel):
    """LLM-as-a-Judge semantic evaluation outcome for a test case."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    judge_model: str = ""
    estimated_tokens: int = Field(default=0, ge=0)
    error: str | None = None


class RAGDiagnostics(BaseModel):
    """Split retrieval accuracy and answer faithfulness diagnostics for RAG outputs."""

    model_config = ConfigDict(allow_inf_nan=False)

    retrieval_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieval_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    faithfulness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_claims: list[str] = Field(default_factory=list)


class TrialSummary(BaseModel):
    """Aggregated multi-trial execution statistics for flake detection."""

    model_config = ConfigDict(allow_inf_nan=False)

    trials: int = Field(default=1, ge=1)
    passed_trials: int = Field(default=0, ge=0)
    failed_trials: int = Field(default=0, ge=0)
    scores: list[float] = Field(default_factory=list)
    score_mean: float = Field(default=0.0, ge=0.0, le=1.0)
    score_std: float = Field(default=0.0, ge=0.0)
    score_min: float = Field(default=0.0, ge=0.0, le=1.0)
    score_max: float = Field(default=0.0, ge=0.0, le=1.0)
    is_flaky: bool = False


class CaseResult(BaseModel):
    """Complete evaluation outcome for a single test case."""

    model_config = ConfigDict(allow_inf_nan=False)

    case_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    source_doc: str = ""
    source_revision: str = Field(min_length=1)
    answer: str = ""
    sources: list[str] = Field(default_factory=list)
    http_status: int | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None
    deterministic: DeterministicResult
    semantic: SemanticResult | None = None
    rag_diagnostics: RAGDiagnostics | None = None
    trial_summary: TrialSummary | None = None
    passed: bool
    score: float = Field(ge=0.0, le=1.0)

    @field_validator("case_id", "question", "source_revision")
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)


class TechnicalMetrics(BaseModel):
    """Technical telemetry aggregated across an evaluation run."""

    model_config = ConfigDict(allow_inf_nan=False)

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    error_count: int = Field(ge=0)
    error_rate: float = Field(ge=0.0, le=1.0)
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)
    total_estimated_tokens: int = Field(ge=0)


class RunReport(BaseModel):
    """Traceable JSON report produced by an evaluation run."""

    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str = Field(min_length=1)
    timestamp: datetime = Field(default_factory=_utc_now)
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    target_url: str = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    metrics: TechnicalMetrics
    pass_rate: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    results: list[CaseResult]

    @field_validator(
        "run_id",
        "dataset_name",
        "dataset_version",
        "source_revision",
        "target_url",
        "llm_model",
    )
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)

    @field_validator("timestamp")
    @classmethod
    def _normalize_timestamp_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class CaseVerdict(StrEnum):
    """Classification of a test case change between baseline and candidate runs."""

    UNCHANGED_PASS = "unchanged_pass"
    UNCHANGED_FAIL = "unchanged_fail"
    IMPROVEMENT = "improvement"
    TRUE_REGRESSION = "true_regression"
    DOC_EVOLUTION = "doc_evolution"
    FLAKY = "flaky"
    ADDED = "added"
    REMOVED = "removed"


class CaseDiff(BaseModel):
    """Per-case comparison entry between baseline and candidate run reports."""

    model_config = ConfigDict(allow_inf_nan=False)

    case_id: str = Field(min_length=1)
    verdict: CaseVerdict
    baseline_passed: bool | None = None
    candidate_passed: bool | None = None
    baseline_score: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_score: float | None = Field(default=None, ge=0.0, le=1.0)
    baseline_revision: str | None = None
    candidate_revision: str | None = None
    reason: str = Field(min_length=1)

    @field_validator("case_id", "reason")
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)


class DiffReport(BaseModel):
    """Comparison report distinguishing true regressions from documentation evolution."""

    model_config = ConfigDict(allow_inf_nan=False)

    baseline_run_id: str = Field(min_length=1)
    candidate_run_id: str = Field(min_length=1)
    has_true_regression: bool
    true_regressions: int = Field(ge=0)
    doc_evolutions: int = Field(ge=0)
    improvements: int = Field(ge=0)
    flaky_cases: int = Field(default=0, ge=0)
    unchanged_pass: int = Field(default=0, ge=0)
    unchanged_fail: int = Field(default=0, ge=0)
    added: int = Field(default=0, ge=0)
    removed: int = Field(default=0, ge=0)
    summary: dict[str, int] = Field(default_factory=dict)
    metrics_delta: dict[str, float] = Field(default_factory=dict)
    case_diffs: list[CaseDiff] = Field(default_factory=list)

    @field_validator("baseline_run_id", "candidate_run_id")
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)
