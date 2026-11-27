"""Pydantic schemas for test case proposals generated from Markdown diffs."""

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


def _require_non_whitespace(value: str, info: ValidationInfo) -> str:
    if not value.strip():
        raise ValueError(f"{info.field_name} must not be empty or whitespace-only")
    return value


class TestProposal(BaseModel):
    """Human-reviewable candidate test case proposed from a documentation diff."""

    model_config = ConfigDict(allow_inf_nan=False)
    __test__: ClassVar[bool] = False

    proposal_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    section: str | None = None
    change_type: Literal["added", "modified", "deleted"]
    source_revision: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    required_keywords: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)
    diff_excerpt: str = ""

    @field_validator(
        "proposal_id",
        "source_file",
        "source_revision",
        "question",
        "expected_answer",
        "rationale",
    )
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)


class ProposalBatch(BaseModel):
    """Batch of candidate test proposals produced from a documentation diff."""

    model_config = ConfigDict(allow_inf_nan=False)

    source_revision: str = Field(min_length=1)
    changed_files: list[str] = Field(default_factory=list)
    proposals: list[TestProposal] = Field(default_factory=list)

    @field_validator("source_revision")
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)
