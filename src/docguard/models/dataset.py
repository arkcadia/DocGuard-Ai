"""Pydantic schemas for versioned evaluation datasets and test cases."""

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


def _require_non_whitespace(value: str, info: ValidationInfo) -> str:
    if not value.strip():
        raise ValueError(f"{info.field_name} must not be empty or whitespace-only")
    return value


class TestCase(BaseModel):
    """A single documentation-grounded evaluation test case."""

    model_config = ConfigDict(allow_inf_nan=False)
    __test__: ClassVar[bool] = False

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    source_doc: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    required_keywords: list[str] = Field(default_factory=list)
    forbidden_keywords: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    min_semantic_score: float = Field(default=0.7, ge=0.0, le=1.0)
    max_latency_ms: float | None = Field(default=None, gt=0.0)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "question", "expected_answer", "source_doc", "source_revision")
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)


class Dataset(BaseModel):
    """A versioned collection of evaluation test cases tied to a documentation revision."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    description: str = ""
    cases: list[TestCase]

    @field_validator("name", "version", "source_revision")
    @classmethod
    def _validate_non_whitespace(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)

    @field_validator("cases")
    @classmethod
    def _validate_unique_case_ids(cls, cases: list[TestCase]) -> list[TestCase]:
        seen: set[str] = set()
        duplicates: list[str] = []
        for case in cases:
            if case.id in seen and case.id not in duplicates:
                duplicates.append(case.id)
            seen.add(case.id)
        if duplicates:
            dup_str = ", ".join(duplicates)
            raise ValueError(f"Duplicate test case IDs in dataset: {dup_str}")
        return cases
