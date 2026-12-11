"""Pure applier converting reviewed TestProposals into an updated versioned Dataset."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from docguard.models.dataset import Dataset, TestCase
from docguard.models.proposal import ProposalBatch, TestProposal

_PREFIX_NUM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*?-)(\d+)$")


def _require_non_whitespace(value: str, info: ValidationInfo) -> str:
    if not value.strip():
        raise ValueError(f"{info.field_name} must not be empty or whitespace-only")
    return value


class ApplyDecision(BaseModel):
    """Human review decision and optional field overrides for a single TestProposal."""

    model_config = ConfigDict(allow_inf_nan=False)

    proposal_id: str = Field(min_length=1)
    action: Literal["approve", "reject"] = "approve"
    case_id: str | None = None
    question: str | None = None
    expected_answer: str | None = None
    required_keywords: list[str] | None = None
    forbidden_keywords: list[str] | None = None
    expected_sources: list[str] | None = None
    tags: list[str] | None = None

    @field_validator("proposal_id")
    @classmethod
    def _validate_proposal_id(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_whitespace(value, info)

    @field_validator("case_id", "question", "expected_answer")
    @classmethod
    def _validate_optional_non_whitespace(
        cls, value: str | None, info: ValidationInfo
    ) -> str | None:
        if value is not None and not value.strip():
            raise ValueError(f"{info.field_name} must not be empty or whitespace-only")
        return value.strip() if value is not None else None


class ApplyResult(BaseModel):
    """Structured outcome of applying reviewed TestProposals to a Dataset."""

    model_config = ConfigDict(allow_inf_nan=False)

    dataset: Dataset
    added_case_ids: list[str] = Field(default_factory=list)
    updated_case_ids: list[str] = Field(default_factory=list)
    skipped_proposal_ids: list[str] = Field(default_factory=list)


def _detect_id_series(cases: list[TestCase]) -> tuple[str, int, int] | None:
    """Detect a sequential `<prefix-><digits>` series (prefix, max_num, zero_pad_width)."""
    prefix_counts: dict[str, list[tuple[int, int]]] = {}
    for case in cases:
        m = _PREFIX_NUM_RE.match(case.id)
        if m:
            prefix, digits = m.group(1), m.group(2)
            prefix_counts.setdefault(prefix, []).append((int(digits), len(digits)))
    if not prefix_counts:
        return None
    best_prefix, items = max(prefix_counts.items(), key=lambda kv: len(kv[1]))
    max_num = max(num for num, _ in items)
    pad_width = max(width for _, width in items)
    return best_prefix, max_num, pad_width


def _next_case_id(
    proposal: TestProposal,
    used_ids: set[str],
    series: list[object],
) -> str:
    """Allocate a deterministic, collision-free TestCase ID."""
    if series:
        prefix = str(series[0])
        next_num = int(series[1]) + 1  # type: ignore[call-overload]
        pad_width = int(series[2])  # type: ignore[call-overload]
        candidate = f"{prefix}{next_num:0{pad_width}d}"
        while candidate in used_ids:
            next_num += 1
            candidate = f"{prefix}{next_num:0{pad_width}d}"
        series[1] = next_num
        return candidate

    base_id = proposal.proposal_id.strip()
    if base_id not in used_ids:
        return base_id
    suffix = 2
    while f"{base_id}-{suffix}" in used_ids:
        suffix += 1
    return f"{base_id}-{suffix}"


def _clean_string_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in values:
        item = raw.strip()
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def apply_proposals(
    dataset: Dataset,
    batch: ProposalBatch,
    *,
    decisions: list[ApplyDecision] | None = None,
    new_version: str | None = None,
    new_source_revision: str | None = None,
    update_existing_matching_doc: bool = False,
) -> ApplyResult:
    """Apply reviewed proposals from `batch` onto a copy of `dataset`."""
    if new_version is not None and not new_version.strip():
        raise ValueError("new_version must not be empty or whitespace-only")
    if new_source_revision is not None and not new_source_revision.strip():
        raise ValueError("new_source_revision must not be empty or whitespace-only")

    proposals_by_id = {p.proposal_id: p for p in batch.proposals}
    decision_map: dict[str, ApplyDecision] = {}
    if decisions is not None:
        for item in decisions:
            if item.proposal_id not in proposals_by_id:
                raise ValueError(f"Unknown proposal_id in decisions: {item.proposal_id!r}")
            if item.proposal_id in decision_map:
                raise ValueError(f"Duplicate decision for proposal_id: {item.proposal_id!r}")
            decision_map[item.proposal_id] = item

    target_revision = (
        new_source_revision.strip()
        if new_source_revision is not None
        else batch.source_revision.strip()
    )
    target_version = new_version.strip() if new_version is not None else dataset.version

    updated_cases: list[TestCase] = [c.model_copy(deep=True) for c in dataset.cases]
    used_ids: set[str] = {c.id for c in updated_cases}
    detected = _detect_id_series(updated_cases)
    series_state: list[object] = list(detected) if detected is not None else []

    added_ids: list[str] = []
    updated_ids: list[str] = []
    skipped_ids: list[str] = []

    for proposal in batch.proposals:
        dec = decision_map.get(proposal.proposal_id)
        if decisions is not None and (dec is None or dec.action == "reject"):
            skipped_ids.append(proposal.proposal_id)
            continue

        question = (dec.question if dec and dec.question else proposal.question).strip()
        expected_answer = (
            dec.expected_answer if dec and dec.expected_answer else proposal.expected_answer
        ).strip()
        required_keywords = _clean_string_list(
            dec.required_keywords
            if dec and dec.required_keywords is not None
            else proposal.required_keywords
        )
        forbidden_keywords = _clean_string_list(
            dec.forbidden_keywords if dec and dec.forbidden_keywords is not None else []
        )
        expected_sources = _clean_string_list(
            dec.expected_sources
            if dec and dec.expected_sources is not None
            else (proposal.expected_sources or [proposal.source_file])
        )
        base_tags = list(dec.tags) if dec and dec.tags is not None else ["proposed"]
        if proposal.change_type == "deleted" and "doc_deleted" not in base_tags:
            base_tags.append("doc_deleted")
        tags = _clean_string_list(base_tags)

        metadata = {
            "proposal_id": proposal.proposal_id,
            "change_type": proposal.change_type,
            "rationale": proposal.rationale,
        }
        if proposal.section:
            metadata["section"] = proposal.section

        match_idx: int | None = None
        if update_existing_matching_doc:
            q_norm = " ".join(question.lower().split())
            for idx, existing in enumerate(updated_cases):
                if dec and dec.case_id and existing.id == dec.case_id:
                    match_idx = idx
                    break
                if (
                    existing.source_doc == proposal.source_file
                    and " ".join(existing.question.lower().split()) == q_norm
                ):
                    match_idx = idx
                    break

        if match_idx is not None:
            existing_case = updated_cases[match_idx]
            merged_tags = _clean_string_list([*existing_case.tags, *tags])
            merged_meta = {**existing_case.metadata, **metadata}
            updated_cases[match_idx] = existing_case.model_copy(
                update={
                    "question": question,
                    "expected_answer": expected_answer,
                    "source_doc": proposal.source_file,
                    "source_revision": target_revision,
                    "required_keywords": required_keywords,
                    "forbidden_keywords": forbidden_keywords or existing_case.forbidden_keywords,
                    "expected_sources": expected_sources,
                    "tags": merged_tags,
                    "metadata": merged_meta,
                }
            )
            updated_ids.append(existing_case.id)
            continue

        if dec and dec.case_id:
            if dec.case_id in used_ids:
                raise ValueError(
                    f"Duplicate case_id {dec.case_id!r} for proposal {proposal.proposal_id!r}"
                )
            case_id = dec.case_id
        else:
            case_id = _next_case_id(proposal, used_ids, series_state)

        used_ids.add(case_id)
        updated_cases.append(
            TestCase(
                id=case_id,
                question=question,
                expected_answer=expected_answer,
                source_doc=proposal.source_file,
                source_revision=target_revision,
                required_keywords=required_keywords,
                forbidden_keywords=forbidden_keywords,
                expected_sources=expected_sources,
                tags=tags,
                metadata=metadata,
            )
        )
        added_ids.append(case_id)

    new_dataset = Dataset(
        name=dataset.name,
        version=target_version,
        source_revision=target_revision,
        description=dataset.description,
        cases=updated_cases,
    )
    return ApplyResult(
        dataset=new_dataset,
        added_case_ids=added_ids,
        updated_case_ids=updated_ids,
        skipped_proposal_ids=skipped_ids,
    )
