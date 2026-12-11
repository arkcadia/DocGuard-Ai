"""Unit tests for applying reviewed TestProposals onto versioned Datasets."""

from __future__ import annotations

import pytest

from docguard.models.dataset import Dataset, TestCase
from docguard.models.proposal import ProposalBatch, TestProposal
from docguard.proposals.applier import ApplyDecision, apply_proposals


def _sample_dataset() -> Dataset:
    return Dataset(
        name="cloudpulse",
        version="1.0",
        source_revision="v1",
        description="CloudPulse v1 suite",
        cases=[
            TestCase(
                id="cp-01",
                question="How many daily API requests are included in Free?",
                expected_answer="100 daily API requests.",
                source_doc="pricing.md",
                source_revision="v1",
                required_keywords=["100"],
                expected_sources=["pricing.md"],
            ),
            TestCase(
                id="cp-02",
                question="How many webhook retry attempts?",
                expected_answer="3 retry attempts.",
                source_doc="webhooks.md",
                source_revision="v1",
                required_keywords=["3"],
                expected_sources=["webhooks.md"],
            ),
        ],
    )


def _sample_batch() -> ProposalBatch:
    return ProposalBatch(
        source_revision="v2",
        changed_files=["pricing.md", "legacy.md"],
        proposals=[
            TestProposal(
                proposal_id="prop-pricing-001",
                source_file="pricing.md",
                section="Free Plan",
                change_type="modified",
                source_revision="v2",
                question="What is the updated Free plan daily request quota?",
                expected_answer="The Free plan includes 500 daily API requests.",
                required_keywords=["500", "Free"],
                expected_sources=["pricing.md"],
                rationale="Quota increased from 100 to 500.",
            ),
            TestProposal(
                proposal_id="prop-legacy-002",
                source_file="legacy.md",
                section="Deprecated",
                change_type="deleted",
                source_revision="v2",
                question="Is the legacy XML API still supported?",
                expected_answer="No, legacy XML endpoints were removed in v2.",
                required_keywords=["removed"],
                expected_sources=["legacy.md"],
                rationale="Removed legacy.md documentation.",
            ),
        ],
    )


def test_apply_proposals_approves_all_by_default_and_does_not_mutate_input() -> None:
    ds = _sample_dataset()
    orig_snapshot = ds.model_dump()
    batch = _sample_batch()

    res = apply_proposals(ds, batch, new_version="2.0")

    assert ds.model_dump() == orig_snapshot
    assert res.dataset.version == "2.0"
    assert res.dataset.source_revision == "v2"
    assert res.added_case_ids == ["cp-03", "cp-04"]
    assert res.updated_case_ids == []
    assert res.skipped_proposal_ids == []
    assert len(res.dataset.cases) == 4
    deleted_case = res.dataset.cases[-1]
    assert "doc_deleted" in deleted_case.tags
    assert deleted_case.metadata["change_type"] == "deleted"


def test_apply_proposals_selective_decisions_and_overrides() -> None:
    ds = _sample_dataset()
    batch = _sample_batch()

    res = apply_proposals(
        ds,
        batch,
        decisions=[
            ApplyDecision(
                proposal_id="prop-pricing-001",
                action="approve",
                case_id="cp-custom-99",
                question="How many daily requests on Free?",
                expected_answer="500 daily API requests.",
                required_keywords=["500"],
                forbidden_keywords=["100"],
                tags=["pricing", "quota"],
            ),
            ApplyDecision(proposal_id="prop-legacy-002", action="reject"),
        ],
        new_source_revision="v2.1",
    )

    assert res.added_case_ids == ["cp-custom-99"]
    assert res.skipped_proposal_ids == ["prop-legacy-002"]
    assert res.dataset.source_revision == "v2.1"
    added = next(c for c in res.dataset.cases if c.id == "cp-custom-99")
    assert added.question == "How many daily requests on Free?"
    assert added.forbidden_keywords == ["100"]
    assert added.tags == ["pricing", "quota"]


def test_apply_proposals_update_existing_matching_doc() -> None:
    ds = _sample_dataset()
    batch = ProposalBatch(
        source_revision="v2",
        changed_files=["pricing.md"],
        proposals=[
            TestProposal(
                proposal_id="prop-1",
                source_file="pricing.md",
                change_type="modified",
                source_revision="v2",
                question="How many daily API requests are included in Free?",
                expected_answer="500 daily API requests.",
                required_keywords=["500"],
                expected_sources=["pricing.md"],
                rationale="Updated Free plan quota.",
            )
        ],
    )

    res = apply_proposals(ds, batch, update_existing_matching_doc=True)
    assert res.added_case_ids == []
    assert res.updated_case_ids == ["cp-01"]
    assert len(res.dataset.cases) == 2
    updated = res.dataset.cases[0]
    assert updated.expected_answer == "500 daily API requests."
    assert updated.source_revision == "v2"


def test_apply_proposals_rejects_unknown_id_and_duplicate_case_id() -> None:
    ds = _sample_dataset()
    batch = _sample_batch()

    with pytest.raises(ValueError, match="Unknown proposal_id"):
        apply_proposals(
            ds,
            batch,
            decisions=[ApplyDecision(proposal_id="missing-id", action="approve")],
        )

    with pytest.raises(ValueError, match="Duplicate case_id"):
        apply_proposals(
            ds,
            batch,
            decisions=[
                ApplyDecision(
                    proposal_id="prop-pricing-001",
                    action="approve",
                    case_id="cp-01",
                )
            ],
        )
