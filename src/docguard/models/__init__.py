"""Core Pydantic data models for DocGuard AI."""

from docguard.models.dataset import Dataset, TestCase
from docguard.models.proposal import ProposalBatch, TestProposal
from docguard.models.report import (
    AssertionCheck,
    CaseDiff,
    CaseResult,
    CaseVerdict,
    DeterministicResult,
    DiffReport,
    RunReport,
    SemanticResult,
    TechnicalMetrics,
)

__all__ = [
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
]
