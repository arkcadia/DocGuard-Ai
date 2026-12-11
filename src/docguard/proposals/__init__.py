"""Markdown diff parsing, proposal generation, and dataset application."""

from docguard.proposals.applier import ApplyDecision, ApplyResult, apply_proposals
from docguard.proposals.doc_diff import DocDiff, diff_directories, diff_git_refs
from docguard.proposals.generator import generate_proposals

__all__ = [
    "ApplyDecision",
    "ApplyResult",
    "DocDiff",
    "apply_proposals",
    "diff_directories",
    "diff_git_refs",
    "generate_proposals",
]
