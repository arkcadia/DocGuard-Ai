"""Markdown diff parsing and test proposal generation."""

from docguard.proposals.doc_diff import DocDiff, diff_directories, diff_git_refs
from docguard.proposals.generator import generate_proposals

__all__ = [
    "DocDiff",
    "diff_directories",
    "diff_git_refs",
    "generate_proposals",
]
