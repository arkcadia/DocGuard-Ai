"""LLM-powered candidate test proposal generator from Markdown documentation diffs."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any

from pydantic import ValidationError

from docguard.llm.base import LLMMessage, LLMProvider
from docguard.models.proposal import ProposalBatch, TestProposal
from docguard.proposals.doc_diff import DocDiff

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_MAX_DIFF_CHARS_PER_FILE = 4000
_VALID_CHANGE_TYPES = frozenset({"added", "modified", "deleted"})

_SYSTEM_PROMPT = (
    "You are a senior QA engineer generating regression test proposals from Markdown diff "
    "changes in product documentation.\n"
    "Respond ONLY with a valid JSON object containing a top-level \"proposals\" array.\n"
    "Each item in \"proposals\" MUST include:\n"
    "- \"proposal_id\": unique string identifier (e.g. \"prop-001\")\n"
    "- \"source_file\": relative path of the changed Markdown file\n"
    "- \"section\": Markdown heading name or null\n"
    "- \"change_type\": one of \"added\", \"modified\", or \"deleted\"\n"
    "- \"source_revision\": the target documentation revision identifier\n"
    "- \"question\": natural user question testing the documented behavior\n"
    "- \"expected_answer\": concise ground-truth answer matching the new documentation\n"
    "- \"required_keywords\": array of essential keywords or numbers\n"
    "- \"expected_sources\": array of source filenames (empty [] if deleted)\n"
    "- \"rationale\": brief explanation of why this test proposal matters\n"
    "- \"diff_excerpt\": compact +/- excerpt from the Markdown diff"
)


def _format_diffs_prompt(diffs: Sequence[DocDiff], source_revision: str) -> str:
    sections: list[str] = [
        f"Target source_revision: {source_revision}",
        "Generate candidate test proposals for the following Markdown diff entries:",
    ]
    for idx, diff in enumerate(diffs, start=1):
        diff_body = diff.diff_text or diff.diff_excerpt or "(empty diff)"
        if len(diff_body) > _MAX_DIFF_CHARS_PER_FILE:
            diff_body = diff_body[: _MAX_DIFF_CHARS_PER_FILE - 15].rstrip() + "\n... [truncated]"
        sections.append(
            "\n".join(
                [
                    f"### Diff {idx}: {diff.source_file}",
                    f"change_type: {diff.change_type}",
                    f"section: {diff.section or 'None'}",
                    f"diff_excerpt:\n{diff.diff_excerpt or '(none)'}",
                    f"unified_diff:\n{diff_body}",
                ]
            )
        )
    return "\n\n".join(sections)


def _is_proposal_payload(obj: Any) -> bool:
    """Return True if parsed JSON represents a proposal batch dict or list of dicts."""
    if isinstance(obj, dict):
        return isinstance(obj.get("proposals"), list)
    if isinstance(obj, list):
        return any(isinstance(item, dict) for item in obj)
    return False


def _extract_raw_proposal_items(raw_text: str) -> list[dict[str, Any]]:
    """Parse LLM output into a list of raw proposal dicts, tolerating fences and prose."""
    stripped = raw_text.strip()
    if not stripped:
        return []

    candidates: list[str] = [stripped]
    for match in _FENCED_BLOCK_RE.finditer(stripped):
        block = match.group(1).strip()
        if block:
            candidates.append(block)

    parsed: Any = None
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if _is_proposal_payload(obj):
            parsed = obj
            break

    if parsed is None:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(stripped):
            if ch not in "{[":
                continue
            try:
                obj, _ = decoder.raw_decode(stripped[idx:])
            except json.JSONDecodeError:
                continue
            if _is_proposal_payload(obj):
                parsed = obj
                break

    if isinstance(parsed, dict):
        items = parsed.get("proposals")
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
        return []
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    return []


def _match_diff(source_file: str, diffs: Sequence[DocDiff]) -> DocDiff | None:
    for diff in diffs:
        if diff.source_file == source_file:
            return diff
    name_matches = [
        diff
        for diff in diffs
        if PurePosixPath(diff.source_file).name == PurePosixPath(source_file).name
    ]
    if len(name_matches) == 1:
        return name_matches[0]
    if len(diffs) == 1:
        return diffs[0]
    return None


def _normalize_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for entry in value:
        if isinstance(entry, bool):
            continue
        if isinstance(entry, (str, int, float)):
            stripped = str(entry).strip()
            if stripped:
                items.append(stripped)
    return items


def _normalize_proposal_item(
    raw: dict[str, Any],
    *,
    index: int,
    diffs: Sequence[DocDiff],
    source_revision: str,
) -> TestProposal | None:
    raw_source = raw.get("source_file")
    if isinstance(raw_source, str) and raw_source.strip():
        source_file = raw_source.strip()
    elif diffs:
        source_file = diffs[0].source_file
    else:
        return None

    matched_diff = _match_diff(source_file, diffs)

    raw_id = raw.get("proposal_id")
    proposal_id = (
        raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else f"prop-{index:03d}"
    )

    raw_change_type = raw.get("change_type")
    if isinstance(raw_change_type, str) and raw_change_type in _VALID_CHANGE_TYPES:
        change_type = raw_change_type
    elif matched_diff is not None:
        change_type = matched_diff.change_type
    else:
        change_type = "modified"

    raw_section = raw.get("section")
    if isinstance(raw_section, str) and raw_section.strip():
        section: str | None = raw_section.strip()
    elif matched_diff is not None:
        section = matched_diff.section
    else:
        section = None

    raw_excerpt = raw.get("diff_excerpt")
    if isinstance(raw_excerpt, str) and raw_excerpt.strip():
        diff_excerpt = raw_excerpt
    elif matched_diff is not None:
        diff_excerpt = matched_diff.diff_excerpt
    else:
        diff_excerpt = ""

    raw_expected_sources = raw.get("expected_sources")
    if raw_expected_sources is None:
        expected_sources = [] if change_type == "deleted" else [source_file]
    else:
        expected_sources = _normalize_str_list(raw_expected_sources)

    required_keywords = _normalize_str_list(raw.get("required_keywords"))

    payload: dict[str, Any] = {
        "proposal_id": proposal_id,
        "source_file": source_file,
        "section": section,
        "change_type": change_type,
        "source_revision": source_revision,
        "question": raw.get("question"),
        "expected_answer": raw.get("expected_answer"),
        "required_keywords": required_keywords,
        "expected_sources": expected_sources,
        "rationale": raw.get("rationale"),
        "diff_excerpt": diff_excerpt,
    }
    try:
        return TestProposal.model_validate(payload)
    except ValidationError:
        return None


def generate_proposals(
    diffs: Sequence[DocDiff],
    llm: LLMProvider,
    *,
    source_revision: str = "head",
    model: str | None = None,
) -> ProposalBatch:
    """Generate a validated `ProposalBatch` from Markdown diffs in a single LLM call."""
    if not source_revision.strip():
        raise ValueError("source_revision must not be empty or whitespace-only")

    changed_files = list(dict.fromkeys(d.source_file for d in diffs))
    if not diffs:
        return ProposalBatch(
            source_revision=source_revision,
            changed_files=[],
            proposals=[],
        )

    messages = [
        LLMMessage(role="system", content=_SYSTEM_PROMPT),
        LLMMessage(role="user", content=_format_diffs_prompt(diffs, source_revision)),
    ]
    response = llm.generate(messages, model=model, temperature=0.0, json_mode=True)

    raw_items = _extract_raw_proposal_items(response.content)
    seen_ids: set[str] = set()
    proposals: list[TestProposal] = []
    for idx, item in enumerate(raw_items, start=1):
        normalized = _normalize_proposal_item(
            item,
            index=idx,
            diffs=diffs,
            source_revision=source_revision,
        )
        if normalized is not None:
            base_id = normalized.proposal_id
            unique_id = base_id
            if unique_id in seen_ids:
                suffix = 2
                while f"{base_id}-{suffix}" in seen_ids:
                    suffix += 1
                unique_id = f"{base_id}-{suffix}"
                normalized = normalized.model_copy(update={"proposal_id": unique_id})
            seen_ids.add(unique_id)
            proposals.append(normalized)

    return ProposalBatch(
        source_revision=source_revision,
        changed_files=changed_files,
        proposals=proposals,
    )
