"""Split retrieval accuracy and answer faithfulness/groundedness evaluator."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from docguard.connector.http_client import AssistantResponse
from docguard.models.dataset import TestCase
from docguard.models.report import RAGDiagnostics

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "your",
        "have",
        "are",
        "was",
        "were",
        "will",
        "can",
        "not",
        "but",
        "you",
        "all",
        "any",
        "per",
        "into",
        "than",
        "then",
        "when",
        "what",
        "which",
        "does",
        "each",
        "only",
        "also",
        "more",
        "most",
        "includes",
        "include",
        "plan",
        "docs",
        "file",
    }
)

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]{2,}")


def _normalize_source_name(src: str) -> str:
    cleaned = src.strip().replace("\\", "/").lower()
    if not cleaned:
        return ""
    return PurePosixPath(cleaned).name


def _extract_retrieved_sources(response: AssistantResponse) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(raw: object) -> None:
        if not isinstance(raw, str):
            return
        norm = _normalize_source_name(raw)
        if norm and norm not in seen:
            seen.add(norm)
            ordered.append(norm)

    for src in response.sources:
        _add(src)
    for chunk in response.retrieved_chunks:
        for key in ("source", "source_doc", "doc", "file", "filename"):
            if key in chunk:
                _add(chunk.get(key))
    return ordered


def _extract_chunks_text(response: AssistantResponse) -> str:
    parts: list[str] = []
    for chunk in response.retrieved_chunks:
        for key in ("text", "content", "chunk", "body"):
            val = chunk.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
                break
    return "\n".join(parts)


def evaluate_rag_diagnostics(case: TestCase, response: AssistantResponse) -> RAGDiagnostics:
    """Compute split retrieval recall/precision and answer faithfulness diagnostics."""
    expected_norm = [n for n in (_normalize_source_name(s) for s in case.expected_sources) if n]
    retrieved_norm = _extract_retrieved_sources(response)

    retrieval_recall: float | None = None
    retrieval_precision: float | None = None
    if expected_norm:
        expected_set = set(expected_norm)
        retrieved_set = set(retrieved_norm)
        hits = len(expected_set & retrieved_set)
        retrieval_recall = hits / len(expected_set)
        retrieval_precision = (hits / len(retrieved_set)) if retrieved_set else 0.0

    chunks_text = _extract_chunks_text(response)
    answer_text = response.answer.strip()
    if not chunks_text or not answer_text or response.error is not None:
        return RAGDiagnostics(
            retrieval_recall=retrieval_recall,
            retrieval_precision=retrieval_precision,
            faithfulness_score=None,
            unsupported_claims=[],
        )

    chunks_lower = chunks_text.lower()
    chunk_numbers = set(_NUMBER_RE.findall(chunks_lower))
    answer_numbers = _NUMBER_RE.findall(answer_text.lower())
    unsupported: list[str] = []
    seen_unsupported: set[str] = set()
    for num in answer_numbers:
        if num not in chunk_numbers and num not in seen_unsupported:
            seen_unsupported.add(num)
            unsupported.append(f"Unsupported numeric claim '{num}' not found in retrieved context")

    chunk_tokens = {tok for tok in _WORD_RE.findall(chunks_lower) if tok not in _STOPWORDS}
    answer_tokens = [tok for tok in _WORD_RE.findall(answer_text.lower()) if tok not in _STOPWORDS]
    unique_answer_tokens = set(answer_tokens)

    if unique_answer_tokens:
        lexical_grounding = len(unique_answer_tokens & chunk_tokens) / len(unique_answer_tokens)
    else:
        lexical_grounding = 1.0

    if answer_numbers:
        supported_nums = sum(1 for n in answer_numbers if n in chunk_numbers)
        numeric_grounding = supported_nums / len(answer_numbers)
        faithfulness = 0.55 * lexical_grounding + 0.45 * numeric_grounding
        if unsupported:
            faithfulness = min(faithfulness, max(0.0, 0.5 - 0.15 * (len(unsupported) - 1)))
    else:
        faithfulness = lexical_grounding

    faithfulness = max(0.0, min(1.0, round(faithfulness, 4)))
    return RAGDiagnostics(
        retrieval_recall=round(retrieval_recall, 4) if retrieval_recall is not None else None,
        retrieval_precision=(
            round(retrieval_precision, 4) if retrieval_precision is not None else None
        ),
        faithfulness_score=faithfulness,
        unsupported_claims=unsupported,
    )
