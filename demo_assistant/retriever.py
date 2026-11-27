"""Deterministic Markdown section chunker and Okapi BM25 retriever."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "per",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
        "your",
    }
)


def _normalize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("ily"):
        return f"{token[:-3]}y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Tokenize and normalize text for deterministic lexical BM25 retrieval."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        norm = _normalize_token(raw)
        if norm and norm not in _STOPWORDS:
            tokens.append(norm)
    return tokens


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A ranked Markdown documentation section returned by the retriever."""

    source_file: str
    heading: str
    content: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk to a JSON-friendly dictionary."""
        return {
            "source_file": self.source_file,
            "heading": self.heading,
            "content": self.content,
            "score": round(self.score, 6),
        }


@dataclass(frozen=True, slots=True)
class _IndexedChunk:
    source_file: str
    heading: str
    content: str
    chunk_index: int
    term_freqs: Counter[str]
    length: int
    heading_terms: frozenset[str]


def _chunk_markdown_file(path: Path) -> list[tuple[str, str]]:
    """Split a Markdown file into `(heading, body)` sections by `#`/`##`/`###`."""
    raw_text = path.read_text(encoding="utf-8")
    doc_title = path.stem.replace("_", " ").title()
    current_heading = doc_title
    body_lines: list[str] = []
    sections: list[tuple[str, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in raw_text.splitlines():
        if in_fence:
            body_lines.append(line)
            stripped = line.lstrip(" ")
            if len(line) - len(stripped) <= 3:
                rest = stripped.rstrip(" \t")
                if len(rest) >= fence_len and set(rest) == {fence_char}:
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            fence_seq, info = fence_match.groups()
            if fence_seq[0] == "~" or "`" not in info:
                in_fence = True
                fence_char = fence_seq[0]
                fence_len = len(fence_seq)
                body_lines.append(line)
                continue

        match = _HEADING_RE.match(line)
        if match:
            hashes, heading_text = match.groups()
            body = "\n".join(body_lines).strip()
            if body:
                sections.append((current_heading, body))
            body_lines = []
            if len(hashes) == 1:
                doc_title = heading_text.strip()
                current_heading = doc_title
            else:
                current_heading = heading_text.strip()
        else:
            body_lines.append(line)

    trailing_body = "\n".join(body_lines).strip()
    if trailing_body:
        sections.append((current_heading, trailing_body))

    return sections


class MarkdownRetriever:
    """Deterministic lexical Okapi BM25 retriever over Markdown files in a directory."""

    def __init__(
        self,
        docs_dir: Path | str,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.k1 = k1
        self.b = b
        self._chunks: list[_IndexedChunk] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0
        self._build_index()

    def _build_index(self) -> None:
        if not self.docs_dir.is_dir():
            return

        md_files = sorted(
            (
                p
                for p in self.docs_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".md"
            ),
            key=lambda p: p.name,
        )
        indexed: list[_IndexedChunk] = []
        df: Counter[str] = Counter()

        for path in md_files:
            try:
                sections = _chunk_markdown_file(path)
            except UnicodeDecodeError:
                continue
            stem_tokens = tokenize(path.stem.replace("_", " "))
            for idx, (heading, content) in enumerate(sections):
                heading_tokens = tokenize(heading)
                body_tokens = tokenize(content)
                combined_tokens = body_tokens + (heading_tokens * 2) + (stem_tokens * 2)
                if not combined_tokens:
                    continue
                term_freqs = Counter(combined_tokens)
                for term in term_freqs:
                    df[term] += 1
                indexed.append(
                    _IndexedChunk(
                        source_file=path.name,
                        heading=heading,
                        content=content,
                        chunk_index=idx,
                        term_freqs=term_freqs,
                        length=len(combined_tokens),
                        heading_terms=frozenset(heading_tokens),
                    )
                )

        if not indexed:
            return

        total_docs = len(indexed)
        self._chunks = indexed
        self._avgdl = sum(c.length for c in indexed) / total_docs
        self._idf = {
            term: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve(self, query: str, *, top_k: int = 3) -> list[RetrievedChunk]:
        """Return top-k deterministically ranked chunks, or `[]` if no lexical overlap."""
        if top_k <= 0 or not self._chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        unique_query_terms = list(dict.fromkeys(query_tokens))
        scored: list[tuple[float, str, int, RetrievedChunk]] = []

        for chunk in self._chunks:
            bm25_score = 0.0
            matched_terms = 0
            heading_hits = 0
            for term in unique_query_terms:
                tf = chunk.term_freqs.get(term, 0)
                if tf <= 0:
                    continue
                matched_terms += 1
                if term in chunk.heading_terms:
                    heading_hits += 1
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * (chunk.length / self._avgdl)
                )
                bm25_score += idf * ((tf * (self.k1 + 1.0)) / denom)

            if matched_terms == 0 or bm25_score <= 0.0:
                continue

            coverage_bonus = 1.0 + (0.15 * (matched_terms / len(unique_query_terms)))
            heading_bonus = 1.0 + (0.10 * heading_hits)
            final_score = bm25_score * coverage_bonus * heading_bonus
            scored.append(
                (
                    -final_score,
                    chunk.source_file,
                    chunk.chunk_index,
                    RetrievedChunk(
                        source_file=chunk.source_file,
                        heading=chunk.heading,
                        content=chunk.content,
                        score=final_score,
                    ),
                )
            )

        if not scored:
            return []

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in scored[:top_k]]
