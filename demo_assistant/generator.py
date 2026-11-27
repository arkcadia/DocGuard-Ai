"""Answer synthesis (template and Ollama) and fault injection for demo_assistant."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from demo_assistant.retriever import RetrievedChunk

VALID_DOCS_VERSIONS: frozenset[str] = frozenset({"v1", "v2"})
VALID_GENERATOR_MODES: frozenset[str] = frozenset({"template", "ollama"})
VALID_FAULT_MODES: frozenset[str] = frozenset(
    {
        "none",
        "stale_pricing",
        "wrong_fact",
        "missing_citation",
        "empty_answer",
        "high_latency",
        "http_500",
    }
)


class GeneratorError(RuntimeError):
    """Raised when the configured answer generator fails (e.g., Ollama unreachable)."""


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Generated answer text paired with deduplicated cited documentation filenames."""

    answer: str
    sources: list[str]


def _deduplicate_sources(chunks: Sequence[RetrievedChunk]) -> list[str]:
    if not chunks:
        return []
    top_score = chunks[0].score
    seen: set[str] = set()
    sources: list[str] = []
    for idx, chunk in enumerate(chunks):
        if idx > 0 and chunk.score < top_score * 0.6:
            continue
        if chunk.source_file not in seen:
            seen.add(chunk.source_file)
            sources.append(chunk.source_file)
    return sources


def generate_template_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
) -> GenerationResult:
    """Synthesize a deterministic answer directly from retrieved Markdown chunks."""
    _ = question
    if not chunks:
        return GenerationResult(
            answer=(
                "I could not find relevant information in the available documentation "
                "to answer your question."
            ),
            sources=[],
        )

    top = chunks[0]
    sources = _deduplicate_sources(chunks)
    answer = f"{top.heading} ({top.source_file}): {top.content}"
    return GenerationResult(answer=answer, sources=sources)


def _reject_non_standard_json_constant(constant: str) -> Any:
    """Reject non-RFC-8259 JSON constants such as NaN and Infinity."""
    raise ValueError(f"Non-standard JSON constant {constant!r} is not allowed")


def generate_ollama_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    base_url: str | None = None,
    model: str | None = None,
    timeout: float = 30.0,
) -> GenerationResult:
    """Generate an answer using a local Ollama `/api/chat` endpoint."""
    resolved_base_url = (
        (base_url.strip() if base_url is not None else "")
        or os.environ.get("OLLAMA_BASE_URL", "").strip()
        or "http://localhost:11434"
    ).rstrip("/")

    try:
        parsed = urlparse(resolved_base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise GeneratorError(
            f"Invalid Ollama base URL {resolved_base_url!r}: {exc}"
        ) from exc

    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not hostname:
        raise GeneratorError(f"Invalid Ollama base URL {resolved_base_url!r}")
    if port == 0:
        raise GeneratorError(
            f"Invalid Ollama base URL {resolved_base_url!r}: port 0 is not allowed"
        )

    try:
        httpx.URL(resolved_base_url)
        httpx.URL(f"{resolved_base_url}/api/chat")
    except httpx.InvalidURL as exc:
        raise GeneratorError(
            f"Invalid Ollama base URL {resolved_base_url!r}: {exc}"
        ) from exc

    resolved_model = (
        (model.strip() if model is not None else "")
        or os.environ.get("DOCGUARD_OLLAMA_MODEL", "").strip()
        or "qwen2.5:7b"
    )

    if chunks:
        context_parts = [
            f"[{c.source_file} — {c.heading}]\n{c.content}" for c in chunks
        ]
        context_block = "\n\n".join(context_parts)
    else:
        context_block = "No matching documentation sections were retrieved."

    messages = [
        {
            "role": "system",
            "content": (
                "You are the CloudPulse documentation assistant. Answer the question "
                "concisely using only the provided documentation excerpts."
            ),
        },
        {
            "role": "user",
            "content": f"Documentation:\n{context_block}\n\nQuestion: {question}",
        },
    ]

    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            response = client.post(
                f"{resolved_base_url}/api/chat",
                json={
                    "model": resolved_model,
                    "messages": messages,
                    "stream": False,
                },
            )
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise GeneratorError(
            f"Ollama request failed against {resolved_base_url}: {exc}"
        ) from exc

    if response.status_code != 200:
        raise GeneratorError(
            f"Ollama returned HTTP {response.status_code}: {response.text}"
        )

    try:
        payload = json.loads(
            response.text,
            parse_constant=_reject_non_standard_json_constant,
        )
    except (ValueError, UnicodeDecodeError) as exc:
        raise GeneratorError(f"Ollama returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise GeneratorError("Ollama response JSON must be an object")

    message = payload.get("message")
    if not isinstance(message, dict):
        raise GeneratorError("Ollama response missing 'message' object")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise GeneratorError("Ollama response missing non-empty 'message.content'")

    return GenerationResult(
        answer=content.strip(),
        sources=_deduplicate_sources(chunks),
    )


def _is_free_pricing_query(
    question: str,
    chunks: Sequence[RetrievedChunk],
) -> bool:
    q_lower = question.lower()
    if chunks:
        top = chunks[0]
        if top.source_file != "pricing.md":
            return False
        return "free" in top.heading.lower()
    return "free" in q_lower and any(
        term in q_lower
        for term in ("request", "daily", "limit", "quota", "plan", "pricing")
    )


def generate_answer(
    *,
    question: str,
    chunks: Sequence[RetrievedChunk],
    generator_mode: str = "template",
    fault_mode: str = "none",
) -> GenerationResult:
    """Run grounded answer generation and apply explicit fault-injection modes."""
    if fault_mode == "wrong_fact":
        return GenerationResult(
            answer=(
                "Notice: CloudPulse has discontinued all subscription tiers, bearer "
                "tokens, rate limits, webhook callbacks, and uptime SLAs; endpoints "
                "are currently offline with zero quota."
            ),
            sources=_deduplicate_sources(chunks),
        )

    if fault_mode == "stale_pricing" and _is_free_pricing_query(question, chunks):
        return GenerationResult(
            answer=(
                "Free Plan (pricing.md): The CloudPulse Free plan costs $0 per month "
                "and includes a limit of 100 daily API requests, 1 project, and "
                "community forum support."
            ),
            sources=["pricing.md"],
        )

    if fault_mode == "empty_answer":
        return GenerationResult(answer="", sources=_deduplicate_sources(chunks))

    if generator_mode == "template":
        base_result = generate_template_answer(question, chunks)
    elif generator_mode == "ollama":
        base_result = generate_ollama_answer(question, chunks)
    else:
        raise ValueError(f"Unsupported generator_mode: {generator_mode!r}")

    if fault_mode == "missing_citation":
        return GenerationResult(answer=base_result.answer, sources=[])

    return base_result
