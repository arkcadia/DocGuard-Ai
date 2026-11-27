"""FastAPI HTTP server for the CloudPulse demo RAG assistant."""

from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from demo_assistant.generator import (
    VALID_DOCS_VERSIONS,
    VALID_FAULT_MODES,
    VALID_GENERATOR_MODES,
    GeneratorError,
    generate_answer,
)
from demo_assistant.retriever import MarkdownRetriever


class AskRequest(BaseModel):
    """Request payload for `POST /ask`."""

    question: str = Field(min_length=1)
    fault_mode: str | None = None
    docs_version: str | None = None

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty or whitespace-only")
        return value

    @field_validator("fault_mode")
    @classmethod
    def _validate_fault_mode(cls, value: str | None) -> str | None:
        if value is not None and value not in VALID_FAULT_MODES:
            allowed = ", ".join(sorted(VALID_FAULT_MODES))
            raise ValueError(f"Unknown fault_mode {value!r}; expected one of: {allowed}")
        return value

    @field_validator("docs_version")
    @classmethod
    def _validate_docs_version(cls, value: str | None) -> str | None:
        if value is not None and value not in VALID_DOCS_VERSIONS:
            allowed = ", ".join(sorted(VALID_DOCS_VERSIONS))
            raise ValueError(f"Unknown docs_version {value!r}; expected one of: {allowed}")
        return value


class AskResponse(BaseModel):
    """Response payload for `POST /ask`."""

    answer: str
    sources: list[str]
    docs_version: str
    source_revision: str
    fault_mode: str
    retrieved_chunks: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Response payload for `GET /health`."""

    status: str
    docs_version: str
    source_revision: str
    generator_mode: str
    fault_mode: str


def _resolve_latency_delay_s(latency_delay_s: float | None) -> float:
    if latency_delay_s is not None:
        if isinstance(latency_delay_s, bool) or not isinstance(latency_delay_s, (int, float)):
            raise ValueError(
                f"latency_delay_s must be a non-negative finite number, got {latency_delay_s!r}"
            )
        resolved = float(latency_delay_s)
    else:
        raw_ms = os.environ.get("DEMO_ASSISTANT_LATENCY_MS", "200").strip()
        resolved = float(raw_ms) / 1000.0
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(
            f"latency_delay_s must be a non-negative finite number, got {resolved}"
        )
    return resolved


def create_app(
    docs_version: str | None = None,
    generator_mode: str | None = None,
    fault_mode: str | None = None,
    docs_root: Path | str | None = None,
    latency_delay_s: float | None = None,
) -> FastAPI:
    """Create and configure the CloudPulse demo RAG assistant FastAPI app."""
    resolved_docs_version = (
        docs_version
        if docs_version is not None
        else os.environ.get("DEMO_ASSISTANT_DOCS_VERSION", "v1")
    )
    resolved_generator_mode = (
        generator_mode
        if generator_mode is not None
        else os.environ.get("DEMO_ASSISTANT_GENERATOR_MODE", "template")
    )
    resolved_fault_mode = (
        fault_mode
        if fault_mode is not None
        else os.environ.get("DEMO_ASSISTANT_FAULT_MODE", "none")
    )
    resolved_docs_root = (
        Path(docs_root)
        if docs_root is not None
        else Path(__file__).resolve().parent / "docs"
    )
    resolved_latency_s = _resolve_latency_delay_s(latency_delay_s)

    if resolved_docs_version not in VALID_DOCS_VERSIONS:
        raise ValueError(f"Invalid docs_version: {resolved_docs_version!r}")
    if resolved_generator_mode not in VALID_GENERATOR_MODES:
        raise ValueError(f"Invalid generator_mode: {resolved_generator_mode!r}")
    if resolved_fault_mode not in VALID_FAULT_MODES:
        raise ValueError(f"Invalid fault_mode: {resolved_fault_mode!r}")

    retrievers: dict[str, MarkdownRetriever] = {
        version: MarkdownRetriever(resolved_docs_root / version)
        for version in sorted(VALID_DOCS_VERSIONS)
    }

    fastapi_app = FastAPI(
        title="CloudPulse Demo Assistant",
        version="0.1.0",
        description="Local RAG documentation assistant for DocGuard AI.",
    )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            docs_version=resolved_docs_version,
            source_revision=resolved_docs_version,
            generator_mode=resolved_generator_mode,
            fault_mode=resolved_fault_mode,
        )

    @fastapi_app.post("/ask", response_model=AskResponse)
    async def ask(
        request: AskRequest,
        x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
    ) -> AskResponse:
        if x_fault_mode is not None and x_fault_mode not in VALID_FAULT_MODES:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown X-Fault-Mode header value: {x_fault_mode!r}",
            )

        effective_fault = request.fault_mode or x_fault_mode or resolved_fault_mode
        effective_version = request.docs_version or resolved_docs_version

        if effective_fault == "http_500":
            raise HTTPException(status_code=500, detail="Injected fault: http_500")

        if effective_fault == "high_latency" and resolved_latency_s > 0.0:
            await asyncio.sleep(resolved_latency_s)

        retriever = retrievers[effective_version]
        chunks = retriever.retrieve(request.question, top_k=3)

        try:
            if resolved_generator_mode == "ollama":
                result = await asyncio.to_thread(
                    generate_answer,
                    question=request.question,
                    chunks=chunks,
                    generator_mode=resolved_generator_mode,
                    fault_mode=effective_fault,
                )
            else:
                result = generate_answer(
                    question=request.question,
                    chunks=chunks,
                    generator_mode=resolved_generator_mode,
                    fault_mode=effective_fault,
                )
        except GeneratorError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return AskResponse(
            answer=result.answer,
            sources=result.sources,
            docs_version=effective_version,
            source_revision=effective_version,
            fault_mode=effective_fault,
            retrieved_chunks=[chunk.to_dict() for chunk in chunks],
        )

    return fastapi_app


app = create_app()
