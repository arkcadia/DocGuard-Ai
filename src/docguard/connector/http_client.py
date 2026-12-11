"""Safe HTTP client for querying RAG assistant endpoints."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from types import TracebackType
from typing import Any, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from docguard.config import AdapterConfig, extract_dot_path
from docguard.connector.security import SSRFError, validate_assistant_url


class AssistantResponse(BaseModel):
    """Structured response returned by SafeAssistantClient.ask()."""

    model_config = ConfigDict(allow_inf_nan=False)

    answer: str = ""
    sources: list[str] = Field(default_factory=list)
    docs_version: str = ""
    source_revision: str = ""
    fault_mode: str = "none"
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    http_status: int | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


def _reject_non_standard_json_constant(constant: str) -> Any:
    """Reject non-RFC-8259 JSON constants such as NaN and Infinity."""
    raise ValueError(f"Non-standard JSON constant {constant!r} is not allowed")


def _parse_strict_json(response: httpx.Response) -> Any:
    """Parse response body as strict RFC 8259 JSON without NaN/Infinity."""
    return json.loads(
        response.text,
        parse_constant=_reject_non_standard_json_constant,
    )


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a concise diagnostic message from an HTTP error response."""
    try:
        payload = _parse_strict_json(response)
    except (ValueError, UnicodeDecodeError):
        payload = None

    if isinstance(payload, dict):
        for key in ("detail", "error", "message"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:300]

    text = response.text.strip()
    return text[:300] if text else ""


class SafeAssistantClient:
    """HTTP client enforcing SSRF validation, redirect blocking, and clean error capture."""

    def __init__(
        self,
        base_url: str,
        *,
        allow_localhost: bool = False,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        resolve_dns: bool = True,
        adapter: AdapterConfig | None = None,
    ) -> None:
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")

        validated = validate_assistant_url(
            base_url,
            allow_localhost=allow_localhost,
            resolve_dns=resolve_dns,
        )
        self.base_url: str = validated.rstrip("/")
        self.allow_localhost: bool = allow_localhost
        self.timeout: float = float(timeout)
        self.resolve_dns: bool = resolve_dns
        self.adapter: AdapterConfig = adapter if adapter is not None else AdapterConfig()
        self._has_custom_transport: bool = transport is not None
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    def _revalidate_before_request(self) -> None:
        """Re-check DNS resolution before live requests to catch mid-session rebinding."""
        if self.resolve_dns and not self._has_custom_transport:
            validate_assistant_url(
                self.base_url,
                allow_localhost=self.allow_localhost,
                resolve_dns=True,
            )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        """Query GET /health and return the parsed JSON object."""
        self._revalidate_before_request()
        response = self._client.get("/health")
        if 300 <= response.status_code < 400:
            location = response.headers.get("location", "")
            raise SSRFError(
                f"Redirect blocked by SSRF policy (HTTP {response.status_code} -> {location!r})"
            )
        response.raise_for_status()
        data = _parse_strict_json(response)
        if not isinstance(data, dict):
            raise ValueError(
                f"Health endpoint returned {type(data).__name__}, expected JSON object"
            )
        return dict(data)

    def ask(
        self,
        question: str,
        *,
        fault_mode: str | None = None,
        docs_version: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> AssistantResponse:
        """Query the configured assistant endpoint and return a structured AssistantResponse."""
        self._revalidate_before_request()

        body = self.adapter.build_request_body(
            question,
            fault_mode=fault_mode,
            docs_version=docs_version,
        )
        merged_headers = self.adapter.build_request_headers(extra_headers=headers)
        request_headers = merged_headers or None

        start = time.perf_counter()
        try:
            response = self._client.post(
                self.adapter.endpoint,
                json=body,
                headers=request_headers,
            )
        except httpx.HTTPError as exc:
            latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return AssistantResponse(
                http_status=None,
                latency_ms=latency_ms,
                error=f"{type(exc).__name__}: {exc}",
            )

        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)

        if 300 <= response.status_code < 400:
            location = response.headers.get("location", "")
            return AssistantResponse(
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=(
                    f"Redirect blocked by SSRF policy (HTTP {response.status_code} -> {location!r})"
                ),
            )

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            error_msg = (
                f"HTTP {response.status_code}: {detail}"
                if detail
                else f"HTTP {response.status_code}"
            )
            return AssistantResponse(
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=error_msg,
            )

        try:
            payload = _parse_strict_json(response)
        except (ValueError, UnicodeDecodeError) as exc:
            return AssistantResponse(
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=f"Invalid JSON response: {exc}",
            )

        if not isinstance(payload, dict):
            return AssistantResponse(
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=f"Expected JSON object from assistant, got {type(payload).__name__}",
            )

        try:
            answer = extract_dot_path(payload, self.adapter.answer_path)
        except (KeyError, IndexError, TypeError, ValueError):
            answer = None
        if not isinstance(answer, str):
            return AssistantResponse(
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=(
                    f"Assistant JSON response missing string '{self.adapter.answer_path}' field"
                ),
                raw=self._safe_raw(payload),
            )

        raw_sources: Any = []
        if self.adapter.sources_path:
            try:
                raw_sources = extract_dot_path(payload, self.adapter.sources_path)
            except (KeyError, IndexError, TypeError, ValueError):
                raw_sources = []
        if raw_sources is None:
            sources: list[str] = []
        elif isinstance(raw_sources, list) and all(isinstance(s, str) for s in raw_sources):
            sources = list(raw_sources)
        else:
            return AssistantResponse(
                answer=answer,
                http_status=response.status_code,
                latency_ms=latency_ms,
                error="Invalid 'sources' field in assistant JSON response",
                raw=self._safe_raw(payload),
            )

        raw_chunks: Any = []
        if self.adapter.chunks_path:
            try:
                raw_chunks = extract_dot_path(payload, self.adapter.chunks_path)
            except (KeyError, IndexError, TypeError, ValueError):
                raw_chunks = []
        if raw_chunks is None:
            retrieved_chunks: list[dict[str, Any]] = []
        elif isinstance(raw_chunks, list) and all(isinstance(c, dict) for c in raw_chunks):
            retrieved_chunks = list(raw_chunks)
        else:
            return AssistantResponse(
                answer=answer,
                sources=sources,
                http_status=response.status_code,
                latency_ms=latency_ms,
                error="Invalid 'retrieved_chunks' field in assistant JSON response",
                raw=self._safe_raw(payload),
            )

        docs_ver = payload.get("docs_version", "")
        source_rev = payload.get("source_revision", "")
        fault = payload.get("fault_mode", "none")

        try:
            return AssistantResponse(
                answer=answer,
                sources=sources,
                docs_version=str(docs_ver) if docs_ver is not None else "",
                source_revision=str(source_rev) if source_rev is not None else "",
                fault_mode=str(fault) if fault is not None else "none",
                retrieved_chunks=retrieved_chunks,
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=None,
                raw=payload,
            )
        except ValidationError as exc:
            return AssistantResponse(
                answer=answer,
                sources=sources,
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=f"Response validation error: {exc}",
            )

    @staticmethod
    def _safe_raw(payload: dict[str, Any]) -> dict[str, Any]:
        """Return payload if valid for Pydantic allow_inf_nan=False, else empty dict."""
        try:
            AssistantResponse(raw=payload)
        except ValidationError:
            return {}
        return payload
