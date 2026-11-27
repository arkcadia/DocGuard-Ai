"""Safe HTTP client for querying RAG assistant endpoints."""

from __future__ import annotations

import json
import math
import socket
import time
import weakref
from collections.abc import Iterable, Mapping
from types import TracebackType
from typing import Any, Self

import httpcore
import httpx
from httpcore._backends.base import SOCKET_OPTION
from httpcore._backends.sync import SyncStream
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from docguard.connector.security import (
    SSRFError,
    resolve_and_validate_host,
    validate_assistant_url,
)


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


class _SSRFSafeSyncBackend(httpcore.SyncBackend):
    """Sync network backend performing single-lookup SSRF validation and IP pinning."""

    def __init__(self, *, allow_localhost: bool, resolve_dns: bool) -> None:
        super().__init__()
        self._allow_localhost = allow_localhost
        self._resolve_dns = resolve_dns

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[SOCKET_OPTION] | None = None,
    ) -> httpcore.NetworkStream:
        if not self._resolve_dns:
            return super().connect_tcp(
                host,
                port,
                timeout=timeout,
                local_address=local_address,
                socket_options=socket_options,
            )

        resolved_targets = resolve_and_validate_host(
            host,
            port,
            allow_localhost=self._allow_localhost,
        )

        last_exc: OSError | None = None
        for af, socktype, proto, sockaddr in resolved_targets:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(af, socktype, proto)
                if timeout is not None:
                    sock.settimeout(timeout)
                if local_address is not None:
                    sock.bind((local_address, 0))
                sock.connect(sockaddr)
                if socket_options is not None:
                    for option in socket_options:
                        sock.setsockopt(*option)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return SyncStream(sock)
            except OSError as exc:
                if sock is not None:
                    sock.close()
                last_exc = exc

        if isinstance(last_exc, socket.timeout):
            raise httpcore.ConnectTimeout(str(last_exc)) from last_exc
        if last_exc is not None:
            raise httpcore.ConnectError(str(last_exc)) from last_exc
        raise httpcore.ConnectError(f"Failed to connect to {host}:{port}")


class _SSRFSafeHTTPTransport(httpx.HTTPTransport):
    """HTTPTransport that pins TCP connections to DNS-validated IP addresses."""

    def __init__(
        self,
        *,
        allow_localhost: bool,
        resolve_dns: bool,
    ) -> None:
        super().__init__(
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        assert isinstance(self._pool, httpcore.ConnectionPool)
        self._pool._network_backend = _SSRFSafeSyncBackend(
            allow_localhost=allow_localhost,
            resolve_dns=resolve_dns,
        )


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
        self._uses_custom_transport: bool = transport is not None
        effective_transport: httpx.BaseTransport = (
            transport
            if transport is not None
            else _SSRFSafeHTTPTransport(
                allow_localhost=allow_localhost,
                resolve_dns=resolve_dns,
            )
        )
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=effective_transport,
            follow_redirects=False,
            trust_env=False,
        )
        self._finalizer = weakref.finalize(self, self._client.close)

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._finalizer()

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
        """Query POST /ask and return a structured AssistantResponse."""
        body: dict[str, Any] = {"question": question}
        if fault_mode is not None:
            body["fault_mode"] = fault_mode
        if docs_version is not None:
            body["docs_version"] = docs_version

        request_headers = dict(headers) if headers is not None else None

        start = time.perf_counter()
        try:
            response = self._client.post(
                "/ask",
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
                    f"Redirect blocked by SSRF policy "
                    f"(HTTP {response.status_code} -> {location!r})"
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

        answer = payload.get("answer")
        if not isinstance(answer, str):
            return AssistantResponse(
                http_status=response.status_code,
                latency_ms=latency_ms,
                error="Assistant JSON response missing string 'answer' field",
                raw=self._safe_raw(payload),
            )

        raw_sources = payload.get("sources", [])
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

        raw_chunks = payload.get("retrieved_chunks", [])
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
