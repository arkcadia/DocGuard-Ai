"""Ollama HTTP API provider implementation."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from docguard.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    estimate_messages_tokens,
    estimate_tokens,
)

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_TIMEOUT = 60.0


def _reject_non_standard_json_constant(constant: str) -> Any:
    """Reject non-RFC-8259 JSON constants such as NaN and Infinity."""
    raise ValueError(f"Non-standard JSON constant {constant!r} is not allowed")


def _resolve_token_count(value: Any, fallback: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return fallback


class OllamaProvider(LLMProvider):
    """LLMProvider backed by the local or remote Ollama `/api/chat` HTTP API."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = DEFAULT_OLLAMA_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if base_url is not None:
            raw_url = base_url.strip()
            if not raw_url:
                raise ValueError("base_url must not be empty")
        else:
            raw_url = os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL

        normalized_url = raw_url.rstrip("/")
        try:
            parsed = urlparse(normalized_url)
            hostname = parsed.hostname
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"Invalid Ollama base_url: {normalized_url!r}: {exc}") from exc

        if parsed.scheme not in {"http", "https"} or not parsed.netloc or not hostname:
            raise ValueError(f"Invalid Ollama base_url: {normalized_url!r}")
        if port == 0:
            raise ValueError(
                f"Invalid Ollama base_url: {normalized_url!r}: port 0 is not allowed"
            )

        try:
            httpx.URL(normalized_url)
            httpx.URL(f"{normalized_url}/api/chat")
        except httpx.InvalidURL as exc:
            raise ValueError(f"Invalid Ollama base_url: {normalized_url!r}: {exc}") from exc
        self._base_url = normalized_url

        if model is not None:
            stripped_model = model.strip()
            if not stripped_model:
                raise ValueError("model must not be empty")
            self._explicit_model: str | None = stripped_model
        else:
            self._explicit_model = None

        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        self._timeout = float(timeout)
        self._transport = transport

    @property
    def base_url(self) -> str:
        """Return the normalized Ollama base URL without trailing slashes."""
        return self._base_url

    @property
    def model_name(self) -> str:
        """Return the active default model (`constructor > DOCGUARD_OLLAMA_MODEL > default`)."""
        return (
            self._explicit_model
            or os.environ.get("DOCGUARD_OLLAMA_MODEL", "").strip()
            or DEFAULT_OLLAMA_MODEL
        )

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a non-streaming chat completion request to `POST {base_url}/api/chat`."""
        if not messages:
            raise LLMProviderError("messages must not be empty")

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or float(temperature) < 0.0
        ):
            raise LLMProviderError(
                f"temperature must be a non-negative finite number, got {temperature!r}"
            )

        if model is not None:
            stripped_model = model.strip()
            if not stripped_model:
                raise LLMProviderError("model must not be empty")
            target_model = stripped_model
        else:
            target_model = self.model_name

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": msg.role, "content": msg.content} for msg in messages],
            "stream": False,
            "options": {"temperature": float(temperature)},
        }
        if json_mode:
            payload["format"] = "json"

        endpoint = f"{self._base_url}/api/chat"
        try:
            with httpx.Client(
                timeout=self._timeout,
                transport=self._transport,
                trust_env=False,
            ) as client:
                response = client.post(endpoint, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(f"Ollama request timed out: {exc}") from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise LLMProviderError(f"Ollama HTTP request failed: {exc}") from exc

        if response.status_code < 200 or response.status_code >= 300:
            raise LLMProviderError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            data = json.loads(
                response.text,
                parse_constant=_reject_non_standard_json_constant,
            )
        except (ValueError, UnicodeDecodeError) as exc:
            raise LLMProviderError(f"Ollama returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise LLMProviderError(f"Ollama returned non-object JSON: {type(data).__name__}")

        if data.get("error"):
            raise LLMProviderError(f"Ollama error: {data['error']}")

        message_obj = data.get("message")
        if not isinstance(message_obj, dict):
            raise LLMProviderError("Ollama response missing 'message' object")

        content = message_obj.get("content")
        if not isinstance(content, str):
            raise LLMProviderError("Ollama response missing string 'message.content'")

        raw_model = data.get("model")
        resp_model = (
            raw_model.strip()
            if isinstance(raw_model, str) and raw_model.strip()
            else target_model
        )

        prompt_tokens = _resolve_token_count(
            data.get("prompt_eval_count"),
            estimate_messages_tokens(messages),
        )
        completion_tokens = _resolve_token_count(
            data.get("eval_count"),
            estimate_tokens(content),
        )

        return LLMResponse(
            content=content,
            model=resp_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            raw=data,
        )
