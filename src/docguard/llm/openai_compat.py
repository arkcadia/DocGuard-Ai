"""OpenAI-compatible Chat Completions LLMProvider (OpenAI, OpenRouter, vLLM, Groq, Gemini)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from typing import Any

import httpx

from docguard.connector.security import SSRFError, validate_assistant_url
from docguard.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    estimate_messages_tokens,
    estimate_tokens,
)

DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_COMPAT_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_COMPAT_TIMEOUT = 60.0


def _reject_non_standard_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {constant!r} is not allowed")


def _resolve_token_count(value: Any, fallback: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return fallback


class OpenAICompatibleProvider(LLMProvider):
    """LLMProvider targeting OpenAI-compatible `POST {base_url}/chat/completions` endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key_env: str | None = "OPENAI_API_KEY",
        require_api_key: bool = False,
        allow_localhost: bool = False,
        timeout: float = DEFAULT_OPENAI_COMPAT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
        resolve_dns: bool | None = None,
    ) -> None:
        raw_url = (
            base_url.strip()
            if base_url is not None
            else (
                os.environ.get("DOCGUARD_OPENAI_BASE_URL", "").strip()
                or DEFAULT_OPENAI_COMPAT_BASE_URL
            )
        )
        if not raw_url:
            raise ValueError("base_url must not be empty")

        effective_resolve_dns = (transport is None) if resolve_dns is None else resolve_dns
        validated = validate_assistant_url(
            raw_url,
            allow_localhost=allow_localhost,
            resolve_dns=effective_resolve_dns,
        )
        self._base_url = validated.rstrip("/")
        self._allow_localhost = allow_localhost
        self._resolve_dns = effective_resolve_dns
        self._has_custom_transport = transport is not None

        if model is not None:
            stripped = model.strip()
            if not stripped:
                raise ValueError("model must not be empty")
            self._explicit_model: str | None = stripped
        else:
            self._explicit_model = None

        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        self._timeout = float(timeout)
        self._api_key_env = api_key_env.strip() if api_key_env is not None else None
        self._require_api_key = require_api_key
        self._transport = transport

    @property
    def base_url(self) -> str:
        """Return the normalized SSRF-validated base URL."""
        return self._base_url

    @property
    def model_name(self) -> str:
        """Return the active default model identifier."""
        return (
            self._explicit_model
            or os.environ.get("DOCGUARD_OPENAI_MODEL", "").strip()
            or DEFAULT_OPENAI_COMPAT_MODEL
        )

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key_env:
            token = os.environ.get(self._api_key_env, "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
            elif self._require_api_key:
                raise LLMProviderError(
                    f"Required API key environment variable {self._api_key_env!r} is not set"
                )
        elif self._require_api_key:
            raise LLMProviderError("API key is required but api_key_env is not configured")
        return headers

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a non-streaming chat completion to `POST {base_url}/chat/completions`."""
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

        if self._resolve_dns and not self._has_custom_transport:
            try:
                validate_assistant_url(
                    self._base_url,
                    allow_localhost=self._allow_localhost,
                    resolve_dns=True,
                )
            except SSRFError as exc:
                raise LLMProviderError(f"SSRF policy blocked judge endpoint: {exc}") from exc

        headers = self._build_headers()
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": float(temperature),
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        endpoint = f"{self._base_url}/chat/completions"
        try:
            with httpx.Client(
                timeout=self._timeout,
                transport=self._transport,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                response = client.post(endpoint, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(f"OpenAI-compatible request timed out: {exc}") from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise LLMProviderError(f"OpenAI-compatible HTTP request failed: {exc}") from exc

        if 300 <= response.status_code < 400:
            raise LLMProviderError(f"Redirect blocked by SSRF policy (HTTP {response.status_code})")

        if response.status_code < 200 or response.status_code >= 300:
            raise LLMProviderError(
                f"OpenAI-compatible API returned HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            data = json.loads(
                response.text,
                parse_constant=_reject_non_standard_json_constant,
            )
        except (ValueError, UnicodeDecodeError) as exc:
            raise LLMProviderError(f"OpenAI-compatible API returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise LLMProviderError(
                f"OpenAI-compatible API returned non-object JSON: {type(data).__name__}"
            )

        if data.get("error"):
            raise LLMProviderError(f"OpenAI-compatible API error: {data['error']}")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMProviderError("OpenAI-compatible response missing non-empty 'choices' list")

        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise LLMProviderError("OpenAI-compatible response missing 'choices[0].message'")

        content = first["message"].get("content")
        if not isinstance(content, str):
            raise LLMProviderError(
                "OpenAI-compatible response missing string 'choices[0].message.content'"
            )

        raw_model = data.get("model")
        resp_model = (
            raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else target_model
        )

        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        prompt_tokens = _resolve_token_count(
            usage.get("prompt_tokens"),
            estimate_messages_tokens(messages),
        )
        completion_tokens = _resolve_token_count(
            usage.get("completion_tokens"),
            estimate_tokens(content),
        )
        total_tokens = _resolve_token_count(
            usage.get("total_tokens"),
            prompt_tokens + completion_tokens,
        )

        return LLMResponse(
            content=content,
            model=resp_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            raw=data,
        )
