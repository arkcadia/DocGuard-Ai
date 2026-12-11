"""Configuration schemas and TOML/JSON loader for DocGuard AI adapters and runners."""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

_ENV_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_HEADER_KEYWORDS = ("authorization", "api-key", "apikey", "token", "secret")


def _validate_env_var_name(value: str | None, info: ValidationInfo) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or not _ENV_VAR_RE.match(stripped):
        raise ValueError(
            f"{info.field_name} must be a valid environment variable name (e.g. OPENAI_API_KEY)"
        )
    return stripped


def extract_dot_path(payload: Any, path: str) -> Any:
    """Safely extract a value from nested dicts/lists using a dot/index path.

    Example: ``extract_dot_path({"choices": [{"message": {"content": "hi"}}]},
    "choices.0.message.content")`` returns ``"hi"``.
    """
    if not path or not path.strip():
        raise ValueError("Path must not be empty")
    current: Any = payload
    for segment in path.strip().split("."):
        if isinstance(current, list):
            if not segment.isdigit():
                raise KeyError(f"Expected integer list index at {segment!r} in path {path!r}")
            idx = int(segment)
            if idx < 0 or idx >= len(current):
                raise IndexError(f"List index {idx} out of range in path {path!r}")
            current = current[idx]
        elif isinstance(current, dict):
            if segment not in current:
                raise KeyError(f"Missing key {segment!r} in path {path!r}")
            current = current[segment]
        else:
            raise TypeError(
                f"Cannot traverse segment {segment!r} on {type(current).__name__} in path {path!r}"
            )
    return current


class AdapterConfig(BaseModel):
    """HTTP request/response adapter configuration for SafeAssistantClient."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    preset: Literal["docguard", "openai_chat", "custom"] = "docguard"
    endpoint: str = "/ask"
    method: Literal["POST"] = "POST"
    question_field: str = "question"
    extra_body: dict[str, Any] = Field(default_factory=dict)
    answer_path: str = "answer"
    sources_path: str | None = "sources"
    chunks_path: str | None = "retrieved_chunks"
    auth_header: str | None = None
    auth_prefix: str = "Bearer "
    api_key_env: str | None = None
    static_headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("endpoint")
    @classmethod
    def _validate_endpoint(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith("/"):
            raise ValueError("adapter.endpoint must start with '/'")
        if "://" in stripped or any(ch.isspace() for ch in stripped):
            raise ValueError("adapter.endpoint must be a relative path without schemes or spaces")
        return stripped

    @field_validator("question_field", "answer_path")
    @classmethod
    def _validate_non_empty(cls, value: str, info: ValidationInfo) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{info.field_name} must not be empty")
        return stripped

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _validate_env_var_name(value, info)

    @field_validator("static_headers")
    @classmethod
    def _reject_secret_static_headers(cls, value: dict[str, str]) -> dict[str, str]:
        for key in value:
            lowered = key.strip().lower()
            if any(tok in lowered for tok in _SECRET_HEADER_KEYWORDS):
                raise ValueError(
                    f"Refusing plaintext secret header {key!r} in static_headers; "
                    "use auth_header + api_key_env instead."
                )
        return value

    @model_validator(mode="after")
    def _apply_preset_defaults(self) -> AdapterConfig:
        fields_set = self.model_fields_set
        if self.preset == "openai_chat":
            if "endpoint" not in fields_set:
                self.endpoint = "/v1/chat/completions"
            if "answer_path" not in fields_set:
                self.answer_path = "choices.0.message.content"
            if "sources_path" not in fields_set:
                self.sources_path = None
            if "chunks_path" not in fields_set:
                self.chunks_path = None
        if self.api_key_env is not None and not self.auth_header:
            self.auth_header = "Authorization"
        return self

    def build_request_headers(
        self,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Build outbound HTTP headers, resolving api_key_env lazily from os.environ."""
        merged: dict[str, str] = dict(self.static_headers)
        if self.api_key_env is not None:
            secret = os.environ.get(self.api_key_env, "").strip()
            if not secret:
                raise ValueError(
                    f"Environment variable {self.api_key_env!r} required by adapter.api_key_env "
                    "is not set or empty"
                )
            header_name = self.auth_header or "Authorization"
            merged[header_name] = f"{self.auth_prefix}{secret}"
        if extra_headers is not None:
            merged.update(extra_headers)
        return merged

    def build_request_body(
        self,
        question: str,
        *,
        fault_mode: str | None = None,
        docs_version: str | None = None,
    ) -> dict[str, Any]:
        """Build the JSON request payload for the configured adapter preset."""
        body: dict[str, Any] = dict(self.extra_body)
        if self.preset == "openai_chat":
            existing_messages = body.get("messages")
            messages: list[dict[str, Any]] = (
                list(existing_messages) if isinstance(existing_messages, list) else []
            )
            messages.append({"role": "user", "content": question})
            body["messages"] = messages
            return body

        body[self.question_field] = question
        if fault_mode is not None:
            body["fault_mode"] = fault_mode
        if docs_version is not None:
            body["docs_version"] = docs_version
        return body


class JudgeConfig(BaseModel):
    """LLM-as-a-Judge provider configuration."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    provider: Literal["ollama", "openai_compat", "fake"] = "ollama"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    allow_localhost: bool = False
    timeout: float = Field(default=60.0, gt=0.0)

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _validate_env_var_name(value, info)


class RunnerConfig(BaseModel):
    """Evaluation runner execution defaults."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    concurrency: int = Field(default=1, ge=1, le=32)
    timeout: float = Field(default=10.0, gt=0.0)
    threshold: float = Field(default=0.15, ge=0.0, le=1.0)


class DocGuardConfig(BaseModel):
    """Top-level configuration loaded from docguard.toml or docguard.json."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    target_url: str | None = None
    allow_localhost: bool = False
    adapter: AdapterConfig = Field(default_factory=AdapterConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)


def load_config(path: Path) -> DocGuardConfig:
    """Load and validate a DocGuardConfig from a `.toml` or `.json` file."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".toml":
        data = tomllib.loads(raw_text)
    elif suffix == ".json":
        data = json.loads(raw_text)
    else:
        raise ValueError(f"Unsupported config format {path.suffix!r}; expected '.toml' or '.json'")

    if not isinstance(data, dict):
        raise ValueError("Config file root must be a table/object")
    return DocGuardConfig.model_validate(data)
