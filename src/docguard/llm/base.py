"""Pluggable LLM provider abstractions and token estimation helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider request fails or returns an invalid payload."""


def estimate_tokens(text: str) -> int:
    """Estimate token count using a simple 4-chars-per-token ceiling heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: Sequence[LLMMessage]) -> int:
    """Estimate total input tokens across a sequence of chat messages."""
    return sum(estimate_tokens(message.content) for message in messages)


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """Single chat message passed to an LLM provider."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if not self.role.strip():
            raise ValueError("LLMMessage.role must not be empty")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned by an LLM provider."""

    content: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.total_tokens == 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            object.__setattr__(self, "total_tokens", self.prompt_tokens + self.completion_tokens)


class LLMProvider(ABC):
    """Abstract base class for pluggable LLM providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the default model identifier configured for this provider."""

    @abstractmethod
    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a completion from chat messages."""

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate token count for a text string."""
        return estimate_tokens(text)
