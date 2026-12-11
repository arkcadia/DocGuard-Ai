"""Pluggable LLM providers for DocGuard AI."""

from docguard.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    estimate_messages_tokens,
    estimate_tokens,
)
from docguard.llm.fake import FakeLLMCall, FakeLLMProvider
from docguard.llm.ollama import OllamaProvider
from docguard.llm.openai_compat import OpenAICompatibleProvider

__all__ = [
    "FakeLLMCall",
    "FakeLLMProvider",
    "LLMMessage",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "estimate_messages_tokens",
    "estimate_tokens",
]
