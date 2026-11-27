"""Deterministic offline fake LLM provider for tests and demos."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from docguard.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    estimate_messages_tokens,
    estimate_tokens,
)

_PROPOSAL_PROMPT_RE = re.compile(
    r"\b(proposals?|proposal_id|diff_excerpt|markdown diff"
    r"|test proposal|changed_files|change_type)\b"
)
_JUDGE_PROMPT_RE = re.compile(
    r"\b(score|reasoning|evaluate|judge|expected|semantic|passed|answer)\b"
)


_JUDGE_DEFAULT_JSON = json.dumps(
    {
        "passed": True,
        "score": 0.92,
        "reasoning": "FakeLLMProvider default evaluation: answer matches expected facts.",
    }
)
_PROPOSAL_DEFAULT_JSON = json.dumps(
    {
        "proposals": [
            {
                "proposal_id": "prop-fake-001",
                "source_file": "pricing.md",
                "section": "Free Plan",
                "change_type": "modified",
                "source_revision": "head",
                "question": "How many daily requests are included in the Free plan?",
                "expected_answer": "The Free plan includes 500 daily requests.",
                "required_keywords": ["500"],
                "expected_sources": ["pricing.md"],
                "rationale": "Updated documentation quota detected in diff.",
                "diff_excerpt": "- 100 requests/day\n+ 500 requests/day",
            }
        ]
    }
)


def _default_fallback_content(messages: Sequence[LLMMessage], *, json_mode: bool) -> str:
    system_combined = "\n".join(
        msg.content for msg in messages if msg.role.strip().lower() == "system"
    ).lower()
    if "impartial semantic evaluation judge" in system_combined:
        return _JUDGE_DEFAULT_JSON
    if "generating regression test proposals" in system_combined:
        return _PROPOSAL_DEFAULT_JSON

    combined = "\n".join(msg.content for msg in messages).lower()
    if _PROPOSAL_PROMPT_RE.search(combined):
        return _PROPOSAL_DEFAULT_JSON
    if json_mode or _JUDGE_PROMPT_RE.search(combined):
        return _JUDGE_DEFAULT_JSON
    return "FakeLLMProvider default response."


@dataclass(frozen=True, slots=True)
class FakeLLMCall:
    """Recorded invocation made against FakeLLMProvider."""

    messages: list[LLMMessage]
    model: str
    temperature: float
    json_mode: bool
    response: str | None = None
    error: str | None = None


class FakeLLMProvider(LLMProvider):
    """Deterministic offline LLM provider with call recording and error injection."""

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        *,
        default_response: str | None = None,
        responder: Callable[[Sequence[LLMMessage]], str] | None = None,
        model: str = "fake-qwen2.5:7b",
        error: Exception | None = None,
        raise_error: Exception | None = None,
        fail_on_call: int | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")
        if fail_on_call is not None and (isinstance(fail_on_call, bool) or fail_on_call < 1):
            raise ValueError("fail_on_call must be a positive 1-based integer")
        if error is not None and raise_error is not None:
            raise ValueError("Specify at most one of error or raise_error")

        self._error: Exception | None = error if error is not None else raise_error
        self._fail_on_call = fail_on_call
        self._responses: deque[str] = deque(responses) if responses is not None else deque()
        self._default_response = default_response
        self._responder = responder
        self._model = model.strip()
        self.calls: list[FakeLLMCall] = []

    @property
    def model_name(self) -> str:
        """Return the configured fake model name."""
        return self._model

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Return scripted/fallback responses while recording calls and optional errors."""
        if not messages:
            raise LLMProviderError("messages must not be empty")

        if model is not None:
            stripped_model = model.strip()
            if not stripped_model:
                raise LLMProviderError("model must not be empty")
            resolved_model = stripped_model
        else:
            resolved_model = self._model

        call_index = len(self.calls) + 1

        if self._error is not None and (
            self._fail_on_call is None or call_index == self._fail_on_call
        ):
            self.calls.append(
                FakeLLMCall(
                    messages=list(messages),
                    model=resolved_model,
                    temperature=temperature,
                    json_mode=json_mode,
                    error=str(self._error),
                )
            )
            raise self._error

        if (
            self._fail_on_call is not None
            and self._error is None
            and call_index == self._fail_on_call
        ):
            injected_error = LLMProviderError(
                f"Injected FakeLLMProvider failure on call {call_index}"
            )
            self.calls.append(
                FakeLLMCall(
                    messages=list(messages),
                    model=resolved_model,
                    temperature=temperature,
                    json_mode=json_mode,
                    error=str(injected_error),
                )
            )
            raise injected_error

        if self._responses:
            content = self._responses.popleft()
        elif self._responder is not None:
            content = self._responder(messages)
        elif self._default_response is not None:
            content = self._default_response
        else:
            content = _default_fallback_content(messages, json_mode=json_mode)

        self.calls.append(
            FakeLLMCall(
                messages=list(messages),
                model=resolved_model,
                temperature=temperature,
                json_mode=json_mode,
                response=content,
            )
        )

        prompt_tokens = estimate_messages_tokens(messages)
        completion_tokens = estimate_tokens(content)
        return LLMResponse(
            content=content,
            model=resolved_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            raw={"fake": True, "call_index": call_index},
        )
