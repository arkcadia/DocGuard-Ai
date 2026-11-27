"""LLM-as-a-Judge semantic evaluator for assistant responses."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from docguard.connector.http_client import AssistantResponse
from docguard.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    estimate_messages_tokens,
    estimate_tokens,
)
from docguard.models.dataset import TestCase
from docguard.models.report import SemanticResult

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _build_judge_messages(case: TestCase, response: AssistantResponse) -> list[LLMMessage]:
    """Construct semantic judge chat messages using judge vocabulary only."""
    sources_text = ", ".join(response.sources) if response.sources else "(none)"
    system_prompt = (
        "You are an impartial semantic evaluation judge for documentation-grounded assistant "
        "answers. Evaluate whether the assistant answer accurately conveys the facts in the "
        "expected answer for the given question. Respond with a single JSON object containing "
        'exactly these keys: "passed" (boolean), "score" (number from 0.0 to 1.0), and '
        '"reasoning" (concise explanation string).'
    )
    user_prompt = (
        "Evaluate the semantic accuracy of this assistant answer against the expected answer:\n"
        f"Question: {case.question}\n"
        f"Expected answer: {case.expected_answer}\n"
        f"Minimum semantic score: {case.min_semantic_score:.2f}\n"
        f"Assistant answer: {response.answer}\n"
        f"Cited sources: {sources_text}"
    )
    return [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(role="user", content=user_prompt),
    ]


def _extract_json_object(raw_content: str) -> dict[str, Any]:
    """Parse a JSON object from raw text, Markdown fences, or embedded object slices."""
    text = raw_content.strip()
    if not text:
        raise ValueError("Semantic judge returned an empty response")

    candidates: list[str] = [text]
    for match in _FENCED_BLOCK_RE.finditer(text):
        fenced_body = match.group(1).strip()
        if fenced_body:
            candidates.append(fenced_body)

    non_dict_type: str | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
        if non_dict_type is None:
            non_dict_type = type(parsed).__name__

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text, idx)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        try:
            parsed = json.loads(text[first_brace : last_brace + 1])
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        if parsed is not None and non_dict_type is None:
            non_dict_type = type(parsed).__name__

    if non_dict_type is not None:
        raise ValueError(f"Semantic judge JSON must be an object, got {non_dict_type}")
    raise ValueError("Semantic judge response did not contain a valid JSON object")


def evaluate_semantic(
    case: TestCase,
    response: AssistantResponse,
    llm: LLMProvider,
    *,
    model: str | None = None,
) -> SemanticResult:
    """Evaluate semantic alignment between expected and assistant answers via an LLM judge."""
    judge_model = model.strip() if model and model.strip() else llm.model_name

    if response.error is not None:
        return SemanticResult(
            passed=False,
            score=0.0,
            reasoning=f"Skipped semantic evaluation due to assistant error: {response.error}",
            judge_model=judge_model,
            estimated_tokens=0,
            error=response.error,
        )

    if not response.answer.strip():
        return SemanticResult(
            passed=False,
            score=0.0,
            reasoning="Assistant returned an empty answer.",
            judge_model=judge_model,
            estimated_tokens=0,
            error=None,
        )

    messages = _build_judge_messages(case, response)
    try:
        llm_response = llm.generate(
            messages,
            model=model,
            temperature=0.0,
            json_mode=True,
        )
    except LLMProviderError as exc:
        return SemanticResult(
            passed=False,
            score=0.0,
            reasoning=f"Semantic judge invocation failed: {exc}",
            judge_model=judge_model,
            estimated_tokens=0,
            error=str(exc),
        )

    resolved_judge_model = llm_response.model.strip() or judge_model
    estimated_tokens = (
        llm_response.total_tokens
        if llm_response.total_tokens > 0
        else estimate_messages_tokens(messages) + estimate_tokens(llm_response.content)
    )

    try:
        payload = _extract_json_object(llm_response.content)
    except ValueError as exc:
        return SemanticResult(
            passed=False,
            score=0.0,
            reasoning=f"Failed to parse semantic judge JSON response: {exc}",
            judge_model=resolved_judge_model,
            estimated_tokens=estimated_tokens,
            error=str(exc),
        )

    raw_score = payload.get("score")
    if (
        not isinstance(raw_score, (int, float))
        or isinstance(raw_score, bool)
        or not math.isfinite(float(raw_score))
    ):
        return SemanticResult(
            passed=False,
            score=0.0,
            reasoning="Semantic judge JSON missing finite numeric 'score'.",
            judge_model=resolved_judge_model,
            estimated_tokens=estimated_tokens,
            error="Invalid or missing numeric 'score' in semantic judge response",
        )

    score = max(0.0, min(1.0, float(raw_score)))
    raw_passed = payload.get("passed")
    if isinstance(raw_passed, bool):
        judge_passed = raw_passed
    elif isinstance(raw_passed, str):
        lowered_passed = raw_passed.strip().lower()
        if lowered_passed == "false":
            judge_passed = False
        elif lowered_passed == "true":
            judge_passed = True
        else:
            judge_passed = True
    else:
        judge_passed = True
    passed = judge_passed and (score >= case.min_semantic_score)

    raw_reasoning = payload.get("reasoning", "")
    reasoning = (
        raw_reasoning.strip()
        if isinstance(raw_reasoning, str)
        else str(raw_reasoning)
    )

    return SemanticResult(
        passed=passed,
        score=score,
        reasoning=reasoning,
        judge_model=resolved_judge_model,
        estimated_tokens=estimated_tokens,
        error=None,
    )
