"""Unit tests for the LLM-as-a-Judge semantic evaluator."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

import docguard.evaluators as evaluators_pkg
from docguard.connector.http_client import AssistantResponse
from docguard.evaluators import evaluate_semantic
from docguard.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from docguard.llm.fake import _JUDGE_PROMPT_RE, _PROPOSAL_PROMPT_RE, FakeLLMProvider
from docguard.llm.ollama import OllamaProvider
from docguard.models.dataset import TestCase


def _make_response(
    *,
    answer: str = "CloudPulse Free plan includes 100 daily requests.",
    sources: list[str] | None = None,
    error: str | None = None,
) -> AssistantResponse:
    return AssistantResponse(
        answer=answer,
        sources=["pricing.md"] if sources is None else sources,
        http_status=200 if error is None else 500,
        latency_ms=15.0,
        error=error,
    )


def test_evaluators_package_exports() -> None:
    assert set(evaluators_pkg.__all__) == {
        "compute_technical_metrics",
        "evaluate_deterministic",
        "evaluate_rag_diagnostics",
        "evaluate_semantic",
    }


def test_semantic_eval_uses_judge_prompt_safe_for_fake_llm_fallback(
    make_test_case: Callable[..., TestCase],
) -> None:
    case = make_test_case()
    llm = FakeLLMProvider()
    res = evaluate_semantic(case, _make_response(), llm)

    assert res.passed is True
    assert res.score == pytest.approx(0.92)
    assert res.judge_model == "fake-qwen2.5:7b"
    assert res.estimated_tokens > 0
    assert res.error is None
    assert len(llm.calls) == 1

    sent_call = llm.calls[0]
    assert sent_call.json_mode is True
    assert sent_call.temperature == 0.0
    combined = "\n".join(msg.content for msg in sent_call.messages).lower()
    assert _JUDGE_PROMPT_RE.search(combined) is not None
    assert _PROPOSAL_PROMPT_RE.search(combined) is None


def test_semantic_eval_short_circuits_on_assistant_error_and_empty_answer(
    make_test_case: Callable[..., TestCase],
) -> None:
    case = make_test_case()
    llm = FakeLLMProvider(responses=[json.dumps({"passed": True, "score": 1.0})])

    err_res = evaluate_semantic(
        case,
        _make_response(answer="100 requests", error="HTTP 500: Internal Server Error"),
        llm,
    )
    assert err_res.passed is False
    assert err_res.score == 0.0
    assert err_res.error == "HTTP 500: Internal Server Error"
    assert err_res.estimated_tokens == 0
    assert len(llm.calls) == 0

    empty_res = evaluate_semantic(case, _make_response(answer="   \n "), llm)
    assert empty_res.passed is False
    assert empty_res.score == 0.0
    assert empty_res.error is None
    assert empty_res.estimated_tokens == 0
    assert len(llm.calls) == 0


def test_semantic_eval_enforces_min_semantic_score_and_judge_verdict(
    make_test_case: Callable[..., TestCase],
) -> None:
    case = make_test_case(min_semantic_score=0.8)

    llm_low = FakeLLMProvider(
        responses=[json.dumps({"passed": True, "score": 0.79, "reasoning": "Missing nuance."})]
    )
    res_low = evaluate_semantic(case, _make_response(), llm_low)
    assert res_low.passed is False
    assert res_low.score == pytest.approx(0.79)
    assert res_low.error is None

    llm_exact = FakeLLMProvider(
        responses=[json.dumps({"passed": True, "score": 0.8, "reasoning": "Meets threshold."})]
    )
    res_exact = evaluate_semantic(case, _make_response(), llm_exact)
    assert res_exact.passed is True
    assert res_exact.score == pytest.approx(0.8)

    llm_judge_false = FakeLLMProvider(
        responses=[json.dumps({"passed": False, "score": 0.95, "reasoning": "Wrong entity."})]
    )
    res_judge_false = evaluate_semantic(case, _make_response(), llm_judge_false)
    assert res_judge_false.passed is False
    assert res_judge_false.score == pytest.approx(0.95)


@pytest.mark.parametrize(
    ("raw_content", "expected_score"),
    [
        (
            "Evaluation result:\n```json\n"
            '{"passed": true, "score": 0.88, "reasoning": "Fenced json"}'
            "\n```\nThank you.",
            0.88,
        ),
        (
            '```\n{"passed": true, "score": 0.81, "reasoning": "Unlabeled fence"}\n```',
            0.81,
        ),
        (
            'Sure! {"passed": true, "score": 0.85, "reasoning": "Embedded"} (extra } note)',
            0.85,
        ),
        (
            '{"passed": true, "score": 1.4, "reasoning": "Clamped upper"}',
            1.0,
        ),
        (
            '{"passed": false, "score": -0.2, "reasoning": "Clamped lower"}',
            0.0,
        ),
    ],
)
def test_semantic_eval_parses_fenced_embedded_and_clamped_scores(
    make_test_case: Callable[..., TestCase],
    raw_content: str,
    expected_score: float,
) -> None:
    case = make_test_case(min_semantic_score=0.7)
    llm = FakeLLMProvider(responses=[raw_content])
    res = evaluate_semantic(case, _make_response(), llm)
    assert res.error is None
    assert res.score == pytest.approx(expected_score)
    assert res.passed is (expected_score >= 0.7)


@pytest.mark.parametrize(
    "bad_content",
    [
        "Looks fine to me!",
        "   ",
        "[1, 2, 3]",
        '{"passed": true, "score": "high", "reasoning": "Non-numeric"}',
        '{"passed": true, "score": true, "reasoning": "Bool score"}',
        '{"passed": true, "score": NaN, "reasoning": "Non-finite"}',
        '{"passed": true, "reasoning": "Missing score"}',
    ],
)
def test_semantic_eval_handles_malformed_judge_outputs(
    make_test_case: Callable[..., TestCase],
    bad_content: str,
) -> None:
    case = make_test_case()
    llm = FakeLLMProvider(responses=[bad_content])
    res = evaluate_semantic(case, _make_response(), llm)

    assert res.passed is False
    assert res.score == 0.0
    assert res.error is not None


def test_semantic_eval_handles_llm_provider_error_and_model_override(
    make_test_case: Callable[..., TestCase],
) -> None:
    case = make_test_case()

    failing_llm = FakeLLMProvider(error=LLMProviderError("Ollama connection refused"))
    err_res = evaluate_semantic(case, _make_response(), failing_llm, model="qwen2.5:14b")
    assert err_res.passed is False
    assert err_res.score == 0.0
    assert err_res.judge_model == "qwen2.5:14b"
    assert err_res.estimated_tokens == 0
    assert err_res.error == "Ollama connection refused"

    ok_llm = FakeLLMProvider()
    ok_res = evaluate_semantic(case, _make_response(), ok_llm, model="  qwen2.5:14b  ")
    assert ok_res.passed is True
    assert ok_res.judge_model == "qwen2.5:14b"
    assert ok_llm.calls[0].model == "qwen2.5:14b"

    blank_model_res = evaluate_semantic(case, _make_response(), ok_llm, model="   ")
    assert blank_model_res.passed is False
    assert blank_model_res.judge_model == "fake-qwen2.5:7b"
    assert blank_model_res.error is not None


def test_semantic_eval_estimates_tokens_when_provider_reports_zero(
    make_test_case: Callable[..., TestCase],
) -> None:
    class _ZeroTokenLLM(LLMProvider):
        @property
        def model_name(self) -> str:
            return "zero-tok-model"

        def generate(
            self,
            messages: object,
            *,
            model: str | None = None,
            temperature: float = 0.0,
            json_mode: bool = False,
        ) -> LLMResponse:
            assert isinstance(messages, list)
            assert all(isinstance(m, LLMMessage) for m in messages)
            return LLMResponse(
                content=json.dumps({"passed": True, "score": 0.9, "reasoning": "Good"}),
                model=model or self.model_name,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            )

    case = make_test_case()
    res = evaluate_semantic(case, _make_response(), _ZeroTokenLLM())
    assert res.passed is True
    assert res.estimated_tokens > 0


def test_semantic_eval_with_ollama_mock_transport_offline(
    make_test_case: Callable[..., TestCase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    recorded_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content.decode("utf-8"))
        recorded_payloads.append(payload)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "passed": True,
                            "score": 0.91,
                            "reasoning": "Matches 100 daily requests.",
                        }
                    ),
                },
                "done": True,
                "prompt_eval_count": 55,
                "eval_count": 20,
            },
        )

    provider = OllamaProvider(
        base_url="http://127.0.0.1:11434",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(handler),
    )
    case = make_test_case()
    res = evaluate_semantic(case, _make_response(), provider, model="qwen2.5:14b")

    assert res.passed is True
    assert res.score == pytest.approx(0.91)
    assert res.judge_model == "qwen2.5:14b"
    assert res.estimated_tokens == 75
    assert res.error is None
    assert len(recorded_payloads) == 1
    assert recorded_payloads[0]["stream"] is False
    assert recorded_payloads[0]["format"] == "json"
    assert recorded_payloads[0]["model"] == "qwen2.5:14b"
