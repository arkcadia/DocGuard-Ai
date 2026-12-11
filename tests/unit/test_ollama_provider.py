"""Offline unit tests for docguard.llm providers and base abstractions."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

import httpx
import pytest

import docguard.llm as llm_pkg
from docguard.llm import (
    FakeLLMCall,
    FakeLLMProvider,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    OllamaProvider,
    estimate_messages_tokens,
    estimate_tokens,
)
from docguard.llm.ollama import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
)


def test_llm_package_exports() -> None:
    """docguard.llm exports the expected public API in sorted __all__."""
    expected = [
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
    assert llm_pkg.__all__ == sorted(expected)
    for symbol in expected:
        assert hasattr(llm_pkg, symbol)


def test_llm_provider_abc_cannot_be_instantiated() -> None:
    """LLMProvider is abstract and rejects direct instantiation."""
    cls: Any = LLMProvider
    with pytest.raises(TypeError):
        cls()


def test_llm_message_validation_and_token_estimation() -> None:
    """LLMMessage validates non-empty role and token estimation handles boundaries."""
    msg = LLMMessage(role="user", content="Hello")
    assert msg.role == "user"
    assert msg.content == "Hello"

    with pytest.raises(ValueError, match="role"):
        LLMMessage(role="", content="Hello")
    with pytest.raises(ValueError, match="role"):
        LLMMessage(role="   \t\n", content="Hello")

    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert LLMProvider.estimate_tokens("hello world") == estimate_tokens("hello world")
    assert estimate_messages_tokens([LLMMessage(role="user", content="abcd"), msg]) == 3


def test_llm_response_auto_computes_total_tokens() -> None:
    """LLMResponse derives total_tokens when omitted or zero with positive counts."""
    auto_resp = LLMResponse(
        content="ok",
        model="qwen2.5:7b",
        prompt_tokens=10,
        completion_tokens=5,
    )
    assert auto_resp.total_tokens == 15
    assert auto_resp.raw == {}

    explicit_resp = LLMResponse(
        content="ok",
        model="qwen2.5:7b",
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=20,
    )
    assert explicit_resp.total_tokens == 20


def test_ollama_provider_defaults_and_wire_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OllamaProvider posts non-streaming chat JSON to localhost/qwen2.5:7b by default."""
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("DOCGUARD_OLLAMA_MODEL", raising=False)

    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "message": {"role": "assistant", "content": "Pong"},
                "done": True,
                "prompt_eval_count": 14,
                "eval_count": 3,
            },
        )

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    assert isinstance(provider, LLMProvider)
    assert provider.base_url == DEFAULT_OLLAMA_BASE_URL
    assert provider.model_name == DEFAULT_OLLAMA_MODEL

    messages = [
        LLMMessage(role="system", content="Be concise."),
        LLMMessage(role="user", content="Ping"),
    ]
    resp = provider.generate(messages, temperature=0.25)

    assert len(captured) == 1
    req_url, payload = captured[0]
    assert req_url == "http://localhost:11434/api/chat"
    assert payload == {
        "model": "qwen2.5:7b",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Ping"},
        ],
        "stream": False,
        "options": {"temperature": 0.25},
    }
    assert "format" not in payload
    assert resp.content == "Pong"
    assert resp.model == "qwen2.5:7b"
    assert resp.prompt_tokens == 14
    assert resp.completion_tokens == 3
    assert resp.total_tokens == 17
    assert resp.raw["done"] is True


def test_ollama_provider_url_normalization_and_model_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model precedence is call > constructor > DOCGUARD_OLLAMA_MODEL > default."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435///")
    monkeypatch.setenv("DOCGUARD_OLLAMA_MODEL", "qwen2.5:14b")

    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": '{"passed": true}'}},
        )

    transport = httpx.MockTransport(handler)
    env_provider = OllamaProvider(transport=transport)
    assert env_provider.base_url == "http://127.0.0.1:11435"
    assert env_provider.model_name == "qwen2.5:14b"

    resp_env = env_provider.generate([LLMMessage(role="user", content="eval")], json_mode=True)
    assert captured[0][0] == "http://127.0.0.1:11435/api/chat"
    assert captured[0][1]["model"] == "qwen2.5:14b"
    assert captured[0][1]["format"] == "json"
    assert resp_env.model == "qwen2.5:14b"

    resp_override = env_provider.generate(
        [LLMMessage(role="user", content="eval")],
        model="qwen2.5:32b",
    )
    assert captured[1][1]["model"] == "qwen2.5:32b"
    assert "format" not in captured[1][1]
    assert resp_override.model == "qwen2.5:32b"

    ctor_provider = OllamaProvider(
        base_url="https://ollama.internal:8443/",
        model="qwen2.5:3b",
        transport=transport,
    )
    assert ctor_provider.base_url == "https://ollama.internal:8443"
    assert ctor_provider.model_name == "qwen2.5:3b"
    ctor_provider.generate([LLMMessage(role="user", content="hi")])
    assert captured[2][0] == "https://ollama.internal:8443/api/chat"
    assert captured[2][1]["model"] == "qwen2.5:3b"


def test_ollama_provider_empty_env_falls_back_to_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whitespace or empty env vars fall back to default base URL and model."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "   ")
    monkeypatch.setenv("DOCGUARD_OLLAMA_MODEL", "")

    provider = OllamaProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"message": {"content": "ok"}})
        )
    )
    assert provider.base_url == DEFAULT_OLLAMA_BASE_URL
    assert provider.model_name == DEFAULT_OLLAMA_MODEL


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"base_url": ""}, "base_url"),
        ({"base_url": "   "}, "base_url"),
        ({"base_url": "ftp://localhost:11434"}, "Invalid Ollama base_url"),
        ({"base_url": "localhost:11434"}, "Invalid Ollama base_url"),
        ({"model": ""}, "model"),
        ({"model": "  "}, "model"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": -5.0}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"timeout": math.nan}, "timeout"),
        ({"timeout": math.inf}, "timeout"),
    ],
)
def test_ollama_provider_invalid_config_raises_value_error(
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Invalid base_url, model, or timeout values raise ValueError at construction."""
    with pytest.raises(ValueError, match=match):
        OllamaProvider(**kwargs)


@pytest.mark.parametrize(
    "payload",
    [
        {"message": {"role": "assistant", "content": "hello world"}},
        {
            "message": {"role": "assistant", "content": "hello world"},
            "prompt_eval_count": 0,
            "eval_count": 0,
        },
        {
            "message": {"role": "assistant", "content": "hello world"},
            "prompt_eval_count": True,
            "eval_count": -4,
        },
    ],
)
def test_ollama_provider_token_estimation_fallback(payload: dict[str, Any]) -> None:
    """Missing, zero, negative, or boolean token counts fall back to estimate_tokens."""
    provider = OllamaProvider(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
    )
    msgs = [LLMMessage(role="user", content="12345678")]
    resp = provider.generate(msgs)

    assert resp.prompt_tokens == estimate_messages_tokens(msgs) == 2
    assert resp.completion_tokens == estimate_tokens("hello world") == 3
    assert resp.total_tokens == 5
    assert resp.model == DEFAULT_OLLAMA_MODEL


def test_ollama_provider_empty_messages_and_blank_model_raise() -> None:
    """generate() raises LLMProviderError on empty messages or blank per-call model."""
    provider = OllamaProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"message": {"content": "ok"}})
        )
    )
    with pytest.raises(LLMProviderError, match="messages"):
        provider.generate([])

    with pytest.raises(LLMProviderError, match="model"):
        provider.generate([LLMMessage(role="user", content="hi")], model="   ")


@pytest.mark.parametrize("status_code", [400, 404, 500, 503])
def test_ollama_provider_http_errors_raise_llm_provider_error(status_code: int) -> None:
    """HTTP 4xx/5xx responses are wrapped in LLMProviderError."""
    provider = OllamaProvider(
        transport=httpx.MockTransport(lambda r: httpx.Response(status_code, text="boom"))
    )
    with pytest.raises(LLMProviderError, match=str(status_code)):
        provider.generate([LLMMessage(role="user", content="hi")])


@pytest.mark.parametrize(
    "raw_body",
    [
        b"not-valid-json",
        b"[]",
        b'{"error": "model not found"}',
        b'{"done": true}',
        b'{"message": "not-a-dict"}',
        b'{"message": {}}',
        b'{"message": {"content": 123}}',
    ],
)
def test_ollama_provider_invalid_payloads_raise_llm_provider_error(raw_body: bytes) -> None:
    """Malformed JSON, Ollama error objects, and invalid message shapes raise LLMProviderError."""
    provider = OllamaProvider(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=raw_body))
    )
    with pytest.raises(LLMProviderError):
        provider.generate([LLMMessage(role="user", content="hi")])


def test_ollama_provider_transport_exceptions_raise_llm_provider_error() -> None:
    """httpx.TimeoutException and httpx.ConnectError are converted to LLMProviderError."""

    def raise_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("read timed out", request=request)

    def raise_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    for handler, msg_part in ((raise_timeout, "timed out"), (raise_connect, "HTTP request failed")):
        provider = OllamaProvider(transport=httpx.MockTransport(handler))
        with pytest.raises(LLMProviderError, match=msg_part):
            provider.generate([LLMMessage(role="user", content="hi")])


def test_fake_llm_provider_scripted_queue_and_exhaustion_fallback() -> None:
    """FakeLLMProvider pops scripted responses in order and falls back without IndexError."""
    llm = FakeLLMProvider(
        responses=["first", "second"],
        default_response="fallback",
    )
    assert isinstance(llm, LLMProvider)
    assert llm.model_name == "fake-qwen2.5:7b"

    r1 = llm.generate([LLMMessage(role="user", content="1")])
    r2 = llm.generate([LLMMessage(role="user", content="2")])
    r3 = llm.generate([LLMMessage(role="user", content="3")])

    assert r1.content == "first"
    assert r2.content == "second"
    assert r3.content == "fallback"
    assert r3.total_tokens == r3.prompt_tokens + r3.completion_tokens


def test_fake_llm_provider_responder_and_smart_fallbacks() -> None:
    """FakeLLMProvider supports dynamic responder and smart judge/proposal JSON fallbacks."""

    def dynamic_responder(messages: Sequence[LLMMessage]) -> str:
        return f"echo:{messages[-1].content}"

    dynamic_llm = FakeLLMProvider(responder=dynamic_responder)
    assert dynamic_llm.generate([LLMMessage(role="user", content="hello")]).content == "echo:hello"

    smart_llm = FakeLLMProvider()
    judge_resp = smart_llm.generate(
        [LLMMessage(role="user", content="Evaluate expected answer and return score/reasoning.")],
        json_mode=True,
    )
    judge_data = json.loads(judge_resp.content)
    assert judge_data["passed"] is True
    assert 0.0 <= judge_data["score"] <= 1.0
    assert isinstance(judge_data["reasoning"], str) and judge_data["reasoning"]

    proposal_resp = smart_llm.generate(
        [
            LLMMessage(
                role="user",
                content="Inspect this markdown diff and generate proposals JSON.",
            )
        ],
        json_mode=True,
    )
    proposal_data = json.loads(proposal_resp.content)
    assert isinstance(proposal_data["proposals"], list)
    assert len(proposal_data["proposals"]) >= 1
    first_prop = proposal_data["proposals"][0]
    assert first_prop["change_type"] in {"added", "modified", "deleted"}
    assert first_prop["question"]
    assert first_prop["expected_answer"]

    plain_resp = smart_llm.generate([LLMMessage(role="user", content="Say hi")])
    assert plain_resp.content == "FakeLLMProvider default response."


def test_fake_llm_provider_records_calls_and_model_override() -> None:
    """FakeLLMProvider logs FakeLLMCall details including per-call model overrides."""
    llm = FakeLLMProvider(default_response="ok", model="fake-base")
    llm.generate(
        [LLMMessage(role="user", content="prompt-1")],
        model="qwen2.5:14b",
        temperature=0.3,
        json_mode=True,
    )
    llm.generate([LLMMessage(role="user", content="prompt-2")])

    assert len(llm.calls) == 2
    first = llm.calls[0]
    assert isinstance(first, FakeLLMCall)
    assert first.model == "qwen2.5:14b"
    assert first.temperature == 0.3
    assert first.json_mode is True
    assert first.response == "ok"
    assert first.error is None
    assert "qwen2.5:14b" in repr(first)
    assert llm.calls[1].model == "fake-base"


def test_fake_llm_provider_error_injection_and_fail_on_call() -> None:
    """FakeLLMProvider supports always-fail error, raise_error alias, and 1-based fail_on_call."""
    always_fail = FakeLLMProvider(error=LLMProviderError("down"))
    with pytest.raises(LLMProviderError, match="down"):
        always_fail.generate([LLMMessage(role="user", content="1")])
    assert len(always_fail.calls) == 1
    assert always_fail.calls[0].error == "down"

    alias_fail = FakeLLMProvider(raise_error=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        alias_fail.generate([LLMMessage(role="user", content="1")])

    second_fail = FakeLLMProvider(
        error=LLMProviderError("transient"),
        fail_on_call=2,
        default_response='{"passed": true, "score": 1.0}',
    )
    ok1 = second_fail.generate([LLMMessage(role="user", content="1")])
    assert "1.0" in ok1.content
    with pytest.raises(LLMProviderError, match="transient"):
        second_fail.generate([LLMMessage(role="user", content="2")])
    ok3 = second_fail.generate([LLMMessage(role="user", content="3")])
    assert "1.0" in ok3.content
    assert [c.error for c in second_fail.calls] == [None, "transient", None]

    default_fail_on_call = FakeLLMProvider(fail_on_call=1)
    with pytest.raises(LLMProviderError, match="call 1"):
        default_fail_on_call.generate([LLMMessage(role="user", content="1")])


def test_fake_llm_provider_validation_errors() -> None:
    """FakeLLMProvider validates constructor parameters and generate() inputs."""
    with pytest.raises(ValueError, match="model"):
        FakeLLMProvider(model="  ")
    with pytest.raises(ValueError, match="fail_on_call"):
        FakeLLMProvider(fail_on_call=0)
    with pytest.raises(ValueError, match="fail_on_call"):
        FakeLLMProvider(fail_on_call=-1)
    with pytest.raises(ValueError, match="fail_on_call"):
        FakeLLMProvider(fail_on_call=True)
    with pytest.raises(ValueError, match="at most one"):
        FakeLLMProvider(error=LLMProviderError("a"), raise_error=LLMProviderError("b"))

    llm = FakeLLMProvider()
    with pytest.raises(LLMProviderError, match="messages"):
        llm.generate([])
    with pytest.raises(LLMProviderError, match="model"):
        llm.generate([LLMMessage(role="user", content="hi")], model="  ")
