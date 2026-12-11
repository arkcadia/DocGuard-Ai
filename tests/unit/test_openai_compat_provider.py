"""Offline unit tests for OpenAICompatibleProvider using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from docguard.connector.security import SSRFError
from docguard.llm.base import LLMMessage, LLMProviderError
from docguard.llm.openai_compat import OpenAICompatibleProvider


def test_openai_compat_provider_happy_path_and_json_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_JUDGE_KEY", "sk-secret-judge")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"passed": true, "score": 0.94, "reasoning": "Accurate"}',
                        }
                    }
                ],
                "usage": {"prompt_tokens": 55, "completion_tokens": 20, "total_tokens": 75},
            },
        )

    provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        model="gpt-4o-mini",
        api_key_env="TEST_JUDGE_KEY",
        require_api_key=True,
        transport=httpx.MockTransport(handler),
        resolve_dns=False,
    )
    resp = provider.generate(
        [LLMMessage(role="user", content="Grade this answer.")],
        json_mode=True,
    )
    assert resp.content == '{"passed": true, "score": 0.94, "reasoning": "Accurate"}'
    assert resp.model == "gpt-4o-mini-2024-07-18"
    assert resp.prompt_tokens == 55
    assert resp.completion_tokens == 20
    assert resp.total_tokens == 75
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-secret-judge"
    assert seen["payload"] == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Grade this answer."}],
        "temperature": 0.0,
        "stream": False,
        "response_format": {"type": "json_object"},
    }


def test_openai_compat_provider_blocks_ssrf_and_redirects_and_errors() -> None:
    with pytest.raises(SSRFError):
        OpenAICompatibleProvider(base_url="http://169.254.169.254/v1", resolve_dns=False)

    with pytest.raises(SSRFError):
        OpenAICompatibleProvider(base_url="http://127.0.0.1:8080/v1", allow_localhost=False)

    redirect_provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        api_key_env=None,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(302, headers={"location": "http://127.0.0.1/"})
        ),
        resolve_dns=False,
    )
    with pytest.raises(LLMProviderError, match="Redirect blocked"):
        redirect_provider.generate([LLMMessage(role="user", content="Hi")])

    bad_json_provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        api_key_env=None,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="not-json")),
        resolve_dns=False,
    )
    with pytest.raises(LLMProviderError, match="invalid JSON"):
        bad_json_provider.generate([LLMMessage(role="user", content="Hi")])

    err_provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        api_key_env=None,
        transport=httpx.MockTransport(lambda _req: httpx.Response(500, text="boom")),
        resolve_dns=False,
    )
    with pytest.raises(LLMProviderError, match="HTTP 500"):
        err_provider.generate([LLMMessage(role="user", content="Hi")])
