"""Unit tests for SafeAssistantClient custom adapters and SSRF preservation."""

from __future__ import annotations

import json

import httpx
import pytest

from docguard.config import AdapterConfig
from docguard.connector.http_client import SafeAssistantClient


def test_safe_client_openai_chat_adapter_and_auth_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MY_RAG_TOKEN", "tok-abc-999")
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Free plan includes 500 daily requests."}}],
            },
        )

    adapter = AdapterConfig(
        preset="openai_chat",
        extra_body={"model": "rag-prod"},
        api_key_env="MY_RAG_TOKEN",
    )
    with SafeAssistantClient(
        "https://assistant.example.com",
        transport=httpx.MockTransport(handler),
        resolve_dns=False,
        adapter=adapter,
    ) as client:
        resp = client.ask("Free plan quota?")

    assert resp.error is None
    assert resp.answer == "Free plan includes 500 daily requests."
    assert resp.sources == []
    assert captured["path"] == "/v1/chat/completions"
    assert captured["auth"] == "Bearer tok-abc-999"
    assert captured["body"] == {
        "model": "rag-prod",
        "messages": [{"role": "user", "content": "Free plan quota?"}],
    }


def test_safe_client_custom_dot_path_adapter_and_redirect_blocking() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/redirect":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})
        body = json.loads(request.content.decode("utf-8"))
        assert body["query"] == "Quota?"
        return httpx.Response(
            200,
            json={
                "result": {
                    "text": "500 daily requests",
                    "docs": ["pricing.md"],
                    "chunks": [{"doc": "pricing.md", "text": "500 daily requests"}],
                }
            },
        )

    custom_adapter = AdapterConfig(
        preset="custom",
        endpoint="/v2/query",
        question_field="query",
        answer_path="result.text",
        sources_path="result.docs",
        chunks_path="result.chunks",
    )
    with SafeAssistantClient(
        "https://assistant.example.com",
        transport=httpx.MockTransport(handler),
        resolve_dns=False,
        adapter=custom_adapter,
    ) as client:
        resp = client.ask("Quota?")
    assert resp.error is None
    assert resp.answer == "500 daily requests"
    assert resp.sources == ["pricing.md"]
    assert len(resp.retrieved_chunks) == 1

    redir_adapter = AdapterConfig(preset="custom", endpoint="/v2/redirect")
    with SafeAssistantClient(
        "https://assistant.example.com",
        transport=httpx.MockTransport(handler),
        resolve_dns=False,
        adapter=redir_adapter,
    ) as client:
        redir_resp = client.ask("Quota?")
    assert redir_resp.error is not None
    assert "Redirect blocked by SSRF policy" in redir_resp.error
