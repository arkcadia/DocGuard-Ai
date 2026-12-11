"""Unit tests for DocGuardConfig TOML/JSON loader and AdapterConfig helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from docguard.config import AdapterConfig, DocGuardConfig, extract_dot_path, load_config


def test_extract_dot_path_nested_dict_and_list() -> None:
    payload = {
        "choices": [{"message": {"content": "500 requests/day"}}],
        "meta": {"srcs": ["a.md"]},
    }
    assert extract_dot_path(payload, "choices.0.message.content") == "500 requests/day"
    assert extract_dot_path(payload, "meta.srcs") == ["a.md"]

    with pytest.raises(IndexError):
        extract_dot_path(payload, "choices.5.message.content")
    with pytest.raises(KeyError):
        extract_dot_path(payload, "choices.0.missing")
    with pytest.raises(KeyError):
        extract_dot_path(payload, "choices.notanint")


def test_openai_chat_preset_defaults_and_request_body() -> None:
    adapter = AdapterConfig(preset="openai_chat", extra_body={"model": "gpt-4o-mini"})
    assert adapter.endpoint == "/v1/chat/completions"
    assert adapter.answer_path == "choices.0.message.content"
    assert adapter.sources_path is None
    assert adapter.chunks_path is None

    body = adapter.build_request_body("What is the quota?")
    assert body["model"] == "gpt-4o-mini"
    assert body["messages"] == [{"role": "user", "content": "What is the quota?"}]


def test_adapter_rejects_plaintext_secret_static_headers_and_resolves_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError, match="plaintext secret"):
        AdapterConfig(static_headers={"Authorization": "Bearer secret"})

    adapter = AdapterConfig(api_key_env="DOCGUARD_TEST_API_KEY")
    assert adapter.auth_header == "Authorization"

    monkeypatch.delenv("DOCGUARD_TEST_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DOCGUARD_TEST_API_KEY"):
        adapter.build_request_headers()

    monkeypatch.setenv("DOCGUARD_TEST_API_KEY", "sk-test-12345")
    headers = adapter.build_request_headers()
    assert headers == {"Authorization": "Bearer sk-test-12345"}


def test_load_config_toml_and_json(tmp_path: Path) -> None:
    toml_file = tmp_path / "docguard.toml"
    toml_file.write_text(
        """
target_url = "http://127.0.0.1:8000"
allow_localhost = true

[adapter]
preset = "custom"
endpoint = "/v2/query"
question_field = "prompt"
answer_path = "data.reply"
sources_path = "data.citations"
api_key_env = "ASSISTANT_TOKEN"

[judge]
provider = "openai_compat"
model = "gpt-4o-mini"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"

[runner]
concurrency = 4
timeout = 15.0
threshold = 0.2
""".strip(),
        encoding="utf-8",
    )

    cfg = load_config(toml_file)
    assert isinstance(cfg, DocGuardConfig)
    assert cfg.target_url == "http://127.0.0.1:8000"
    assert cfg.allow_localhost is True
    assert cfg.adapter.endpoint == "/v2/query"
    assert cfg.adapter.answer_path == "data.reply"
    assert cfg.judge.provider == "openai_compat"
    assert cfg.runner.concurrency == 4

    json_file = tmp_path / "docguard.json"
    json_file.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    cfg2 = load_config(json_file)
    assert cfg2 == cfg


def test_load_config_invalid_extension_and_bad_endpoint(tmp_path: Path) -> None:
    bad_ext = tmp_path / "docguard.yaml"
    bad_ext.write_text("target_url: http://example.com\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported config format"):
        load_config(bad_ext)

    with pytest.raises(ValidationError, match="start with '/'"):
        AdapterConfig(endpoint="ask")
