"""Live Ollama smoke tests (skipped by default unless --live-ollama or -m live_ollama)."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn

from demo_assistant.app import create_app
from docguard.connector.http_client import AssistantResponse, SafeAssistantClient
from docguard.evaluators.semantic import evaluate_semantic
from docguard.llm.ollama import OllamaProvider
from docguard.models.dataset import Dataset
from docguard.proposals.doc_diff import diff_directories
from docguard.proposals.generator import generate_proposals

pytestmark = pytest.mark.live_ollama

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
DOCS_V1_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v1"
DOCS_V2_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v2"


@contextmanager
def _run_live_demo_server(
    *,
    docs_version: str = "v1",
    generator_mode: str = "ollama",
    fault_mode: str = "none",
) -> Iterator[str]:
    """Start an ephemeral local demo_assistant server for live Ollama smoke tests."""
    fastapi_app = create_app(
        docs_version=docs_version,
        generator_mode=generator_mode,
        fault_mode=fault_mode,
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
        kwargs={"sockets": [sock]},
        daemon=True,
    )
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 5.0
    try:
        while time.monotonic() < deadline:
            if not thread.is_alive():
                raise RuntimeError("demo_assistant uvicorn server exited before becoming healthy")
            try:
                resp = httpx.get(f"{base_url}/health", timeout=0.5, trust_env=False)
                if resp.status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        else:
            raise TimeoutError(f"demo_assistant did not become healthy at {base_url}")
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()


@pytest.mark.live_ollama
def test_live_ollama_semantic_evaluation_smoke() -> None:
    """Smoke test: evaluate_semantic grades a real CloudPulse answer via live Ollama."""
    ds_v1 = Dataset.model_validate_json(
        (DATASETS_DIR / "cloudpulse_v1.json").read_text(encoding="utf-8")
    )
    case = ds_v1.cases[0]
    response = AssistantResponse(
        answer=(
            "The CloudPulse Free plan costs $0 per month and includes 100 daily API requests, "
            "1 project, and community forum support."
        ),
        sources=["pricing.md"],
        docs_version="v1",
        source_revision="v1",
        fault_mode="none",
        http_status=200,
        latency_ms=12.0,
    )

    provider = OllamaProvider()
    result = evaluate_semantic(case, response, provider)

    assert result.error is None
    assert result.passed is True
    assert result.score >= case.min_semantic_score
    assert result.estimated_tokens > 0
    assert result.judge_model != ""


@pytest.mark.live_ollama
def test_live_ollama_proposal_generation_smoke() -> None:
    """Smoke test: generate_proposals produces candidate tests from v1->v2 docs via Ollama."""
    diffs = [
        diff
        for diff in diff_directories(DOCS_V1_DIR, DOCS_V2_DIR)
        if diff.source_file == "pricing.md"
    ]
    provider = OllamaProvider()
    batch = generate_proposals(diffs, provider, source_revision="v2")

    assert batch.source_revision == "v2"
    assert "pricing.md" in batch.changed_files
    assert len(batch.proposals) >= 1
    assert batch.proposals[0].question.strip() != ""
    assert batch.proposals[0].expected_answer.strip() != ""


@pytest.mark.live_ollama
def test_live_ollama_demo_assistant_generation_smoke() -> None:
    """Smoke test: demo_assistant in generator_mode='ollama' answers Free plan question."""
    with (
        _run_live_demo_server(
            docs_version="v1",
            generator_mode="ollama",
            fault_mode="none",
        ) as base_url,
        SafeAssistantClient(base_url, allow_localhost=True, timeout=60.0) as client,
    ):
        resp = client.ask(
            "How many daily API requests are included in the CloudPulse Free plan?"
        )

    assert resp.error is None
    assert resp.http_status == 200
    assert "100" in resp.answer
    assert "pricing.md" in resp.sources
