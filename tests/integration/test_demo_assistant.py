"""Offline real-server integration tests for demo_assistant and CloudPulse datasets."""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from demo_assistant.app import create_app
from demo_assistant.retriever import MarkdownRetriever
from docguard.models import Dataset, TestCase

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_V1_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v1"
DOCS_V2_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v2"
DATASETS_DIR = REPO_ROOT / "datasets"


@contextmanager
def _run_real_server(
    *,
    docs_version: str | None = "v1",
    generator_mode: str | None = "template",
    fault_mode: str | None = "none",
    latency_delay_s: float | None = None,
) -> Iterator[str]:
    """Start a real uvicorn HTTP server on an ephemeral 127.0.0.1:0 port."""
    fastapi_app = create_app(
        docs_version=docs_version,
        generator_mode=generator_mode,
        fault_mode=fault_mode,
        latency_delay_s=latency_delay_s,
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
                raise RuntimeError("uvicorn server exited before becoming healthy")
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


@contextmanager
def _run_ollama_stub(
    *,
    status_code: int = 200,
    raw_body: bytes | None = None,
    answer_text: str = "CloudPulse Free plan includes 100 daily API requests.",
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Spin up a local HTTP stub mimicking Ollama POST /api/chat."""
    captured: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw)
            captured.append({"path": self.path, "payload": payload})
            if raw_body is not None:
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_body)))
                self.end_headers()
                self.wfile.write(raw_body)
                return

            if status_code != 200:
                err = b'{"error": "ollama failure"}'
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            body = json.dumps(
                {
                    "model": payload.get("model", "qwen2.5:7b"),
                    "message": {"role": "assistant", "content": answer_text},
                    "done": True,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", captured
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _load_dataset(version: str) -> Dataset:
    path = DATASETS_DIR / f"cloudpulse_{version}.json"
    return Dataset.model_validate_json(path.read_text(encoding="utf-8"))


def _assert_case_matches_response(case: TestCase, data: dict[str, Any]) -> None:
    answer = str(data["answer"])
    answer_lower = answer.lower()
    for kw in case.required_keywords:
        assert kw.lower() in answer_lower, (
            f"{case.id}: missing required keyword {kw!r} in {answer!r}"
        )
    for kw in case.forbidden_keywords:
        assert kw.lower() not in answer_lower, (
            f"{case.id}: found forbidden keyword {kw!r} in {answer!r}"
        )
    for pattern in case.regex_patterns:
        assert re.search(pattern, answer, re.IGNORECASE), (
            f"{case.id}: regex {pattern!r} did not match {answer!r}"
        )
    for expected_src in case.expected_sources:
        assert expected_src in data["sources"], (
            f"{case.id}: missing source {expected_src!r} in {data['sources']!r}"
        )


def test_docs_unchanged_files_are_byte_identical_and_datasets_valid() -> None:
    """Four CloudPulse docs remain byte-identical across v1/v2 and datasets have 15 cases."""
    for name in ("quickstart.md", "authentication.md", "rate_limits.md", "sla.md"):
        assert (DOCS_V1_DIR / name).read_bytes() == (DOCS_V2_DIR / name).read_bytes()

    assert (DOCS_V1_DIR / "pricing.md").read_bytes() != (DOCS_V2_DIR / "pricing.md").read_bytes()
    assert (DOCS_V1_DIR / "webhooks.md").read_bytes() != (DOCS_V2_DIR / "webhooks.md").read_bytes()

    ds_v1 = _load_dataset("v1")
    ds_v2 = _load_dataset("v2")
    assert len(ds_v1.cases) == 15
    assert len(ds_v2.cases) == 15
    assert ds_v1.source_revision == "v1"
    assert ds_v2.source_revision == "v2"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_health_endpoint_reports_configured_version(version: str) -> None:
    """GET /health on the real uvicorn server returns expected metadata."""
    with _run_real_server(docs_version=version, fault_mode="none") as base_url:
        resp = httpx.get(f"{base_url}/health", timeout=5.0, trust_env=False)
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "status": "ok",
        "docs_version": version,
        "source_revision": version,
        "generator_mode": "template",
        "fault_mode": "none",
    }


def test_health_resolves_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_app resolves DEMO_ASSISTANT_* environment variables when kwargs are None."""
    monkeypatch.setenv("DEMO_ASSISTANT_DOCS_VERSION", "v2")
    monkeypatch.setenv("DEMO_ASSISTANT_GENERATOR_MODE", "template")
    monkeypatch.setenv("DEMO_ASSISTANT_FAULT_MODE", "missing_citation")
    monkeypatch.setenv("DEMO_ASSISTANT_LATENCY_MS", "150")

    with _run_real_server(
        docs_version=None, generator_mode=None, fault_mode=None
    ) as base_url:
        resp = httpx.get(f"{base_url}/health", timeout=5.0, trust_env=False)
    assert resp.status_code == 200
    assert resp.json()["docs_version"] == "v2"
    assert resp.json()["fault_mode"] == "missing_citation"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_all_15_dataset_cases_pass_against_real_server(version: str) -> None:
    """All 15 CloudPulse cases pass deterministically against the matching real server."""
    ds = _load_dataset(version)
    with (
        _run_real_server(docs_version=version, fault_mode="none") as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        for case in ds.cases:
            resp = client.post("/ask", json={"question": case.question})
            assert resp.status_code == 200
            data = resp.json()
            assert data["docs_version"] == version
            assert data["source_revision"] == version
            assert data["fault_mode"] == "none"
            assert data["retrieved_chunks"]
            top_chunk = data["retrieved_chunks"][0]
            assert set(top_chunk.keys()) == {"source_file", "heading", "content", "score"}
            assert top_chunk["source_file"] == case.source_doc
            _assert_case_matches_response(case, data)


def test_request_body_docs_version_override() -> None:
    """Request body docs_version='v2' overrides a v1 server for that request."""
    with (
        _run_real_server(docs_version="v1", fault_mode="none") as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        r1 = client.post(
            "/ask",
            json={"question": "How many daily API requests are in the Free plan?"},
        )
        r2 = client.post(
            "/ask",
            json={
                "question": "How many daily API requests are in the Free plan?",
                "docs_version": "v2",
            },
        )
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert "100" in r1.json()["answer"]
    assert "500" in r2.json()["answer"]
    assert r2.json()["docs_version"] == "v2"
    assert r2.json()["source_revision"] == "v2"


def test_stale_pricing_on_v2_fails_only_free_pricing_case() -> None:
    """fault_mode=stale_pricing returns 100 on Free pricing while non-pricing v2 cases pass."""
    ds_v2 = _load_dataset("v2")
    with (
        _run_real_server(docs_version="v2", fault_mode="stale_pricing") as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        for case in ds_v2.cases:
            resp = client.post("/ask", json={"question": case.question})
            assert resp.status_code == 200
            data = resp.json()
            assert data["docs_version"] == "v2"
            assert data["fault_mode"] == "stale_pricing"
            if case.id == "cp-01":
                assert "100" in data["answer"]
                assert "500" not in data["answer"]
            else:
                _assert_case_matches_response(case, data)


def test_all_fault_modes_and_precedence() -> None:
    """Verify none, wrong_fact, missing_citation, empty_answer, high_latency, http_500."""
    ds_v1 = _load_dataset("v1")
    with (
        _run_real_server(
            docs_version="v1", fault_mode="none", latency_delay_s=0.12
        ) as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        # 1. missing_citation via header
        r_miss = client.post(
            "/ask",
            json={"question": ds_v1.cases[0].question},
            headers={"X-Fault-Mode": "missing_citation"},
        )
        assert r_miss.status_code == 200
        assert r_miss.json()["sources"] == []
        assert r_miss.json()["answer"].strip() != ""
        assert r_miss.json()["fault_mode"] == "missing_citation"

        # 2. wrong_fact via body overrides X-Fault-Mode header
        r_wrong = client.post(
            "/ask",
            json={
                "question": ds_v1.cases[0].question,
                "fault_mode": "wrong_fact",
            },
            headers={"X-Fault-Mode": "none"},
        )
        assert r_wrong.status_code == 200
        wrong_answer = r_wrong.json()["answer"]
        assert wrong_answer.strip() != ""
        assert "100" not in wrong_answer
        assert r_wrong.json()["fault_mode"] == "wrong_fact"

        # 3. empty_answer via body
        r_empty = client.post(
            "/ask",
            json={
                "question": ds_v1.cases[0].question,
                "fault_mode": "empty_answer",
            },
        )
        assert r_empty.status_code == 200
        assert r_empty.json()["answer"] == ""
        assert r_empty.json()["fault_mode"] == "empty_answer"

        # 4. high_latency via header
        t0 = time.monotonic()
        r_lat = client.post(
            "/ask",
            json={"question": ds_v1.cases[0].question},
            headers={"X-Fault-Mode": "high_latency"},
        )
        elapsed = time.monotonic() - t0
        assert r_lat.status_code == 200
        assert elapsed >= 0.10
        assert r_lat.json()["fault_mode"] == "high_latency"

        # 5. http_500 via body and header
        r_500_body = client.post(
            "/ask",
            json={"question": ds_v1.cases[0].question, "fault_mode": "http_500"},
        )
        r_500_hdr = client.post(
            "/ask",
            json={"question": ds_v1.cases[0].question},
            headers={"X-Fault-Mode": "http_500"},
        )
        assert r_500_body.status_code == 500
        assert r_500_hdr.status_code == 500


def test_validation_and_edge_inputs_on_real_server() -> None:
    """Validate 422 errors, zero-overlap fallback, and 5000-char Unicode handling."""
    with (
        _run_real_server(docs_version="v1", fault_mode="none") as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        for bad_payload in ({"question": ""}, {"question": "   \t\n  "}, {}):
            resp = client.post("/ask", json=bad_payload)
            assert resp.status_code == 422

        assert (
            client.post(
                "/ask", json={"question": "Free plan?", "docs_version": "v99"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/ask", json={"question": "Free plan?", "fault_mode": "bogus"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/ask",
                json={"question": "Free plan?"},
                headers={"X-Fault-Mode": "bogus"},
            ).status_code
            == 422
        )

        # Zero lexical overlap returns 200 with empty chunks & sources
        r_zero = client.post(
            "/ask", json={"question": "xylophone quantum banana"}
        )
        assert r_zero.status_code == 200
        z_data = r_zero.json()
        assert z_data["retrieved_chunks"] == []
        assert z_data["sources"] == []
        assert isinstance(z_data["answer"], str)
        assert z_data["answer"].strip() != ""

        # 5000-char Unicode/emoji question
        long_q = "What is the CloudPulse Free plan limit? " + ("émoji 🚀 café " * 400)
        assert len(long_q) >= 5000
        r_long = client.post("/ask", json={"question": long_q})
        assert r_long.status_code == 200
        assert "100" in r_long.json()["answer"]


def test_retriever_edge_cases_and_deterministic_tie_breaking(tmp_path: Path) -> None:
    """MarkdownRetriever handles missing/empty/non-md dirs and breaks ties deterministically."""
    missing_ret = MarkdownRetriever(tmp_path / "does_not_exist")
    assert missing_ret.retrieve("pricing") == []

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert MarkdownRetriever(empty_dir).retrieve("pricing") == []

    non_md_dir = tmp_path / "non_md"
    non_md_dir.mkdir()
    (non_md_dir / "notes.txt").write_text("Free plan 100 requests", encoding="utf-8")
    (non_md_dir / "config.json").write_text('{"free": 100}', encoding="utf-8")
    assert MarkdownRetriever(non_md_dir).retrieve("free requests") == []

    tie_dir = tmp_path / "ties"
    tie_dir.mkdir()
    (tie_dir / "b_doc.md").write_text("# Doc\n## Section\nalpha beta gamma\n", encoding="utf-8")
    (tie_dir / "a_doc.md").write_text("# Doc\n## Section\nalpha beta gamma\n", encoding="utf-8")
    tie_ret = MarkdownRetriever(tie_dir)
    assert tie_ret.retrieve("alpha", top_k=0) == []
    assert tie_ret.retrieve("the and or") == []
    results = tie_ret.retrieve("alpha beta", top_k=2)
    assert [c.source_file for c in results] == ["a_doc.md", "b_doc.md"]
    assert results == tie_ret.retrieve("alpha beta", top_k=2)


def test_ollama_mode_surfaces_errors_and_calls_local_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ollama mode returns >=500 when unreachable/malformed and works with local HTTP stub."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    with (
        _run_real_server(
            docs_version="v1", generator_mode="ollama", fault_mode="none"
        ) as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        err_resp = client.post(
            "/ask", json={"question": "How many daily requests in Free plan?"}
        )
        assert err_resp.status_code >= 500

    with _run_ollama_stub(status_code=503) as (stub_url, _):
        monkeypatch.setenv("OLLAMA_BASE_URL", stub_url)
        with (
            _run_real_server(
                docs_version="v1", generator_mode="ollama", fault_mode="none"
            ) as base_url,
            httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
        ):
            bad_status_resp = client.post(
                "/ask", json={"question": "Free plan daily requests?"}
            )
            assert bad_status_resp.status_code >= 500

    with _run_ollama_stub(status_code=200, raw_body=b"not-json") as (stub_url, _):
        monkeypatch.setenv("OLLAMA_BASE_URL", stub_url)
        with (
            _run_real_server(
                docs_version="v1", generator_mode="ollama", fault_mode="none"
            ) as base_url,
            httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
        ):
            bad_json_resp = client.post(
                "/ask", json={"question": "Free plan daily requests?"}
            )
            assert bad_json_resp.status_code >= 500

    with _run_ollama_stub(
        answer_text="Stubbed Ollama: CloudPulse Free plan provides 100 daily API requests."
    ) as (stub_url, captured):
        monkeypatch.setenv("OLLAMA_BASE_URL", stub_url)
        monkeypatch.setenv("DOCGUARD_OLLAMA_MODEL", "qwen2.5:7b")
        with (
            _run_real_server(
                docs_version="v1", generator_mode="ollama", fault_mode="none"
            ) as base_url,
            httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
        ):
            ok_resp = client.post(
                "/ask", json={"question": "Free plan daily requests?"}
            )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert "100" in body["answer"]
        assert "pricing.md" in body["sources"]
        assert len(captured) == 1
        assert captured[0]["path"] == "/api/chat"
        assert captured[0]["payload"]["model"] == "qwen2.5:7b"
        assert captured[0]["payload"]["stream"] is False
        assert len(captured[0]["payload"]["messages"]) == 2


@pytest.mark.parametrize(
    ("version", "expected_limit"),
    [("v1", "100"), ("v2", "500")],
)
def test_paraphrase_free_calls_per_day_retrieves_free_plan(
    version: str,
    expected_limit: str,
) -> None:
    """Paraphrase 'how many free API calls per day' retrieves Free Plan over Pro Plan."""
    with (
        _run_real_server(docs_version=version, fault_mode="none") as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        resp = client.post(
            "/ask", json={"question": "how many free API calls per day"}
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["retrieved_chunks"]
    top = data["retrieved_chunks"][0]
    assert top["source_file"] == "pricing.md"
    assert top["heading"] == "Free Plan"
    assert expected_limit in data["answer"]
    assert "25,000" not in data["answer"]


def test_stale_pricing_does_not_hijack_pro_free_trial_queries() -> None:
    """stale_pricing triggers on Free Plan paraphrases without hijacking Pro free-trial queries."""
    with (
        _run_real_server(docs_version="v2", fault_mode="stale_pricing") as base_url,
        httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client,
    ):
        pro_resp = client.post(
            "/ask",
            json={"question": "Does the CloudPulse Pro plan include a free trial?"},
        )
        pro_detail_resp = client.post(
            "/ask",
            json={
                "question": (
                    "What is the monthly price of the Pro plan and does it include a "
                    "14-day free trial?"
                )
            },
        )
        free_para_resp = client.post(
            "/ask", json={"question": "how many free API calls per day"}
        )

    for resp in (pro_resp, pro_detail_resp):
        assert resp.status_code == 200
        ans = resp.json()["answer"]
        assert "Pro Plan" in ans
        assert "$49" in ans
        assert "25,000" in ans
        assert "100 daily" not in ans

    assert free_para_resp.status_code == 200
    assert "100" in free_para_resp.json()["answer"]
    assert "500" not in free_para_resp.json()["answer"]


def test_retriever_ignores_headings_inside_fenced_code_blocks(tmp_path: Path) -> None:
    """Markdown `#` lines inside backtick or tilde fenced blocks are not split as headings."""
    docs_dir = tmp_path / "fenced_docs"
    docs_dir.mkdir()
    (docs_dir / "install.md").write_text(
        "# Guide\n"
        "## Install\n"
        "Run the setup command:\n"
        "```bash\n"
        "# this is a bash comment\n"
        "## also a comment inside fence\n"
        "pip install example-pkg\n"
        "```\n"
        "\n"
        "~~~python\n"
        "# python comment in tilde fence\n"
        "print('hello')\n"
        "~~~\n",
        encoding="utf-8",
    )
    retriever = MarkdownRetriever(docs_dir)
    chunks = retriever.retrieve("bash comment pip install example", top_k=5)
    assert len(chunks) == 1
    assert chunks[0].heading == "Install"
    assert "# this is a bash comment" in chunks[0].content
    assert "# python comment in tilde fence" in chunks[0].content
