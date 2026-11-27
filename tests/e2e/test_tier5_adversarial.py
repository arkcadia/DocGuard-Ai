"""Tier 5 E2E & Adversarial Hardening tests (100% offline)."""

from __future__ import annotations

import json
import math
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from demo_assistant.app import create_app
from demo_assistant.generator import GeneratorError, generate_ollama_answer
from demo_assistant.retriever import MarkdownRetriever
from docguard.connector.http_client import AssistantResponse, SafeAssistantClient
from docguard.connector.security import SSRFError, validate_assistant_url
from docguard.engine.comparator import compare_reports
from docguard.evaluators.deterministic import evaluate_deterministic
from docguard.evaluators.metrics import compute_technical_metrics
from docguard.evaluators.semantic import evaluate_semantic
from docguard.llm.base import LLMMessage, LLMProviderError
from docguard.llm.fake import FakeLLMProvider
from docguard.llm.ollama import OllamaProvider
from docguard.models.dataset import Dataset, TestCase
from docguard.models.proposal import ProposalBatch
from docguard.models.report import (
    CaseResult,
    CaseVerdict,
    DeterministicResult,
    DiffReport,
    RunReport,
    SemanticResult,
)
from docguard.proposals.doc_diff import DocDiff
from docguard.proposals.generator import generate_proposals

from .conftest import (
    DATASETS_DIR,
    DEMO_DOCS_V1_DIR,
    DEMO_DOCS_V2_DIR,
    build_compare_cli_args,
    build_propose_cli_args,
    build_run_cli_args,
    invoke_cli_inproc,
    run_cli_subprocess,
    run_demo_assistant_server,
    run_ollama_stub,
)


@contextmanager
def _run_recording_http_server(
    *,
    answer: str = "OK",
) -> Iterator[tuple[int, list[dict[str, str]]]]:
    """Run an ephemeral local HTTP server recording received requests and Host headers."""
    hits: list[dict[str, str]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _reply(self, payload: dict[str, Any]) -> None:
            hits.append(
                {
                    "method": self.command,
                    "path": self.path,
                    "host": self.headers.get("Host", ""),
                }
            )
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._reply(
                {
                    "status": "ok",
                    "docs_version": "v1",
                    "source_revision": "v1",
                    "generator_mode": "template",
                    "fault_mode": "none",
                }
            )

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self._reply(
                {
                    "answer": answer,
                    "sources": ["pricing.md"],
                    "docs_version": "v1",
                    "source_revision": "v1",
                    "fault_mode": "none",
                    "retrieved_chunks": [],
                }
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _make_case_result(
    case_id: str,
    *,
    passed: bool = True,
    score: float = 0.90,
    source_revision: str = "v1",
    latency_ms: float = 15.0,
    error: str | None = None,
    semantic_error: str | None = None,
    estimated_tokens: int = 25,
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        question="Free plan daily limit?",
        source_doc="pricing.md",
        source_revision=source_revision,
        answer="500 daily requests.",
        sources=["pricing.md"],
        http_status=200,
        latency_ms=latency_ms,
        error=error,
        deterministic=DeterministicResult(passed=passed, score=score),
        semantic=SemanticResult(
            passed=passed,
            score=score,
            reasoning="ok",
            judge_model="fake",
            estimated_tokens=estimated_tokens,
            error=semantic_error,
        ),
        passed=passed,
        score=score,
    )


def _make_run_report(run_id: str, results: list[CaseResult]) -> RunReport:
    metrics = compute_technical_metrics(results)
    total = len(results)
    return RunReport(
        run_id=run_id,
        timestamp=datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC),
        dataset_name="tier5",
        dataset_version="1.0",
        source_revision="v1",
        target_url="http://127.0.0.1:8000",
        llm_model="fake",
        metrics=metrics,
        pass_rate=(metrics.passed_cases / total) if total else 0.0,
        overall_score=(sum(r.score for r in results) / total) if total else 0.0,
        results=results,
    )


# ---------------------------------------------------------------------------
# 1. SSRF Advanced Vectors & DNS Rebinding TOCTOU Defense
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocked_url", "allow_localhost"),
    [
        ("http://[::ffff:127.0.0.1]:8000", False),
        ("http://[::ffff:7f00:1]:8000", False),
        ("http://[0:0:0:0:0:0:0:1]:8000", False),
        ("http://localhost..:8000", False),
        ("http://[::ffff:169.254.169.254]/latest/meta-data/", True),
        ("http://[::ffff:10.0.0.1]:8000", True),
        ("http://[::ffff:100.64.0.1]:8000", True),
        ("http://[::ffff:0.0.0.0]:8000", True),
        ("http://2130706433:8000", True),
        ("http://0177.0.0.1:8000", True),
        ("http://0177.0000.0000.0001:8000", True),
        ("http://0x7f000001:8000", True),
        ("http://127.1:8000", True),
        ("http://0:8000", True),
        ("http://0.0.0.0:8000", True),
        ("http://[::]:8000", True),
        ("http://100.64.0.1:8000", True),
        ("http://100.127.255.254:8000", True),
        ("http://[64:ff9b::169.254.169.254]/", True),
        ("http://[64:ff9b::7f00:1]/", True),
        ("http://[64:ff9b:1::1]/", True),
        ("http://[2001:0000:4136:e378:8000:63bf:5601:5601]/", True),
        ("http://[2002:7f00:0001::1]/", True),
        ("http://[fe80::1%eth0]/", True),
        ("http://[fe80::1%25eth0]/", True),
    ],
)
def test_t5_ssrf_blocks_advanced_ip_and_hostname_vectors(
    blocked_url: str,
    allow_localhost: bool,
) -> None:
    """Advanced SSRF IP encodings, tunnels, zone IDs, and localhost.. are blocked."""
    with pytest.raises(SSRFError):
        validate_assistant_url(
            blocked_url,
            allow_localhost=allow_localhost,
            resolve_dns=False,
        )


def test_t5_ssrf_fragment_with_at_is_stripped_while_userinfo_is_blocked() -> None:
    """Fragment containing '@' is stripped cleanly; authority '@' raises SSRFError."""
    normalized = validate_assistant_url(
        "http://93.184.216.34/ask#user@127.0.0.1",
        allow_localhost=False,
        resolve_dns=False,
    )
    assert normalized == "http://93.184.216.34/ask"

    with pytest.raises(SSRFError):
        validate_assistant_url(
            "http://user@127.0.0.1/ask#frag",
            allow_localhost=True,
            resolve_dns=False,
        )


@pytest.mark.parametrize("status_code", [301, 302, 307, 308])
def test_t5_safe_client_health_and_ask_block_redirects_zero_target_hits(
    status_code: int,
) -> None:
    """SafeAssistantClient.health() and .ask() block 3xx redirects with 0 target hits."""
    with _run_recording_http_server() as (target_port, target_hits):
        target_location = f"http://127.0.0.1:{target_port}/secret"

        class _RedirectHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_redir(self) -> None:
                self.send_response(status_code)
                self.send_header("Location", target_location)
                self.end_headers()

            def do_GET(self) -> None:
                self._send_redir()

            def do_POST(self) -> None:
                self._send_redir()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        redir_port = int(srv.server_address[1])
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with SafeAssistantClient(
                f"http://127.0.0.1:{redir_port}",
                allow_localhost=True,
            ) as client:
                with pytest.raises(SSRFError):
                    client.health()
                ask_resp = client.ask("Trigger redirect")
                assert ask_resp.http_status == status_code
                assert ask_resp.error is not None
                assert "redirect" in ask_resp.error.lower()
                assert target_hits == []
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=3.0)


def test_t5_safe_client_blocks_dns_rebinding_toctou_before_tcp_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DNS flipping from public IP at __init__ to loopback at connect_tcp raises SSRFError."""
    with _run_recording_http_server(answer="SECRET_METADATA") as (port, hits):
        dns_calls = 0

        def _rebinding_getaddrinfo(
            host: str,
            lookup_port: Any,
            family: int = 0,
            type: int = 0,
            proto: int = 0,
            flags: int = 0,
        ) -> list[tuple[Any, ...]]:
            nonlocal dns_calls
            dns_calls += 1
            ip = "93.184.216.34" if dns_calls == 1 else "127.0.0.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(lookup_port or 0)))]

        monkeypatch.setattr(socket, "getaddrinfo", _rebinding_getaddrinfo)

        with SafeAssistantClient(
            f"http://toctou.example.com:{port}",
            allow_localhost=False,
            resolve_dns=True,
        ) as client:
            with pytest.raises(SSRFError):
                client.ask("Read metadata")
            with pytest.raises(SSRFError):
                client.health()

        assert hits == []
        assert dns_calls >= 2


def test_t5_safe_client_pins_single_dns_lookup_and_preserves_host_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """connect_tcp resolves once per request, pins the validated IP, and keeps Host header."""
    with _run_recording_http_server(answer="PINNED_OK") as (port, hits):
        dns_calls = 0

        def _pinning_getaddrinfo(
            host: str,
            lookup_port: Any,
            family: int = 0,
            type: int = 0,
            proto: int = 0,
            flags: int = 0,
        ) -> list[tuple[Any, ...]]:
            nonlocal dns_calls
            dns_calls += 1
            # Call 1 (__init__) and Call 2 (connect_tcp for health) return 127.0.0.1.
            # Any hypothetical extra getaddrinfo inside the same connect would flip to metadata!
            if dns_calls <= 2:
                return [
                    (
                        socket.AF_INET,
                        socket.SOCK_STREAM,
                        socket.IPPROTO_TCP,
                        "",
                        ("127.0.0.1", int(lookup_port or 0)),
                    )
                ]
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("169.254.169.254", int(lookup_port or 0)),
                )
            ]

        monkeypatch.setattr(socket, "getaddrinfo", _pinning_getaddrinfo)

        with SafeAssistantClient(
            f"http://pinned.example.com:{port}",
            allow_localhost=True,
            resolve_dns=True,
        ) as client:
            health = client.health()
            assert health["status"] == "ok"
            # Only 2 DNS lookups total (1 at __init__, 1 inside connect_tcp — no TOCTOU 3rd call).
            assert dns_calls == 2
            assert len(hits) == 1
            assert hits[0]["host"] == f"pinned.example.com:{port}"

            # On next request, DNS flips to metadata IP -> blocked immediately with 0 extra hits.
            with pytest.raises(SSRFError):
                client.ask("Should block flipped DNS on next request")
            assert len(hits) == 1


# ---------------------------------------------------------------------------
# 2. Hostile Proxy Isolation
# ---------------------------------------------------------------------------


def test_t5_proxy_isolation_ollama_provider_and_demo_assistant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OllamaProvider and demo_assistant ignore hostile HTTP_PROXY/HTTPS_PROXY/ALL_PROXY."""
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")

    with run_ollama_stub(response_content="Proxy-isolated Ollama response.") as stub:
        monkeypatch.setenv("OLLAMA_BASE_URL", stub.base_url)

        provider = OllamaProvider()
        llm_resp = provider.generate([LLMMessage(role="user", content="Hello")])
        assert llm_resp.content == "Proxy-isolated Ollama response."

        gen_res = generate_ollama_answer("Free plan?", [])
        assert gen_res.answer == "Proxy-isolated Ollama response."

        with (
            run_demo_assistant_server(
                docs_version="v1", generator_mode="ollama", fault_mode="none"
            ) as assistant_url,
            SafeAssistantClient(assistant_url, allow_localhost=True) as client,
        ):
            ask_resp = client.ask("How many daily requests are in the Free plan?")
            assert ask_resp.http_status == 200
            assert ask_resp.error is None
            assert ask_resp.answer == "Proxy-isolated Ollama response."


def test_t5_proxy_isolation_cli_run_and_propose_without_fake_llm(
    tmp_path: Path,
) -> None:
    """CLI `docguard run` and `docguard propose` (real Ollama stub) bypass hostile proxies."""
    run_out = tmp_path / "proxy_run.json"
    prop_out = tmp_path / "proxy_props.json"

    with (
        run_demo_assistant_server(docs_version="v1", fault_mode="none") as assistant_url,
        run_ollama_stub() as stub,
    ):
        hostile_env = {
            "OLLAMA_BASE_URL": stub.base_url,
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        }
        run_proc = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v1.json",
                target=assistant_url,
                output=run_out,
                allow_localhost=True,
                fake_llm=False,
            ),
            env=hostile_env,
        )
        assert run_proc.returncode == 0, run_proc.stdout + "\n" + run_proc.stderr
        report = RunReport.model_validate_json(run_out.read_text(encoding="utf-8"))
        assert report.metrics.error_count == 0
        assert report.pass_rate == 1.0
        assert len(stub.requests) == 15

        prop_proc = run_cli_subprocess(
            build_propose_cli_args(
                base_dir=DEMO_DOCS_V1_DIR,
                head_dir=DEMO_DOCS_V2_DIR,
                output=prop_out,
                fake_llm=False,
            ),
            env=hostile_env,
        )
        assert prop_proc.returncode == 0, prop_proc.stdout + "\n" + prop_proc.stderr
        assert prop_out.exists()
        assert len(stub.requests) == 16


# ---------------------------------------------------------------------------
# 3. Demo Assistant Hardening
# ---------------------------------------------------------------------------


def test_t5_markdown_retriever_skips_binary_and_indexes_uppercase_md(
    tmp_path: Path,
) -> None:
    """MarkdownRetriever skips non-UTF-8 .md files cleanly and indexes uppercase .MD."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "corrupt.md").write_bytes(b"\xff\xfe\x00\x01\x80\x99")
    (docs_dir / "PRICING.MD").write_text(
        "# Pricing\n\n## Free Plan\nThe Free plan includes 500 daily requests.\n",
        encoding="utf-8",
    )

    retriever = MarkdownRetriever(docs_dir)
    chunks = retriever.retrieve("Free plan 500 daily requests", top_k=3)
    assert len(chunks) == 1
    assert chunks[0].source_file == "PRICING.MD"
    assert "500" in chunks[0].content


@pytest.mark.parametrize("bad_env", ["nan", "inf", "-inf", "-5"])
def test_t5_demo_assistant_rejects_non_finite_env_latency(
    monkeypatch: pytest.MonkeyPatch,
    bad_env: str,
) -> None:
    """DEMO_ASSISTANT_LATENCY_MS rejects nan, inf, -inf, and negative values."""
    monkeypatch.setenv("DEMO_ASSISTANT_LATENCY_MS", bad_env)
    with pytest.raises(ValueError, match="latency_delay_s"):
        create_app(docs_version="v1")


def test_t5_demo_assistant_rejects_bool_and_non_finite_kwarg_latency() -> None:
    """create_app rejects bool, nan, inf, and negative latency_delay_s."""
    bool_val: Any = True
    for bad_val in (bool_val, float("nan"), float("inf"), float("-inf"), -0.1):
        with pytest.raises(ValueError, match="latency_delay_s"):
            create_app(docs_version="v1", latency_delay_s=bad_val)


def test_t5_generate_ollama_answer_whitespace_env_and_strict_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generate_ollama_answer strips whitespace env vars and rejects NaN/Infinity JSON."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "   ")
    monkeypatch.setenv("DOCGUARD_OLLAMA_MODEL", "   ")
    # Blank OLLAMA_BASE_URL falls back to http://localhost:11434; verify error message uses fallback
    with pytest.raises(GeneratorError) as exc_info:
        generate_ollama_answer("Free plan?", [], timeout=0.2)
    assert "http://localhost:11434" in str(exc_info.value)

    class _NaNHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            body = (
                b'{"model":"qwen2.5:7b","message":{"role":"assistant","content":"ok"},'
                b'"eval_count":NaN}'
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _NaNHandler)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(GeneratorError, match="invalid JSON"):
            generate_ollama_answer(
                "Free plan?",
                [],
                base_url=f"http://127.0.0.1:{port}",
            )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 4. Evaluators, Metrics, Engine & LLM Resilience
# ---------------------------------------------------------------------------


def test_t5_evaluate_deterministic_exact_max_latency_ms_boundary() -> None:
    """evaluate_deterministic treats latency_ms == max_latency_ms as passing (<=)."""
    case = TestCase(
        id="lat-exact",
        question="Free limit?",
        expected_answer="500 requests.",
        source_doc="pricing.md",
        source_revision="v2",
        max_latency_ms=100.0,
    )
    ok_resp = AssistantResponse(answer="500 requests.", http_status=200, latency_ms=100.0)
    over_resp = AssistantResponse(answer="500 requests.", http_status=200, latency_ms=100.01)

    assert evaluate_deterministic(case, ok_resp).passed is True
    over_res = evaluate_deterministic(case, over_resp)
    assert over_res.passed is False
    assert any("max_latency_ms" in f for f in over_res.failures)


def test_t5_compute_technical_metrics_single_case_n1() -> None:
    """compute_technical_metrics handles n=1 cleanly with and without SemanticResult.error."""
    clean_metrics = compute_technical_metrics(
        [_make_case_result("c1", passed=True, latency_ms=42.5, estimated_tokens=30)]
    )
    assert clean_metrics.total_cases == 1
    assert clean_metrics.passed_cases == 1
    assert clean_metrics.failed_cases == 0
    assert clean_metrics.error_count == 0
    assert clean_metrics.error_rate == 0.0
    assert clean_metrics.latency_p50_ms == 42.5
    assert clean_metrics.latency_p95_ms == 42.5
    assert clean_metrics.total_estimated_tokens == 30

    err_metrics = compute_technical_metrics(
        [
            _make_case_result(
                "c1",
                passed=False,
                latency_ms=88.0,
                semantic_error="judge timeout",
                estimated_tokens=0,
            )
        ]
    )
    assert err_metrics.total_cases == 1
    assert err_metrics.passed_cases == 0
    assert err_metrics.failed_cases == 1
    assert err_metrics.error_count == 1
    assert err_metrics.error_rate == 1.0
    assert err_metrics.latency_p50_ms == 88.0
    assert err_metrics.latency_p95_ms == 88.0


def test_t5_compare_reports_exact_threshold_and_duplicate_case_id_rejection() -> None:
    """compare_reports honors IEEE-754 exact threshold 0.90->0.75 and rejects duplicate IDs."""
    base = _make_run_report("b", [_make_case_result("cp-01", passed=True, score=0.90)])
    exact_cand = _make_run_report("c-eq", [_make_case_result("cp-01", passed=True, score=0.75)])
    drop_cand = _make_run_report("c-drop", [_make_case_result("cp-01", passed=True, score=0.7499)])

    exact_diff = compare_reports(base, exact_cand, score_drop_threshold=0.15)
    assert exact_diff.has_true_regression is False
    assert exact_diff.case_diffs[0].verdict == CaseVerdict.UNCHANGED_PASS

    drop_diff = compare_reports(base, drop_cand, score_drop_threshold=0.15)
    assert drop_diff.has_true_regression is True
    assert drop_diff.case_diffs[0].verdict == CaseVerdict.TRUE_REGRESSION

    dup_cand = _make_run_report(
        "c-dup",
        [
            _make_case_result("cp-01", passed=False, score=0.10),
            _make_case_result("cp-01", passed=True, score=0.95),
        ],
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        compare_reports(base, dup_cand)

    dup_base = _make_run_report(
        "b-dup",
        [
            _make_case_result("cp-01", passed=True, score=0.90),
            _make_case_result("cp-01", passed=True, score=0.95),
        ],
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        compare_reports(dup_base, exact_cand)


def test_t5_fake_llm_exhausted_queue_and_proposal_keyword_collision() -> None:
    """Exhausted queue falls back cleanly; 'proposals' in TestCase does not collide."""
    llm_queue = FakeLLMProvider(responses=["only-one"], default_response=None)
    first = llm_queue.generate([LLMMessage(role="user", content="hello")])
    second = llm_queue.generate([LLMMessage(role="user", content="hello again")])
    assert first.content == "only-one"
    assert second.content == "FakeLLMProvider default response."

    case = TestCase(
        id="cp-prop-collision",
        question="How do I generate test proposals and inspect change_type / proposal_id?",
        expected_answer="Use docguard propose to generate test proposals from markdown diff.",
        source_doc="cli.md",
        source_revision="v1",
    )
    resp = AssistantResponse(
        answer="Use docguard propose to generate test proposals.",
        sources=["cli.md"],
        http_status=200,
    )
    sem_res = evaluate_semantic(case, resp, FakeLLMProvider())
    assert sem_res.error is None
    assert sem_res.passed is True
    assert sem_res.score > 0.7


@pytest.mark.parametrize(
    "nan_body",
    [
        b'{"model":"qwen2.5:7b","message":{"role":"assistant","content":"ok"},"eval_count":NaN}',
        b'{"model":"qwen2.5:7b","message":{"role":"assistant","content":"ok"},"eval_count":Infinity}',
        b'{"model":"qwen2.5:7b","message":{"role":"assistant","content":"ok"},"eval_count":-Infinity}',
    ],
)
def test_t5_ollama_provider_rejects_non_strict_json_constants(nan_body: bytes) -> None:
    """OllamaProvider rejects NaN, Infinity, and -Infinity in JSON responses."""
    provider = OllamaProvider(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=nan_body))
    )
    with pytest.raises(LLMProviderError, match="invalid JSON"):
        provider.generate([LLMMessage(role="user", content="hi")])


@pytest.mark.parametrize("status_code", [301, 302, 307, 308])
def test_t5_ollama_provider_rejects_3xx_redirects(status_code: int) -> None:
    """OllamaProvider rejects 3xx responses with LLMProviderError instead of JSON parse failure."""
    provider = OllamaProvider(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                status_code,
                headers={"Location": "http://169.254.169.254/"},
            )
        )
    )
    with pytest.raises(LLMProviderError, match=f"HTTP {status_code}"):
        provider.generate([LLMMessage(role="user", content="hi")])


@pytest.mark.parametrize(
    "bad_temp",
    [math.nan, math.inf, -math.inf, -0.1, True],
)
def test_t5_ollama_provider_rejects_invalid_temperature(bad_temp: Any) -> None:
    """OllamaProvider raises LLMProviderError on non-finite, negative, or bool temperature."""
    provider = OllamaProvider(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"message": {"content": "ok"}})
        )
    )
    with pytest.raises(LLMProviderError, match="temperature"):
        provider.generate([LLMMessage(role="user", content="hi")], temperature=bad_temp)


def test_t5_semantic_eval_multiple_fenced_blocks_and_string_false() -> None:
    """evaluate_semantic skips earlier fenced JSON list and parses 'passed': 'false' as False."""
    case = TestCase(
        id="sem-edge",
        question="Free limit?",
        expected_answer="500 daily requests.",
        source_doc="pricing.md",
        source_revision="v2",
    )
    resp = AssistantResponse(answer="500 daily requests.", sources=["pricing.md"], http_status=200)

    multi_fence = (
        "Checklist:\n"
        "```json\n"
        '["checked quota", "checked source"]\n'
        "```\n"
        "Verdict:\n"
        "```json\n"
        '{"passed": true, "score": 0.9, "reasoning": "Accurate"}\n'
        "```"
    )
    res_multi = evaluate_semantic(case, resp, FakeLLMProvider(responses=[multi_fence]))
    assert res_multi.error is None
    assert res_multi.passed is True
    assert res_multi.score == pytest.approx(0.9)

    str_false = '{"passed": "false", "score": 0.95, "reasoning": "Incorrect entity"}'
    res_false = evaluate_semantic(case, resp, FakeLLMProvider(responses=[str_false]))
    assert res_false.error is None
    assert res_false.passed is False
    assert res_false.score == pytest.approx(0.95)


def test_t5_proposals_generator_prose_bracket_and_duplicate_id_dedup() -> None:
    """generate_proposals skips '[1]' in prose and deduplicates duplicate proposal_ids."""
    diffs = [
        DocDiff(
            source_file="pricing.md",
            change_type="modified",
            section="Free Plan",
            diff_text="- 100\n+ 500",
            diff_excerpt="- 100\n+ 500",
        )
    ]
    llm_output = "See reference [1]: " + json.dumps(
        {
            "proposals": [
                {
                    "proposal_id": "prop-dup",
                    "source_file": "pricing.md",
                    "change_type": "modified",
                    "question": "What is the Free plan daily limit?",
                    "expected_answer": "500 daily requests.",
                    "required_keywords": ["500"],
                    "rationale": "First proposal.",
                },
                {
                    "proposal_id": "prop-dup",
                    "source_file": "pricing.md",
                    "change_type": "modified",
                    "question": "How many daily API calls are in Free?",
                    "expected_answer": "500 calls per day.",
                    "required_keywords": ["500"],
                    "rationale": "Second proposal with duplicate ID.",
                },
                {
                    "proposal_id": "prop-dup",
                    "source_file": "pricing.md",
                    "change_type": "modified",
                    "question": "Does Free include 500 daily requests?",
                    "expected_answer": "Yes, 500 daily requests.",
                    "required_keywords": ["500"],
                    "rationale": "Third proposal with duplicate ID.",
                },
            ]
        }
    )
    batch = generate_proposals(
        diffs,
        FakeLLMProvider(responses=[llm_output]),
        source_revision="v2",
    )
    ids = [p.proposal_id for p in batch.proposals]
    assert ids == ["prop-dup", "prop-dup-2", "prop-dup-3"]

    # Must convert cleanly into Dataset without duplicate-ID ValidationError
    ds = Dataset(
        name="deduped-proposals",
        version="2.0",
        source_revision=batch.source_revision,
        cases=[
            TestCase(
                id=p.proposal_id,
                question=p.question,
                expected_answer=p.expected_answer,
                source_doc=p.source_file,
                source_revision=p.source_revision,
                required_keywords=p.required_keywords,
                expected_sources=p.expected_sources,
            )
            for p in batch.proposals
        ],
    )
    assert len(ds.cases) == 3


def test_t5_cli_fail_escapes_rich_markup_tokens(tmp_path: Path) -> None:
    """_fail() escapes Rich markup brackets so error details are printed verbatim."""
    tricky_path = tmp_path / "missing_[b]bold[/b]_[/red]file.json"
    res = invoke_cli_inproc(
        [
            "run",
            "--dataset",
            str(tricky_path),
            "--target",
            "http://127.0.0.1:8000",
            "--allow-localhost",
            "--no-semantic",
        ]
    )
    assert res.exit_code != 0
    combined = (res.stdout or "") + (getattr(res, "stderr", "") or "")
    assert "[b]bold[/b]" in combined
    assert "[/red]file.json" in combined


def test_t5_cli_run_escapes_rich_markup_in_http_error_and_report_fields(
    tmp_path: Path,
) -> None:
    """`docguard run` escapes Rich markup in HTTP errors/metadata and writes --output."""

    class _Error500Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            body = json.dumps({"detail": "Parser error near [/red] token"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ds_path = tmp_path / "markup_dataset.json"
    out_path = tmp_path / "run_report.json"
    ds = Dataset(
        name="ds[/bold]1",
        version="1.0[/cyan]",
        source_revision="rev[/cyan]1",
        cases=[
            TestCase(
                id="case[/cyan]1",
                question="What is the Free plan limit?",
                expected_answer="500 daily requests.",
                source_doc="pricing.md",
                source_revision="rev[/cyan]1",
            )
        ],
    )
    ds_path.write_text(ds.model_dump_json(indent=2), encoding="utf-8")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Error500Handler)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        res = invoke_cli_inproc(
            build_run_cli_args(
                dataset=ds_path,
                target=f"http://127.0.0.1:{port}",
                output=out_path,
                allow_localhost=True,
                fake_llm=False,
                no_semantic=True,
            ),
            env={"COLUMNS": "240"},
        )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)

    assert res.exit_code == 0, res.stdout + getattr(res, "stderr", "")
    assert res.exception is None
    assert out_path.exists()

    report = RunReport.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert len(report.results) == 1
    assert report.results[0].http_status == 500
    assert report.results[0].error is not None
    assert "Parser error near [/red] token" in report.results[0].error

    normalized_out = " ".join((res.stdout or "").split())
    assert "ds[/bold]1" in normalized_out
    assert "1.0[/cyan]" in normalized_out
    assert "rev[/cyan]1" in normalized_out
    assert "case[/cyan]1" in normalized_out
    assert "Parser error near [/red] token" in normalized_out


def test_t5_cli_compare_escapes_rich_markup_in_ids_and_reasons(
    tmp_path: Path,
) -> None:
    """`docguard compare` escapes Rich markup in run_id, case_id, and source_revision."""
    base_path = tmp_path / "base.json"
    evo_cand_path = tmp_path / "cand_evo.json"
    reg_cand_path = tmp_path / "cand_reg.json"
    evo_out_path = tmp_path / "diff_evo.json"
    reg_out_path = tmp_path / "diff_reg.json"

    base_report = _make_run_report(
        "base[/red]1",
        [_make_case_result("cp[/bold]1", passed=True, score=0.95, source_revision="rev[/red]1")],
    )
    evo_report = _make_run_report(
        "cand[/cyan]2",
        [_make_case_result("cp[/bold]1", passed=False, score=0.20, source_revision="rev[/bold]2")],
    )
    reg_report = _make_run_report(
        "cand[/red]3",
        [_make_case_result("cp[/bold]1", passed=False, score=0.20, source_revision="rev[/red]1")],
    )

    base_path.write_text(base_report.model_dump_json(indent=2), encoding="utf-8")
    evo_cand_path.write_text(evo_report.model_dump_json(indent=2), encoding="utf-8")
    reg_cand_path.write_text(reg_report.model_dump_json(indent=2), encoding="utf-8")

    evo_res = invoke_cli_inproc(
        build_compare_cli_args(baseline=base_path, candidate=evo_cand_path, output=evo_out_path),
        env={"COLUMNS": "240"},
    )
    assert evo_res.exit_code == 0, evo_res.stdout + getattr(evo_res, "stderr", "")
    assert evo_res.exception is None
    assert evo_out_path.exists()
    evo_diff = DiffReport.model_validate_json(evo_out_path.read_text(encoding="utf-8"))
    assert evo_diff.has_true_regression is False
    assert evo_diff.doc_evolutions == 1

    evo_stdout = " ".join((evo_res.stdout or "").split())
    assert "base[/red]1" in evo_stdout
    assert "cand[/cyan]2" in evo_stdout
    assert "cp[/bold]1" in evo_stdout
    assert "rev[/red]1" in evo_stdout
    assert "rev[/bold]2" in evo_stdout

    reg_res = invoke_cli_inproc(
        build_compare_cli_args(baseline=base_path, candidate=reg_cand_path, output=reg_out_path),
        env={"COLUMNS": "240"},
    )
    assert reg_res.exit_code == 1
    assert isinstance(reg_res.exception, SystemExit)
    assert reg_out_path.exists()
    reg_diff = DiffReport.model_validate_json(reg_out_path.read_text(encoding="utf-8"))
    assert reg_diff.has_true_regression is True
    assert reg_diff.true_regressions == 1

    reg_stdout = " ".join((reg_res.stdout or "").split())
    assert "base[/red]1" in reg_stdout
    assert "cand[/red]3" in reg_stdout
    assert "cp[/bold]1" in reg_stdout
    assert "rev[/red]1" in reg_stdout


def test_t5_cli_propose_escapes_rich_markup_in_proposal_fields(
    tmp_path: Path,
) -> None:
    """`docguard propose` escapes Rich markup in proposal fields and writes --output."""
    base_dir = tmp_path / "docs_v1"
    head_dir = tmp_path / "docs_v2"
    base_dir.mkdir()
    head_dir.mkdir()
    (base_dir / "guide[bold].md").write_text("# Guide\nOld limit: 100.\n", encoding="utf-8")
    (head_dir / "guide[bold].md").write_text("# Guide\nNew limit: 500.\n", encoding="utf-8")
    out_path = tmp_path / "proposals.json"

    stub_payload = json.dumps(
        {
            "proposals": [
                {
                    "proposal_id": "prop[/cyan]1",
                    "source_file": "a[/red].md",
                    "section": "Guide",
                    "change_type": "modified",
                    "source_revision": "rev[/bold]2",
                    "question": "How does [/bold] tag work?",
                    "expected_answer": "The limit is 500.",
                    "required_keywords": ["[/cyan]kw", "[bold]x[/bold]"],
                    "expected_sources": ["a[/red].md"],
                    "rationale": "Updated limit.",
                    "diff_excerpt": "- Old limit: 100.\n+ New limit: 500.",
                }
            ]
        }
    )

    with run_ollama_stub(response_content=stub_payload) as stub:
        res = invoke_cli_inproc(
            build_propose_cli_args(
                base_dir=base_dir,
                head_dir=head_dir,
                output=out_path,
                source_revision="rev[/bold]2",
                fake_llm=False,
            ),
            env={"OLLAMA_BASE_URL": stub.base_url, "COLUMNS": "240"},
        )

    assert res.exit_code == 0, res.stdout + getattr(res, "stderr", "")
    assert res.exception is None
    assert out_path.exists()

    batch = ProposalBatch.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert batch.source_revision == "rev[/bold]2"
    assert len(batch.proposals) == 1
    assert batch.proposals[0].proposal_id == "prop[/cyan]1"

    normalized_out = " ".join((res.stdout or "").split())
    assert "rev[/bold]2" in normalized_out
    assert "prop[/cyan]1" in normalized_out
    assert "a[/red].md" in normalized_out
    assert "How does [/bold] tag work?" in normalized_out
    assert "[/cyan]kw" in normalized_out
    assert "[bold]x[/bold]" in normalized_out


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:abc",
        "http://127.0.0.1:99999",
        "http://[::1",
        "http://127.0.0.1:0",
        "http://:11434",
        "http://127.0.0.1:11434/bad\npath",
    ],
)
def test_t5_ollama_provider_rejects_invalid_ports_and_malformed_urls(bad_url: str) -> None:
    """OllamaProvider fails fast with ValueError on invalid ports, hosts, or IPv6 URLs."""
    with pytest.raises(ValueError, match="Invalid Ollama base_url"):
        OllamaProvider(base_url=bad_url)


def test_t5_ollama_provider_generate_wraps_invalid_url_in_llm_provider_error() -> None:
    """OllamaProvider.generate wraps httpx.InvalidURL in LLMProviderError."""

    def raise_invalid_url(request: httpx.Request) -> httpx.Response:
        raise httpx.InvalidURL(f"bad url: {request.url}")

    provider = OllamaProvider(transport=httpx.MockTransport(raise_invalid_url))
    with pytest.raises(LLMProviderError, match="HTTP request failed"):
        provider.generate([LLMMessage(role="user", content="hello")])

    # Also verify defense-in-depth if _base_url is mutated to an invalid URL
    mutated = OllamaProvider(base_url="http://127.0.0.1:11434")
    mutated._base_url = "http://127.0.0.1:abc"
    with pytest.raises(LLMProviderError, match="HTTP request failed"):
        mutated.generate([LLMMessage(role="user", content="hello")])


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:abc",
        "http://127.0.0.1:99999",
        "http://[::1",
        "http://127.0.0.1:0",
        "ftp://localhost:11434",
        "http://:11434",
        "http://127.0.0.1:11434/bad\npath",
    ],
)
def test_t5_generate_ollama_answer_invalid_urls_raise_generator_error(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    """generate_ollama_answer raises GeneratorError (not InvalidURL/ValueError) on bad URLs."""
    with pytest.raises(GeneratorError, match="Invalid Ollama base URL"):
        generate_ollama_answer("Free plan?", [], base_url=bad_url)

    monkeypatch.setenv("OLLAMA_BASE_URL", bad_url)
    with pytest.raises(GeneratorError, match="Invalid Ollama base URL"):
        generate_ollama_answer("Free plan?", [])


@pytest.mark.parametrize("bad_url", ["http://127.0.0.1:abc", "http://[::1"])
def test_t5_cli_propose_and_run_invalid_ollama_url_exit_cleanly_code_2(
    tmp_path: Path,
    bad_url: str,
) -> None:
    """`docguard propose` and `docguard run` exit with code 2 cleanly on invalid OLLAMA_BASE_URL."""
    base_dir = tmp_path / "docs_v1"
    head_dir = tmp_path / "docs_v2"
    base_dir.mkdir()
    head_dir.mkdir()
    (base_dir / "pricing.md").write_text("# Pricing\nFree limit: 100.\n", encoding="utf-8")
    (head_dir / "pricing.md").write_text("# Pricing\nFree limit: 500.\n", encoding="utf-8")

    propose_res = invoke_cli_inproc(
        build_propose_cli_args(
            base_dir=base_dir,
            head_dir=head_dir,
            source_revision="v2",
            fake_llm=False,
        ),
        env={"OLLAMA_BASE_URL": bad_url},
    )
    assert propose_res.exit_code == 2
    assert isinstance(propose_res.exception, SystemExit)
    assert propose_res.exception.code == 2
    propose_out = (propose_res.stdout or "") + (getattr(propose_res, "stderr", "") or "")
    assert "Error:" in propose_out

    ds_path = tmp_path / "ds.json"
    ds = Dataset(
        name="bad-ollama-url",
        version="1.0",
        source_revision="v1",
        cases=[
            TestCase(
                id="c1",
                question="What is the Free plan limit?",
                expected_answer="100 daily requests.",
                source_doc="pricing.md",
                source_revision="v1",
            )
        ],
    )
    ds_path.write_text(ds.model_dump_json(indent=2), encoding="utf-8")

    run_res = invoke_cli_inproc(
        build_run_cli_args(
            dataset=ds_path,
            target="http://127.0.0.1:1",
            allow_localhost=True,
            fake_llm=False,
            no_semantic=False,
        ),
        env={"OLLAMA_BASE_URL": bad_url},
    )
    assert run_res.exit_code == 2
    assert isinstance(run_res.exception, SystemExit)
    assert run_res.exception.code == 2
    run_out = (run_res.stdout or "") + (getattr(run_res, "stderr", "") or "")
    assert "Error:" in run_out


@pytest.mark.parametrize("bad_url", ["http://127.0.0.1:abc", "http://[::1"])
def test_t5_demo_assistant_ollama_mode_invalid_url_returns_502(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    """Real demo_assistant POST /ask returns HTTP 502 (not 500) on invalid OLLAMA_BASE_URL."""
    monkeypatch.setenv("OLLAMA_BASE_URL", bad_url)
    with run_demo_assistant_server(docs_version="v1", generator_mode="ollama") as base_url:
        resp = httpx.post(
            f"{base_url}/ask",
            json={"question": "What is the free plan limit?"},
            timeout=5.0,
            trust_env=False,
        )
    assert resp.status_code == 502
    assert "Invalid Ollama base URL" in resp.json()["detail"]
