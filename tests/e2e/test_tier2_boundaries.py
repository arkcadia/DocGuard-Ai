"""Tier 2 E2E tests: Boundary, Corner & Negative Cases (74 cases)."""

from __future__ import annotations

import importlib
import inspect
import json
import re
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from .conftest import (
    DATASETS_DIR,
    DEMO_DOCS_V1_DIR,
    DEMO_DOCS_V2_DIR,
    REPO_ROOT,
    SyncASGITransport,
    build_compare_cli_args,
    build_demo_cli_args,
    build_propose_cli_args,
    build_run_cli_args,
    clean_cli_env,
    create_demo_app,
    find_pricing_case,
    get_fake_llm_calls,
    get_python_bin,
    load_cloudpulse_dataset,
    make_assistant_response,
    make_fake_llm,
    pick_cli_flag,
    run_cli_subprocess,
    run_demo_subprocess,
    run_ollama_stub,
    run_redirect_server,
)


def _synthetic_report(
    run_id: str,
    rev: str,
    cases: list[tuple[str, bool, float, str]],
) -> Any:
    """Create a synthetic RunReport for boundary comparison tests."""
    from docguard.evaluators.metrics import compute_technical_metrics
    from docguard.models.report import CaseResult, DeterministicResult, RunReport

    results = [
        CaseResult(
            case_id=cid,
            question=f"Question {cid}",
            source_revision=case_rev,
            deterministic=DeterministicResult(passed=passed, score=score),
            passed=passed,
            score=score,
        )
        for cid, passed, score, case_rev in cases
    ]
    metrics = compute_technical_metrics(results)
    total = len(results)
    pass_rate = (sum(1 for r in results if r.passed) / total) if total else 0.0
    overall = (sum(r.score for r in results) / total) if total else 0.0
    return RunReport(
        run_id=run_id,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        dataset_name="cp",
        dataset_version="1.0",
        source_revision=rev,
        target_url="http://localhost:8000",
        llm_model="fake",
        metrics=metrics,
        pass_rate=pass_rate,
        overall_score=overall,
        results=results,
    )


# ---------------------------------------------------------------------------
# FA1: Packaging, CLI Entrypoint & Project Compliance (T2-FA1-01 .. T2-FA1-06)
# ---------------------------------------------------------------------------


def test_t2_fa1_01_cli_unknown_subcommand_fails() -> None:
    """T2-FA1-01: Unknown docguard subcommand exits non-zero with usage error."""
    proc = run_cli_subprocess(["unknown-cmd"])
    assert proc.returncode != 0
    combined = (proc.stdout + proc.stderr).lower()
    assert "no such command" in combined or "usage" in combined


def test_t2_fa1_02_ruff_check_passes_across_repo() -> None:
    """T2-FA1-02: ruff check . passes with zero lint errors."""
    ruff_bin = Path(get_python_bin()).parent / "ruff"
    cmd = [str(ruff_bin), "check", "."] if ruff_bin.exists() else [
        get_python_bin(), "-m", "ruff", "check", "."
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_t2_fa1_03_mypy_passes_src_and_demo_assistant() -> None:
    """T2-FA1-03: mypy src demo_assistant passes with zero type errors."""
    mypy_bin = Path(get_python_bin()).parent / "mypy"
    cmd = (
        [str(mypy_bin), "src", "demo_assistant"]
        if mypy_bin.exists()
        else [get_python_bin(), "-m", "mypy", "src", "demo_assistant"]
    )
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_t2_fa1_04_demo_assistant_openapi_has_no_forbidden_routes() -> None:
    """T2-FA1-04: OpenAPI exposes only /health and /ask (no auth/ui/mcp)."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res = client.get("/openapi.json")
    assert res.status_code == 200
    paths = set(res.json()["paths"].keys())
    assert "/health" in paths
    assert "/ask" in paths
    forbidden = {"/login", "/auth", "/admin", "/ui", "/webhook", "/mcp"}
    assert paths.isdisjoint(forbidden)


def test_t2_fa1_05_no_forbidden_imports_in_src_or_demo_assistant() -> None:
    """T2-FA1-05: Zero forbidden framework imports in src/ and demo_assistant/."""
    forbidden_re = re.compile(
        r"^\s*(?:import|from)\s+"
        r"(?:sqlalchemy|alembic|pgvector|psycopg|redis|celery|langgraph|mcp)\b",
        re.MULTILINE,
    )
    for root_dir in (REPO_ROOT / "src", REPO_ROOT / "demo_assistant"):
        for py_file in root_dir.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            assert not forbidden_re.search(text), (
                f"Forbidden import in {py_file}"
            )


def test_t2_fa1_06_unreachable_ollama_never_breaks_offline_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-FA1-06: OLLAMA_BASE_URL=http://127.0.0.1:1 still passes offline."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    ds = load_cloudpulse_dataset("v1")
    app = create_demo_app(docs_version="v1", fault_mode="none")
    llm = make_fake_llm(
        default_response=json.dumps(
            {"passed": True, "score": 0.9, "reasoning": "offline"}
        )
    )
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        report = run_evaluation(ds, client, llm=llm, use_semantic=True)
    assert report.metrics.total_cases == len(ds.cases)


# ---------------------------------------------------------------------------
# FA2: Core Pydantic Schemas (T2-FA2-01 .. T2-FA2-07)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_field",
    ["id", "question", "expected_answer"],
    ids=["T2-FA2-01-id", "T2-FA2-01-question", "T2-FA2-01-expected_answer"],
)
def test_t2_fa2_01_testcase_rejects_empty_required_strings(
    bad_field: str,
) -> None:
    """T2-FA2-01: Empty id, question, or expected_answer raises ValidationError."""
    from docguard.models.dataset import TestCase

    kwargs: dict[str, Any] = {
        "id": "tc-1",
        "question": "Q?",
        "expected_answer": "A.",
        "source_doc": "doc.md",
        "source_revision": "v1",
    }
    kwargs[bad_field] = ""
    with pytest.raises(ValidationError):
        TestCase(**kwargs)


@pytest.mark.parametrize(
    ("min_score", "max_lat"),
    [(-0.1, None), (1.01, None), (0.7, 0.0), (0.7, -5.0)],
    ids=[
        "T2-FA2-02-score-low",
        "T2-FA2-02-score-high",
        "T2-FA2-02-lat-zero",
        "T2-FA2-02-lat-neg",
    ],
)
def test_t2_fa2_02_testcase_rejects_out_of_range_bounds(
    min_score: float, max_lat: float | None
) -> None:
    """T2-FA2-02: Invalid min_semantic_score or max_latency_ms fails."""
    from docguard.models.dataset import TestCase

    with pytest.raises(ValidationError):
        TestCase(
            id="tc-bounds",
            question="Q?",
            expected_answer="A.",
            source_doc="doc.md",
            source_revision="v1",
            min_semantic_score=min_score,
            max_latency_ms=max_lat,
        )


def test_t2_fa2_03_dataset_rejects_duplicate_case_ids() -> None:
    """T2-FA2-03: Dataset rejects duplicate TestCase IDs."""
    from docguard.models.dataset import Dataset, TestCase

    c1 = TestCase(
        id="dup",
        question="Q1?",
        expected_answer="A1.",
        source_doc="a.md",
        source_revision="v1",
    )
    c2 = TestCase(
        id="dup",
        question="Q2?",
        expected_answer="A2.",
        source_doc="b.md",
        source_revision="v1",
    )
    with pytest.raises(ValidationError):
        Dataset(name="ds", version="1.0", source_revision="v1", cases=[c1, c2])


def test_t2_fa2_04_dataset_empty_name_and_empty_cases() -> None:
    """T2-FA2-04: Empty Dataset.name raises ValidationError; cases=[] explicit."""
    from docguard.models.dataset import Dataset

    with pytest.raises(ValidationError):
        Dataset(name="", version="1.0", source_revision="v1", cases=[])
    empty_ds = Dataset(name="empty", version="1.0", source_revision="v1", cases=[])
    assert empty_ds.cases == []


@pytest.mark.parametrize(
    "bad_score",
    [-0.01, 1.01],
    ids=["T2-FA2-05-neg", "T2-FA2-05-over"],
)
def test_t2_fa2_05_eval_results_enforce_score_bounds(bad_score: float) -> None:
    """T2-FA2-05: DeterministicResult and SemanticResult enforce 0..1 score."""
    from docguard.models.report import DeterministicResult, SemanticResult

    with pytest.raises(ValidationError):
        DeterministicResult(passed=False, score=bad_score)
    with pytest.raises(ValidationError):
        SemanticResult(passed=False, score=bad_score)


def test_t2_fa2_06_reports_reject_malformed_json_and_unknown_verdict() -> None:
    """T2-FA2-06: Malformed JSON or unknown CaseVerdict raises ValidationError."""
    from docguard.models.report import DiffReport, RunReport

    with pytest.raises(ValidationError):
        RunReport.model_validate_json('{"run_id": 123}')
    bad_diff = json.dumps(
        {
            "baseline_run_id": "b",
            "candidate_run_id": "c",
            "has_true_regression": False,
            "true_regressions": 0,
            "doc_evolutions": 0,
            "improvements": 0,
            "case_diffs": [
                {
                    "case_id": "c1",
                    "verdict": "unknown_verdict",
                    "reason": "invalid",
                }
            ],
        }
    )
    with pytest.raises(ValidationError):
        DiffReport.model_validate_json(bad_diff)


def test_t2_fa2_07_test_proposal_rejects_invalid_change_type_and_missing_field(
) -> None:
    """T2-FA2-07: Invalid change_type or missing rationale fails validation."""
    from docguard.models.proposal import TestProposal

    with pytest.raises(ValidationError):
        TestProposal.model_validate(
            {
                "proposal_id": "p1",
                "source_file": "a.md",
                "change_type": "renamed",
                "source_revision": "v2",
                "question": "Q?",
                "expected_answer": "A.",
                "rationale": "Test",
            }
        )
    with pytest.raises(ValidationError):
        TestProposal.model_validate(
            {
                "proposal_id": "p2",
                "source_file": "a.md",
                "change_type": "added",
                "source_revision": "v2",
                "question": "Q?",
                "expected_answer": "A.",
            }
        )


# ---------------------------------------------------------------------------
# FA3: SSRF Security Validator & Safe HTTP Client (T2-FA3-01 .. T2-FA3-10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/resource",
        "gopher://127.0.0.1:70",
        "javascript:alert(1)",
    ],
    ids=[
        "T2-FA3-01-file",
        "T2-FA3-01-ftp",
        "T2-FA3-01-gopher",
        "T2-FA3-01-javascript",
    ],
)
def test_t2_fa3_01_ssrf_blocks_non_http_schemes(url: str) -> None:
    """T2-FA3-01: Non-HTTP(S) schemes raise SSRFError."""
    from docguard.connector.security import SSRFError, validate_assistant_url

    with pytest.raises(SSRFError):
        validate_assistant_url(url, resolve_dns=False)


@pytest.mark.parametrize(
    "url",
    ["", "http://", "/ask"],
    ids=["T2-FA3-02-empty", "T2-FA3-02-nohost", "T2-FA3-02-relative"],
)
def test_t2_fa3_02_ssrf_blocks_missing_host_or_relative(url: str) -> None:
    """T2-FA3-02: Empty URL, missing host, or relative path raises SSRFError."""
    from docguard.connector.security import SSRFError, validate_assistant_url

    with pytest.raises(SSRFError):
        validate_assistant_url(url, resolve_dns=False)


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pass@93.184.216.34/ask",
        "http://admin@localhost:8000",
    ],
    ids=["T2-FA3-03-userpass", "T2-FA3-03-admin"],
)
def test_t2_fa3_03_ssrf_blocks_embedded_userinfo(url: str) -> None:
    """T2-FA3-03: Embedded credentials in URL raise SSRFError."""
    from docguard.connector.security import SSRFError, validate_assistant_url

    with pytest.raises(SSRFError):
        validate_assistant_url(url, allow_localhost=True, resolve_dns=False)


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://[fe80::1]/",
    ],
    ids=["T2-FA3-04-metadata", "T2-FA3-04-ipv6-linklocal"],
)
def test_t2_fa3_04_ssrf_blocks_metadata_even_with_allow_localhost(
    url: str,
) -> None:
    """T2-FA3-04: Metadata and link-local remain blocked if allow_localhost=True."""
    from docguard.connector.security import SSRFError, validate_assistant_url

    with pytest.raises(SSRFError):
        validate_assistant_url(url, allow_localhost=True, resolve_dns=False)


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.1:8000",
        "http://172.16.0.1:8000",
        "http://192.168.1.1:8000",
        "http://100.64.0.1:8000",
        "http://[fc00::1]:8000",
        "http://0.0.0.0:8000",
    ],
    ids=[
        "T2-FA3-05-10",
        "T2-FA3-05-172",
        "T2-FA3-05-192",
        "T2-FA3-05-cgnat",
        "T2-FA3-05-ula",
        "T2-FA3-05-unspec",
    ],
)
def test_t2_fa3_05_ssrf_blocks_private_and_reserved_ips(url: str) -> None:
    """T2-FA3-05: RFC1918/CGNAT/ULA/0.0.0.0 blocked even with allow_localhost."""
    from docguard.connector.security import SSRFError, validate_assistant_url

    with pytest.raises(SSRFError):
        validate_assistant_url(url, allow_localhost=True, resolve_dns=False)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000",
    ],
    ids=["T2-FA3-06-127", "T2-FA3-06-localhost", "T2-FA3-06-ipv6"],
)
def test_t2_fa3_06_ssrf_blocks_loopback_by_default(url: str) -> None:
    """T2-FA3-06: Loopback blocked when allow_localhost=False."""
    from docguard.connector.security import SSRFError, validate_assistant_url

    with pytest.raises(SSRFError):
        validate_assistant_url(url, allow_localhost=False, resolve_dns=False)


@pytest.mark.parametrize(
    "resolved_ip",
    ["127.0.0.1", "169.254.169.254", "10.0.0.5"],
    ids=["T2-FA3-07-loopback", "T2-FA3-07-metadata", "T2-FA3-07-rfc1918"],
)
def test_t2_fa3_07_ssrf_blocks_dns_rebinding_to_private_ip(
    monkeypatch: pytest.MonkeyPatch,
    resolved_ip: str,
) -> None:
    """T2-FA3-07: Public hostname resolving to private/metadata IP is blocked."""
    from docguard.connector.security import SSRFError, validate_assistant_url

    def _fake_getaddrinfo(
        host: str,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[Any]:
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                (resolved_ip, 80),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    with pytest.raises(SSRFError):
        validate_assistant_url(
            "http://evil.example.com/ask",
            allow_localhost=False,
            resolve_dns=True,
        )


def test_t2_fa3_08_safe_client_blocks_redirect_to_metadata() -> None:
    """T2-FA3-08: 302 redirect to 169.254.169.254 is blocked by SafeAssistantClient."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.connector.security import SSRFError

    with (
        run_redirect_server("http://169.254.169.254/latest/meta-data/") as srv,
        SafeAssistantClient(srv.base_url, allow_localhost=True) as client,
    ):
        try:
            resp = client.ask("Trigger redirect")
        except SSRFError:
            return
        assert resp.error is not None
        err_lower = resp.error.lower()
        assert resp.http_status == 302 or any(
            kw in err_lower
            for kw in (
                "redirect",
                "ssrf",
                "blocked",
                "disallowed",
                "forbidden",
                "unsafe",
                "link-local",
                "metadata",
            )
        ), (
            "Expected HTTP 302 or explicit SSRF/redirect rejection, "
            f"got status={resp.http_status}, error={resp.error!r}"
        )


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (500, b"Internal Error"),
        (404, b'{"detail": "not found"}'),
        (200, b"not-valid-json"),
    ],
    ids=["T2-FA3-09-500", "T2-FA3-09-404", "T2-FA3-09-bad-json"],
)
def test_t2_fa3_09_safe_client_captures_http_and_json_errors(
    status: int, body: bytes
) -> None:
    """T2-FA3-09: SafeAssistantClient captures 500/404/bad JSON cleanly."""
    from docguard.connector.http_client import SafeAssistantClient

    transport = httpx.MockTransport(
        lambda req: httpx.Response(status, content=body)
    )
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=transport,
    ) as client:
        resp = client.ask("Test error handling")
    assert resp.http_status == status
    assert resp.error


def test_t2_fa3_10_safe_client_captures_timeout_and_connect_error() -> None:
    """T2-FA3-10: TimeoutException and ConnectError captured in AssistantResponse."""
    from docguard.connector.http_client import SafeAssistantClient

    def _timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out", request=req)

    def _connect_err(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    for handler in (_timeout, _connect_err):
        with SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=httpx.MockTransport(handler),
        ) as client:
            resp = client.ask("Ping")
        assert resp.error is not None
        assert resp.latency_ms >= 0.0


# ---------------------------------------------------------------------------
# FA4: Pluggable LLM Layer (T2-FA4-01 .. T2-FA4-07)
# ---------------------------------------------------------------------------


def test_t2_fa4_01_cannot_instantiate_llm_provider_abc() -> None:
    """T2-FA4-01: Direct LLMProvider instantiation raises TypeError."""
    from docguard.llm.base import LLMProvider

    cls: Any = LLMProvider
    with pytest.raises(TypeError):
        cls()


def test_t2_fa4_02_empty_messages_handled_explicitly() -> None:
    """T2-FA4-02: Passing messages=[] raises explicit error or handles cleanly."""
    from docguard.llm.base import LLMProviderError
    from docguard.llm.ollama import OllamaProvider

    provider = OllamaProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"message": {"content": "ok"}})
        )
    )
    try:
        resp = provider.generate([])
    except (LLMProviderError, ValueError):
        return
    assert resp.content is not None


@pytest.mark.parametrize(
    "status_code",
    [500, 404],
    ids=["T2-FA4-03-500", "T2-FA4-03-404"],
)
def test_t2_fa4_03_ollama_http_errors_raise_llm_provider_error(
    status_code: int,
) -> None:
    """T2-FA4-03: OllamaProvider HTTP 500/404 raises LLMProviderError."""
    from docguard.llm.base import LLMMessage, LLMProviderError
    from docguard.llm.ollama import OllamaProvider

    provider = OllamaProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(status_code, text="error")
        )
    )
    with pytest.raises(LLMProviderError):
        provider.generate([LLMMessage(role="user", content="hi")])


@pytest.mark.parametrize(
    "payload_bytes",
    [b"not-json", b'{"done": true}', b'{"message": {}}'],
    ids=[
        "T2-FA4-04-bad-json",
        "T2-FA4-04-no-message",
        "T2-FA4-04-no-content",
    ],
)
def test_t2_fa4_04_ollama_malformed_payload_raises_llm_provider_error(
    payload_bytes: bytes,
) -> None:
    """T2-FA4-04: Malformed Ollama JSON/missing keys raise LLMProviderError."""
    from docguard.llm.base import LLMMessage, LLMProviderError
    from docguard.llm.ollama import OllamaProvider

    provider = OllamaProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=payload_bytes)
        )
    )
    with pytest.raises(LLMProviderError):
        provider.generate([LLMMessage(role="user", content="hi")])


def test_t2_fa4_05_ollama_transport_timeout_and_connect_error() -> None:
    """T2-FA4-05: TimeoutException and ConnectError raise LLMProviderError."""
    from docguard.llm.base import LLMMessage, LLMProviderError
    from docguard.llm.ollama import OllamaProvider

    def _timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timeout", request=req)

    def _connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    for handler in (_timeout, _connect):
        provider = OllamaProvider(transport=httpx.MockTransport(handler))
        with pytest.raises(LLMProviderError):
            provider.generate([LLMMessage(role="user", content="hi")])


def test_t2_fa4_06_fake_llm_error_injection() -> None:
    """T2-FA4-06: FakeLLMProvider raises configured LLMProviderError."""
    from docguard.llm.base import LLMMessage, LLMProviderError

    llm = make_fake_llm(error=LLMProviderError("injected failure"))
    with pytest.raises(LLMProviderError):
        llm.generate([LLMMessage(role="user", content="test")])


def test_t2_fa4_07_fake_llm_exhausted_queue_never_raises_index_error() -> None:
    """T2-FA4-07: Calling FakeLLMProvider beyond scripted queue never IndexErrors."""
    from docguard.llm.base import LLMMessage, LLMProviderError

    llm = make_fake_llm(responses=["only-one"], default_response="fallback")
    first = llm.generate([LLMMessage(role="user", content="1")])
    assert first.content == "only-one"
    try:
        second = llm.generate([LLMMessage(role="user", content="2")])
    except LLMProviderError:
        return
    assert isinstance(second.content, str)


# ---------------------------------------------------------------------------
# FA5: Demo Assistant Server, Retriever, Generator & Datasets (T2-FA5-01..08)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "   "}, {}],
    ids=["T2-FA5-01-empty", "T2-FA5-01-spaces", "T2-FA5-01-missing"],
)
def test_t2_fa5_01_ask_rejects_empty_or_missing_question(
    payload: dict[str, Any],
) -> None:
    """T2-FA5-01: Empty, whitespace, or missing question returns HTTP 422."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res = client.post("/ask", json=payload)
    assert res.status_code == 422


def test_t2_fa5_02_ask_fault_mode_http_500() -> None:
    """T2-FA5-02: fault_mode=http_500 returns HTTP 500."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res_body = client.post(
            "/ask",
            json={"question": "Free limit?", "fault_mode": "http_500"},
        )
        res_hdr = client.post(
            "/ask",
            json={"question": "Free limit?"},
            headers={"X-Fault-Mode": "http_500"},
        )
    assert res_body.status_code == 500
    assert res_hdr.status_code == 500


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "Free limit?", "docs_version": "v99"},
        {"question": "Free limit?", "fault_mode": "bogus"},
    ],
    ids=["T2-FA5-03-docs-v99", "T2-FA5-03-fault-bogus"],
)
def test_t2_fa5_03_ask_rejects_unknown_version_or_fault_mode(
    payload: dict[str, Any],
) -> None:
    """T2-FA5-03: Unknown docs_version or fault_mode returns 400/422."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res = client.post("/ask", json=payload)
    assert res.status_code in (400, 422)


def test_t2_fa5_04_ask_handles_long_and_unicode_questions() -> None:
    """T2-FA5-04: 5000-char Unicode question returns HTTP 200 without crash."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    long_q = "What is CloudPulse free plan limit? " + ("émoji 🚀 café " * 320)
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res = client.post("/ask", json={"question": long_q})
    assert res.status_code == 200
    assert isinstance(res.json()["answer"], str)


def test_t2_fa5_05_ask_zero_lexical_overlap_fallback() -> None:
    """T2-FA5-05: Zero-overlap query returns safe 200 response with [] chunks."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res = client.post(
            "/ask", json={"question": "xylophone quantum banana"}
        )
    assert res.status_code == 200
    data = res.json()
    assert data["retrieved_chunks"] == []
    assert isinstance(data["answer"], str)


def test_t2_fa5_06_retriever_ignores_non_markdown_and_empty_dir(
    tmp_path: Path,
) -> None:
    """T2-FA5-06: Retriever handles empty or non-Markdown directories safely."""
    ret_mod = importlib.import_module("demo_assistant.retriever")
    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()
    non_md_dir = tmp_path / "non_md_docs"
    non_md_dir.mkdir()
    (non_md_dir / "notes.txt").write_text("pricing 100 requests", encoding="utf-8")
    (non_md_dir / "data.json").write_text('{"k": "v"}', encoding="utf-8")

    # Find retriever class or function dynamically
    retriever_cls: Any = next(
        (
            obj
            for _, obj in inspect.getmembers(ret_mod, inspect.isclass)
            if obj.__module__ == ret_mod.__name__
            and "retriev" in obj.__name__.lower()
        ),
        None,
    )
    if retriever_cls is not None:
        for d in (empty_dir, non_md_dir):
            inst = retriever_cls(d)
            for method_name in ("retrieve", "search", "query"):
                method = getattr(inst, method_name, None)
                if callable(method):
                    assert method("pricing") == []
                    break
    else:
        fn: Any = next(
            (
                obj
                for name, obj in inspect.getmembers(ret_mod, inspect.isfunction)
                if "retriev" in name.lower()
            ),
            None,
        )
        assert fn is not None
        chunks = fn("pricing", docs_dir=non_md_dir)
        assert chunks == []


def test_t2_fa5_07_generator_ollama_mode_surfaces_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-FA5-07: Ollama generator mode surfaces HTTP 502 if Ollama unreachable."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    app = create_demo_app(
        docs_version="v1", fault_mode="none", generator_mode="ollama"
    )
    with httpx.Client(
        transport=SyncASGITransport(app),
        base_url="http://test",
    ) as client:
        res = client.post("/ask", json={"question": "Free plan limit?"})
    assert res.status_code == 502
    body = res.json()
    detail = str(body.get("detail", "")).lower()
    assert "ollama" in detail
    assert any(
        kw in detail for kw in ("failed", "refused", "error", "127.0.0.1")
    ), f"Unexpected 502 detail: {body!r}"


def test_t2_fa5_08_datasets_v1_v2_pricing_invariants() -> None:
    """T2-FA5-08: v1 never expects 500 free reqs; v2 pricing expects 500."""
    ds_v1 = load_cloudpulse_dataset("v1")
    ds_v2 = load_cloudpulse_dataset("v2")
    for case in ds_v1.cases:
        if "free" in case.question.lower():
            assert "500" not in case.expected_answer
            assert "500" not in case.required_keywords
    p1 = find_pricing_case(ds_v1)
    p2 = find_pricing_case(ds_v2)
    assert "500" in p2.expected_answer or "500" in p2.required_keywords
    assert "100" in p2.forbidden_keywords or p2.source_revision != p1.source_revision


# ---------------------------------------------------------------------------
# FA6: Evaluators & Technical Metrics Aggregator (T2-FA6-01 .. T2-FA6-08)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "http_status", "error"),
    [
        ("", 200, None),
        ("   ", 200, None),
        ("100 requests", 500, "HTTP 500"),
        ("", None, "timeout"),
    ],
    ids=[
        "T2-FA6-01-empty",
        "T2-FA6-01-spaces",
        "T2-FA6-01-http500",
        "T2-FA6-01-timeout",
    ],
)
def test_t2_fa6_01_deterministic_eval_fails_empty_or_error(
    answer: str, http_status: int | None, error: str | None
) -> None:
    """T2-FA6-01: Empty answer or HTTP/transport error fails deterministic eval."""
    from docguard.evaluators.deterministic import evaluate_deterministic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="det-err",
        question="Q?",
        expected_answer="100 requests",
        source_doc="pricing.md",
        source_revision="v1",
        required_keywords=["100"],
    )
    res = evaluate_deterministic(
        case,
        make_assistant_response(
            answer=answer, http_status=http_status, error=error
        ),
    )
    assert res.passed is False
    assert res.score < 1.0
    assert res.failures


def test_t2_fa6_02_deterministic_forbidden_and_regex_handling() -> None:
    """T2-FA6-02: Forbidden keyword, unmatched regex, and invalid regex handled."""
    from docguard.evaluators.deterministic import evaluate_deterministic
    from docguard.models.dataset import TestCase

    case_forb = TestCase(
        id="det-forb",
        question="Free limit?",
        expected_answer="500 requests",
        source_doc="pricing.md",
        source_revision="v2",
        forbidden_keywords=["100"],
        regex_patterns=[r"\b500\b"],
    )
    res_forb = evaluate_deterministic(
        case_forb,
        make_assistant_response(answer="Free plan allows 100 requests."),
    )
    assert res_forb.passed is False

    case_bad_rx = TestCase(
        id="det-rx",
        question="Free limit?",
        expected_answer="500 requests",
        source_doc="pricing.md",
        source_revision="v2",
        regex_patterns=["[unclosed("],
    )
    res_rx = evaluate_deterministic(
        case_bad_rx,
        make_assistant_response(answer="500 requests."),
    )
    assert res_rx.passed is False


def test_t2_fa6_03_deterministic_max_latency_boundary() -> None:
    """T2-FA6-03: Latency 100.1ms fails max_latency_ms=100.0; 99.9ms passes."""
    from docguard.evaluators.deterministic import evaluate_deterministic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="det-lat",
        question="Q?",
        expected_answer="100 requests",
        source_doc="pricing.md",
        source_revision="v1",
        max_latency_ms=100.0,
    )
    pass_res = evaluate_deterministic(
        case, make_assistant_response(answer="100 requests", latency_ms=99.9)
    )
    fail_res = evaluate_deterministic(
        case, make_assistant_response(answer="100 requests", latency_ms=100.1)
    )
    assert pass_res.passed is True
    assert fail_res.passed is False


def test_t2_fa6_04_semantic_eval_parses_fenced_json_with_prose() -> None:
    """T2-FA6-04: evaluate_semantic strips Markdown fences around JSON."""
    from docguard.evaluators.semantic import evaluate_semantic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="sem-fence",
        question="Q?",
        expected_answer="500 daily requests.",
        source_doc="pricing.md",
        source_revision="v2",
    )
    fenced = (
        "Here is my evaluation:\n"
        "```json\n"
        '{"passed": true, "score": 0.88, "reasoning": "Accurate."}\n'
        "```\nDone."
    )
    llm = make_fake_llm(responses=[fenced])
    res = evaluate_semantic(
        case, make_assistant_response(answer="500 daily requests."), llm
    )
    assert res.passed is True
    assert res.score == pytest.approx(0.88)


def test_t2_fa6_05_semantic_eval_handles_non_json_garbage() -> None:
    """T2-FA6-05: Unparseable judge text returns failed SemanticResult."""
    from docguard.evaluators.semantic import evaluate_semantic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="sem-bad",
        question="Q?",
        expected_answer="500 requests.",
        source_doc="pricing.md",
        source_revision="v2",
    )
    llm = make_fake_llm(responses=["Looks fine to me!"])
    res = evaluate_semantic(
        case, make_assistant_response(answer="500 requests."), llm
    )
    assert res.passed is False
    assert res.score == 0.0
    assert res.error is not None


def test_t2_fa6_06_semantic_eval_handles_llm_error_and_empty_answer() -> None:
    """T2-FA6-06: LLMProviderError or empty answer returns SemanticResult error."""
    from docguard.evaluators.semantic import evaluate_semantic
    from docguard.llm.base import LLMProviderError
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="sem-err",
        question="Q?",
        expected_answer="500 requests.",
        source_doc="pricing.md",
        source_revision="v2",
    )
    failing_llm = make_fake_llm(error=LLMProviderError("judge down"))
    res_err = evaluate_semantic(
        case, make_assistant_response(answer="500 requests."), failing_llm
    )
    assert res_err.passed is False
    assert res_err.error is not None

    ok_llm = make_fake_llm(responses=['{"passed": true, "score": 1.0}'])
    res_empty = evaluate_semantic(
        case, make_assistant_response(answer=""), ok_llm
    )
    assert res_empty.passed is False


def test_t2_fa6_07_metrics_aggregator_empty_list() -> None:
    """T2-FA6-07: compute_technical_metrics([]) returns zeros safely."""
    from docguard.evaluators.metrics import compute_technical_metrics

    m = compute_technical_metrics([])
    assert m.total_cases == 0
    assert m.passed_cases == 0
    assert m.failed_cases == 0
    assert m.error_count == 0
    assert m.error_rate == 0.0
    assert m.latency_p50_ms == 0.0
    assert m.latency_p95_ms == 0.0
    assert m.total_estimated_tokens == 0


def test_t2_fa6_08_metrics_aggregator_all_errors() -> None:
    """T2-FA6-08: 100% errored cases -> error_rate == 1.0, passed_cases == 0."""
    from docguard.evaluators.metrics import compute_technical_metrics
    from docguard.models.report import CaseResult, DeterministicResult

    cases = [
        CaseResult(
            case_id=f"err-{i}",
            question="Q?",
            source_revision="v1",
            error="HTTP 500",
            deterministic=DeterministicResult(passed=False, score=0.0),
            passed=False,
            score=0.0,
        )
        for i in range(3)
    ]
    m = compute_technical_metrics(cases)
    assert m.total_cases == 3
    assert m.error_count == 3
    assert m.error_rate == pytest.approx(1.0)
    assert m.passed_cases == 0


# ---------------------------------------------------------------------------
# FA7: Evaluation Runner & Baseline Comparator (T2-FA7-01 .. T2-FA7-08)
# ---------------------------------------------------------------------------


def test_t2_fa7_01_runner_continues_after_mid_suite_http_500() -> None:
    """T2-FA7-01: Runner completes all 5 cases even if 1 returns HTTP 500."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation
    from docguard.models.dataset import Dataset, TestCase

    call_idx = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 3:
            return httpx.Response(500, text="Server Boom")
        return httpx.Response(
            200,
            json={
                "answer": "100 daily requests.",
                "sources": ["pricing.md"],
                "docs_version": "v1",
                "source_revision": "v1",
                "fault_mode": "none",
                "retrieved_chunks": [],
            },
        )

    cases = [
        TestCase(
            id=f"c-{i}",
            question="Free limit?",
            expected_answer="100",
            source_doc="pricing.md",
            source_revision="v1",
            required_keywords=["100"],
        )
        for i in range(5)
    ]
    ds = Dataset(name="mid500", version="1.0", source_revision="v1", cases=cases)
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=httpx.MockTransport(_handler),
    ) as client:
        report = run_evaluation(ds, client, llm=None, use_semantic=False)
    assert len(report.results) == 5
    assert report.metrics.error_count >= 1
    assert report.results[2].http_status == 500
    assert report.results[2].passed is False


def test_t2_fa7_02_runner_continues_after_mid_suite_llm_error() -> None:
    """T2-FA7-02: Mid-suite LLMProviderError recorded without aborting run."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation
    from docguard.llm.base import LLMProviderError
    from docguard.models.dataset import Dataset

    app = create_demo_app(docs_version="v1", fault_mode="none")
    ds = load_cloudpulse_dataset("v1")
    subset = Dataset(
        name="sub",
        version=ds.version,
        source_revision=ds.source_revision,
        cases=ds.cases[:3],
    )
    llm = make_fake_llm(
        error=LLMProviderError("transient judge error"),
        fail_on_call=2,
        default_response=json.dumps(
            {"passed": True, "score": 0.9, "reasoning": "ok"}
        ),
    )
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        report = run_evaluation(subset, client, llm=llm, use_semantic=True)
    assert len(report.results) == 3
    assert any(
        r.semantic is not None and r.semantic.error is not None
        for r in report.results
    )


def test_t2_fa7_03_runner_handles_empty_dataset() -> None:
    """T2-FA7-03: Empty Dataset(cases=[]) produces valid zeroed RunReport."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation
    from docguard.models.dataset import Dataset

    app = create_demo_app(docs_version="v1", fault_mode="none")
    ds = Dataset(name="empty", version="1.0", source_revision="v1", cases=[])
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        report = run_evaluation(ds, client, llm=None, use_semantic=False)
    assert report.metrics.total_cases == 0
    assert report.pass_rate == 0.0


def test_t2_fa7_04_runner_rejects_ssrf_target_url() -> None:
    """T2-FA7-04: Disallowed SSRF URL raises SSRFError before HTTP requests."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.connector.security import SSRFError

    with pytest.raises(SSRFError):
        SafeAssistantClient("http://169.254.169.254/latest/meta-data/")


def test_t2_fa7_05_comparator_score_drop_threshold_boundary() -> None:
    """T2-FA7-05: Drop of 0.14 vs 0.16 at threshold 0.15 classifies accurately."""
    from docguard.engine.comparator import compare_reports
    from docguard.models.report import CaseVerdict

    base = _synthetic_report("b", "v1", [("c1", True, 0.90, "v1")])
    ok_cand = _synthetic_report("c-ok", "v1", [("c1", True, 0.76, "v1")])
    reg_cand = _synthetic_report("c-reg", "v1", [("c1", True, 0.74, "v1")])

    ok_diff = compare_reports(base, ok_cand, score_drop_threshold=0.15)
    assert ok_diff.has_true_regression is False
    assert ok_diff.case_diffs[0].verdict == CaseVerdict.UNCHANGED_PASS

    reg_diff = compare_reports(base, reg_cand, score_drop_threshold=0.15)
    assert reg_diff.has_true_regression is True
    assert reg_diff.case_diffs[0].verdict == CaseVerdict.TRUE_REGRESSION


def test_t2_fa7_06_comparator_added_and_removed_cases() -> None:
    """T2-FA7-06: Added and removed cases classified without KeyError."""
    from docguard.engine.comparator import compare_reports
    from docguard.models.report import CaseVerdict

    base = _synthetic_report(
        "b", "v1", [("keep", True, 0.9, "v1"), ("old", True, 0.9, "v1")]
    )
    cand = _synthetic_report(
        "c", "v1", [("keep", True, 0.9, "v1"), ("new", True, 0.9, "v1")]
    )
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is False
    verdicts = {d.case_id: d.verdict for d in diff.case_diffs}
    assert verdicts["new"] == CaseVerdict.ADDED
    assert verdicts["old"] == CaseVerdict.REMOVED


def test_t2_fa7_07_comparator_unchanged_fail_not_true_regression() -> None:
    """T2-FA7-07: Fail->Fail with unchanged revision is UNCHANGED_FAIL."""
    from docguard.engine.comparator import compare_reports
    from docguard.models.report import CaseVerdict

    base = _synthetic_report("b", "v1", [("c1", False, 0.2, "v1")])
    cand = _synthetic_report("c", "v1", [("c1", False, 0.2, "v1")])
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is False
    assert diff.case_diffs[0].verdict == CaseVerdict.UNCHANGED_FAIL


def test_t2_fa7_08_comparator_empty_reports() -> None:
    """T2-FA7-08: Comparing two empty RunReports yields zeroed DiffReport."""
    from docguard.engine.comparator import compare_reports

    base = _synthetic_report("b", "v1", [])
    cand = _synthetic_report("c", "v1", [])
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is False
    assert diff.true_regressions == 0
    assert diff.case_diffs == []


# ---------------------------------------------------------------------------
# FA8: Markdown Doc Diff Parser & Proposal Generator (T2-FA8-01 .. T2-FA8-07)
# ---------------------------------------------------------------------------


def test_t2_fa8_01_diff_identical_dirs_and_commits_returns_empty(
    temp_git_docs_repo: tuple[Path, str, str],
) -> None:
    """T2-FA8-01: Identical dirs or commits yield empty diff list."""
    from docguard.proposals.doc_diff import diff_directories, diff_git_refs

    assert diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V1_DIR) == []
    repo, v1_sha, _ = temp_git_docs_repo
    assert diff_git_refs(repo, v1_sha, v1_sha) == []


def test_t2_fa8_02_diff_ignores_non_markdown_files(tmp_path: Path) -> None:
    """T2-FA8-02: Changes to .txt, .py, .json, .png are ignored."""
    from docguard.proposals.doc_diff import diff_directories

    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    for name in ("a.txt", "b.py", "c.json", "d.png"):
        (d1 / name).write_bytes(b"old")
        (d2 / name).write_bytes(b"new")
    assert diff_directories(d1, d2) == []


def test_t2_fa8_03_diff_nonexistent_dir_or_non_git_raises(
    tmp_path: Path,
) -> None:
    """T2-FA8-03: Nonexistent directory or non-Git dir raises explicit error."""
    from docguard.proposals.doc_diff import diff_directories, diff_git_refs

    with pytest.raises((FileNotFoundError, ValueError, OSError)):
        diff_directories(tmp_path / "missing1", tmp_path / "missing2")

    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError, OSError)):
        diff_git_refs(non_git, "HEAD~1", "HEAD")


def test_t2_fa8_04_diff_git_refs_invalid_ref_raises(
    temp_git_docs_repo: tuple[Path, str, str],
) -> None:
    """T2-FA8-04: Invalid Git ref raises explicit error."""
    from docguard.proposals.doc_diff import diff_git_refs

    repo, v1_sha, _ = temp_git_docs_repo
    with pytest.raises((ValueError, RuntimeError, subprocess.CalledProcessError)):
        diff_git_refs(repo, v1_sha, "nonexistent-branch-xyz")


def test_t2_fa8_05_generate_proposals_empty_diffs_skips_llm() -> None:
    """T2-FA8-05: Empty diffs=[] skips LLM and returns empty ProposalBatch."""
    from docguard.proposals.generator import generate_proposals

    llm = make_fake_llm(default_response='{"proposals": []}')
    batch = generate_proposals([], llm, source_revision="v2")
    assert batch.proposals == []
    assert len(get_fake_llm_calls(llm)) == 0


def test_t2_fa8_06_generate_proposals_fenced_and_malformed_json() -> None:
    """T2-FA8-06: Fenced JSON parses cleanly; malformed JSON does not crash."""
    from docguard.llm.base import LLMProviderError
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    diffs = diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V2_DIR)
    fenced = (
        "```json\n"
        + json.dumps(
            {
                "proposals": [
                    {
                        "proposal_id": "p-fenced",
                        "source_file": "pricing.md",
                        "change_type": "modified",
                        "source_revision": "v2",
                        "question": "Free requests?",
                        "expected_answer": "500 requests.",
                        "rationale": "Updated.",
                    }
                ]
            }
        )
        + "\n```"
    )
    batch = generate_proposals(
        diffs, make_fake_llm(responses=[fenced]), source_revision="v2"
    )
    assert len(batch.proposals) == 1

    bad_llm = make_fake_llm(responses=["not-json-at-all"])
    try:
        bad_batch = generate_proposals(diffs, bad_llm, source_revision="v2")
    except (LLMProviderError, ValueError):
        return
    assert bad_batch.proposals == []


def test_t2_fa8_07_generate_proposals_surfaces_llm_provider_error() -> None:
    """T2-FA8-07: LLMProviderError during generate_proposals surfaces cleanly."""
    from docguard.llm.base import LLMProviderError
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    diffs = diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V2_DIR)
    llm = make_fake_llm(error=LLMProviderError("llm unavailable"))
    with pytest.raises(LLMProviderError):
        generate_proposals(diffs, llm, source_revision="v2")


# ---------------------------------------------------------------------------
# FA9: CLI Subcommands Boundaries (T2-FA9-01 .. T2-FA9-08)
# ---------------------------------------------------------------------------


def test_t2_fa9_01_cli_run_missing_dataset_fails(tmp_path: Path) -> None:
    """T2-FA9-01: docguard run with nonexistent dataset exits non-zero."""
    args = build_run_cli_args(
        dataset=tmp_path / "missing.json",
        target="http://127.0.0.1:8000",
        allow_localhost=True,
        fake_llm=True,
    )
    proc = run_cli_subprocess(args)
    assert proc.returncode != 0
    err = " ".join(proc.stderr.split()).lower()
    assert "dataset" in err
    assert "not found" in err or "missing" in err
    assert "missing.json" in err


@pytest.mark.parametrize(
    ("target", "allow_lh"),
    [
        ("http://127.0.0.1:8000", False),
        ("http://169.254.169.254/latest/meta-data/", True),
    ],
    ids=["T2-FA9-02-no-allow-localhost", "T2-FA9-02-metadata"],
)
def test_t2_fa9_02_cli_run_blocks_ssrf_targets(
    target: str, allow_lh: bool
) -> None:
    """T2-FA9-02: docguard run exits non-zero on SSRF-blocked target URL."""
    args = build_run_cli_args(
        dataset=DATASETS_DIR / "cloudpulse_v1.json",
        target=target,
        allow_localhost=allow_lh,
        fake_llm=True,
    )
    proc = run_cli_subprocess(args)
    assert proc.returncode != 0
    err = " ".join(proc.stderr.split()).lower()
    assert "blocked" in err
    if allow_lh:
        assert "ssrf" in err or "non-public" in err or "169.254.169.254" in err
    else:
        assert "loopback" in err or "allow_localhost" in err


def test_t2_fa9_03_cli_compare_missing_or_malformed_report(
    tmp_path: Path,
) -> None:
    """T2-FA9-03: docguard compare fails on missing or invalid JSON files."""
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    proc_missing = run_cli_subprocess(
        build_compare_cli_args(
            baseline=tmp_path / "none.json", candidate=bad
        )
    )
    assert proc_missing.returncode != 0
    err_missing = " ".join(proc_missing.stderr.split()).lower()
    assert "baseline" in err_missing or "none.json" in err_missing
    assert "not found" in err_missing or "missing" in err_missing

    proc_bad = run_cli_subprocess(
        build_compare_cli_args(baseline=bad, candidate=bad)
    )
    assert proc_bad.returncode != 0
    err_bad = " ".join(proc_bad.stderr.split()).lower()
    assert "invalid" in err_bad
    assert "runreport" in err_bad or "json" in err_bad


def test_t2_fa9_04_cli_compare_custom_threshold_changes_exit_code(
    tmp_path: Path,
) -> None:
    """T2-FA9-04: Custom --threshold (0.05 vs 0.50) flips regression exit."""
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_p.write_text(
        _synthetic_report("b", "v1", [("c1", True, 0.90, "v1")]).model_dump_json(),
        encoding="utf-8",
    )
    cand_p.write_text(
        _synthetic_report("c", "v1", [("c1", True, 0.70, "v1")]).model_dump_json(),
        encoding="utf-8",
    )
    strict_proc = run_cli_subprocess(
        build_compare_cli_args(
            baseline=base_p, candidate=cand_p, threshold=0.05
        )
    )
    lenient_proc = run_cli_subprocess(
        build_compare_cli_args(
            baseline=base_p, candidate=cand_p, threshold=0.50
        )
    )
    assert strict_proc.returncode == 1
    assert "true regression detected" in strict_proc.stdout.lower()
    assert lenient_proc.returncode == 0
    assert "no true regression" in lenient_proc.stdout.lower()


def test_t2_fa9_05_cli_propose_missing_dir_or_bad_ref(
    temp_git_docs_repo: tuple[Path, str, str],
    tmp_path: Path,
) -> None:
    """T2-FA9-05: docguard propose fails on nonexistent dir or invalid Git ref."""
    proc_dir = run_cli_subprocess(
        build_propose_cli_args(
            base_dir=tmp_path / "nope1",
            head_dir=tmp_path / "nope2",
            fake_llm=True,
        )
    )
    assert proc_dir.returncode != 0
    err_dir = " ".join(proc_dir.stderr.split()).lower()
    assert "base_dir" in err_dir or "nope1" in err_dir
    assert "does not exist" in err_dir or "not found" in err_dir

    repo, v1_sha, _ = temp_git_docs_repo
    proc_git = run_cli_subprocess(
        build_propose_cli_args(
            repo=repo,
            base_ref=v1_sha,
            head_ref="does-not-exist",
            fake_llm=True,
        ),
        cwd=repo,
    )
    assert proc_git.returncode != 0
    err_git = " ".join(proc_git.stderr.split()).lower()
    assert "invalid git" in err_git or "head_ref" in err_git
    assert "does-not-exist" in err_git


def test_t2_fa9_06_cli_propose_identical_dirs_writes_empty_batch(
    tmp_path: Path,
) -> None:
    """T2-FA9-06: docguard propose with zero diffs exits 0 and proposals=[]."""
    from docguard.models.proposal import ProposalBatch

    out_p = tmp_path / "empty_proposals.json"
    with run_ollama_stub() as stub:
        args = build_propose_cli_args(
            base_dir=DEMO_DOCS_V1_DIR,
            head_dir=DEMO_DOCS_V1_DIR,
            output=out_p,
            fake_llm=True,
        )
        proc = run_cli_subprocess(
            args, env={"OLLAMA_BASE_URL": stub.base_url}
        )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    batch = ProposalBatch.model_validate_json(out_p.read_text(encoding="utf-8"))
    assert batch.proposals == []
    assert batch.changed_files == []


def test_t2_fa9_07_cli_demo_invalid_options_fail() -> None:
    """T2-FA9-07: docguard demo rejects invalid version/fault or bad flags."""
    dv_flag = pick_cli_flag("demo", ["--docs-version", "--version"])
    fm_flag = pick_cli_flag("demo", ["--fault-mode", "--fault"])
    if dv_flag is not None:
        p1 = run_cli_subprocess(["demo", dv_flag, "v99"])
        assert p1.returncode != 0
        err1 = " ".join((p1.stderr + " " + p1.stdout).split()).lower()
        assert "invalid" in err1
        assert "docs-version" in err1 or "v99" in err1
    if fm_flag is not None:
        p2 = run_cli_subprocess(["demo", fm_flag, "bogus"])
        assert p2.returncode != 0
        err2 = " ".join((p2.stderr + " " + p2.stdout).split()).lower()
        assert "invalid" in err2
        assert "fault-mode" in err2 or "bogus" in err2
    if dv_flag is None and fm_flag is None:
        p3 = run_cli_subprocess(["demo", "--invalid-flag-xyz"])
        assert p3.returncode != 0
        err3 = " ".join((p3.stderr + " " + p3.stdout).split()).lower()
        assert "no such option" in err3 or "invalid-flag-xyz" in err3


def test_t2_fa9_08_cli_demo_runs_offline_without_ollama() -> None:
    """T2-FA9-08: docguard demo runs offline with OLLAMA_BASE_URL unreachable."""
    args, port, require_serve = build_demo_cli_args(prefer_serve=False)
    res = run_demo_subprocess(
        args, port=port, require_serve=require_serve, timeout=8.0
    )
    assert res.returncode == 0
    if res.mode == "one_shot":
        out = res.output.lower()
        assert "regression" in out
        assert "evolution" in out


# ---------------------------------------------------------------------------
# FA10: E2E Demo Script, Live Smoke Gating & Docs (T2-FA10-01 .. T2-FA10-05)
# ---------------------------------------------------------------------------


def test_t2_fa10_01_run_e2e_demo_ignores_unreachable_ollama() -> None:
    """T2-FA10-01: scripts/run_e2e_demo.py exits 0 with unreachable Ollama."""
    proc = subprocess.run(
        [get_python_bin(), str(REPO_ROOT / "scripts" / "run_e2e_demo.py")],
        cwd=str(REPO_ROOT),
        env=clean_cli_env({"OLLAMA_BASE_URL": "http://127.0.0.1:1"}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_t2_fa10_02_pytest_live_ollama_marker_filtering() -> None:
    """T2-FA10-02: Default pytest skips live_ollama; -m live_ollama selects it."""
    offline_env = clean_cli_env({"OLLAMA_BASE_URL": "http://127.0.0.1:1"})

    # 1. Default run skips all 3 live_ollama smoke tests cleanly.
    p_default = subprocess.run(
        [
            get_python_bin(),
            "-m",
            "pytest",
            "tests/integration/test_live_ollama.py",
            "-rs",
        ],
        cwd=str(REPO_ROOT),
        env=offline_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert p_default.returncode == 0, p_default.stdout + "\n" + p_default.stderr
    assert "3 skipped" in p_default.stdout
    assert "failed" not in p_default.stdout.lower()

    # 2. Negative marker expression deselects all 3 live_ollama tests (rc=5).
    p_deselect = subprocess.run(
        [
            get_python_bin(),
            "-m",
            "pytest",
            "tests/integration/test_live_ollama.py",
            "-m",
            "not live_ollama",
        ],
        cwd=str(REPO_ROOT),
        env=offline_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert p_deselect.returncode == 5, p_deselect.stdout + "\n" + p_deselect.stderr
    assert "3 deselected" in p_deselect.stdout

    # 3. Inspect post-modifyitems markers to ensure -m live_ollama and --live-ollama
    #    do NOT attach skip markers, while default collection DOES attach skip.
    probe_script = (
        "import json, pytest\n"
        "class Probe:\n"
        "    def __init__(self):\n"
        "        self.items = []\n"
        "    def pytest_collection_finish(self, session):\n"
        "        self.items = [\n"
        "            (it.nodeid, sorted({m.name for m in it.iter_markers()}))\n"
        "            for it in session.items\n"
        "        ]\n"
        "results = {}\n"
        "for name, extra in [('default', []), ('marker', ['-m', 'live_ollama']), "
        "('flag', ['--live-ollama'])]:\n"
        "    p = Probe()\n"
        "    rc = pytest.main(\n"
        "        ['tests/integration/test_live_ollama.py', '--collect-only', '-q', *extra],\n"
        "        plugins=[p],\n"
        "    )\n"
        "    results[name] = {'rc': rc, 'items': p.items}\n"
        "print(json.dumps(results))\n"
    )
    p_probe = subprocess.run(
        [get_python_bin(), "-c", probe_script],
        cwd=str(REPO_ROOT),
        env=offline_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert p_probe.returncode == 0, p_probe.stdout + "\n" + p_probe.stderr
    marker_data = json.loads(p_probe.stdout.strip().splitlines()[-1])
    for mode in ("default", "marker", "flag"):
        assert marker_data[mode]["rc"] == 0
        assert len(marker_data[mode]["items"]) == 3
    for _nodeid, marks in marker_data["default"]["items"]:
        assert "live_ollama" in marks
        assert "skip" in marks
    for mode in ("marker", "flag"):
        for nodeid, marks in marker_data[mode]["items"]:
            assert "live_ollama" in marks, f"Missing live_ollama on {nodeid}"
            assert "skip" not in marks and "skipif" not in marks, (
                f"Unexpected skip marker under {mode} on {nodeid}: {marks}"
            )

    # 4. Live selection check (100% offline against unreachable 127.0.0.1:1):
    #    -m live_ollama must actually execute the selected test (not skip in setup).
    p_live = subprocess.run(
        [
            get_python_bin(),
            "-m",
            "pytest",
            "tests/integration/test_live_ollama.py",
            "-m",
            "live_ollama",
            "-k",
            "test_live_ollama_semantic_evaluation_smoke",
        ],
        cwd=str(REPO_ROOT),
        env=offline_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert p_live.returncode == 1, p_live.stdout + "\n" + p_live.stderr
    assert "1 failed" in p_live.stdout
    assert "2 deselected" in p_live.stdout
    assert "skipped" not in p_live.stdout.lower()


def test_t2_fa10_03_run_e2e_demo_idempotent_on_repeated_runs() -> None:
    """T2-FA10-03: Running scripts/run_e2e_demo.py twice sequentially succeeds."""
    for _ in range(2):
        proc = subprocess.run(
            [get_python_bin(), str(REPO_ROOT / "scripts" / "run_e2e_demo.py")],
            cwd=str(REPO_ROOT),
            env=clean_cli_env({"OLLAMA_BASE_URL": "http://127.0.0.1:1"}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=45.0,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_t2_fa10_04_readme_omits_non_goal_deployment_instructions() -> None:
    """T2-FA10-04: README.md does not instruct deploying forbidden stacks."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    for cmd in (
        "docker compose up",
        "docker-compose up",
        "kubectl apply",
        "alembic upgrade",
    ):
        assert cmd not in readme


def test_t2_fa10_05_pytest_collects_all_spec_test_modules() -> None:
    """T2-FA10-05: pytest --collect-only collects all 10 spec modules + e2e."""
    proc = subprocess.run(
        [get_python_bin(), "-m", "pytest", "--collect-only", "-q"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    expected = [
        "test_models.py",
        "test_security_ssrf.py",
        "test_deterministic_eval.py",
        "test_ollama_provider.py",
        "test_semantic_eval.py",
        "test_comparator.py",
        "test_doc_diff_and_proposals.py",
        "test_demo_assistant.py",
        "test_runner_e2e.py",
        "test_live_ollama.py",
        "tests/e2e/",
    ]
    for mod in expected:
        assert mod in proc.stdout, f"Missing collected module: {mod}"
