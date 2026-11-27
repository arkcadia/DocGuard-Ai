"""Tier 1 E2E tests: Feature Coverage (65 isolated happy-path cases)."""

from __future__ import annotations

import json
import subprocess
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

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
    get_cli_help,
    get_fake_llm_calls,
    get_python_bin,
    load_cloudpulse_dataset,
    make_assistant_response,
    make_fake_llm,
    run_cli_subprocess,
    run_demo_assistant_server,
    run_demo_subprocess,
    run_ollama_stub,
)

# ---------------------------------------------------------------------------
# FA1: Packaging, CLI Entrypoint & Project Compliance (T1-FA1-01 .. T1-FA1-06)
# ---------------------------------------------------------------------------


def test_t1_fa1_01_docguard_cli_help() -> None:
    """T1-FA1-01: Installed docguard CLI --help lists all 4 subcommands."""
    proc = run_cli_subprocess(["--help"])
    assert proc.returncode == 0
    for cmd in ("run", "compare", "propose", "demo"):
        assert cmd in proc.stdout


def test_t1_fa1_02_import_packages_isolated_subprocess() -> None:
    """T1-FA1-02: Import docguard subpackages and demo_assistant cleanly."""
    script = (
        "import docguard, demo_assistant; "
        "import docguard.models, docguard.connector, docguard.llm, "
        "docguard.evaluators, docguard.engine, docguard.proposals, "
        "docguard.cli"
    )
    proc = subprocess.run(
        [get_python_bin(), "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_t1_fa1_03_pyproject_metadata_and_dependencies() -> None:
    """T1-FA1-03: Verify pyproject.toml runtime/dev deps and Python >=3.11."""
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    data = tomllib.loads(raw)
    proj = data["project"]
    assert "3.11" in proj["requires-python"]
    deps = " ".join(proj["dependencies"]).lower()
    for pkg in ("pydantic", "httpx", "fastapi", "uvicorn", "typer", "rich"):
        assert pkg in deps
    dev_deps = " ".join(proj["optional-dependencies"]["dev"]).lower()
    for pkg in ("pytest", "ruff", "mypy"):
        assert pkg in dev_deps
    assert proj["scripts"]["docguard"] == "docguard.cli.main:app"


def test_t1_fa1_04_repository_layout_matches_spec() -> None:
    """T1-FA1-04: Verify repository layout directories/files per SPEC.md."""
    expected_paths = [
        "SPEC.md",
        "README.md",
        "pyproject.toml",
        "src/docguard/models/dataset.py",
        "src/docguard/models/report.py",
        "src/docguard/models/proposal.py",
        "src/docguard/connector/security.py",
        "src/docguard/connector/http_client.py",
        "src/docguard/llm/base.py",
        "src/docguard/llm/ollama.py",
        "src/docguard/llm/fake.py",
        "src/docguard/evaluators/deterministic.py",
        "src/docguard/evaluators/semantic.py",
        "src/docguard/evaluators/metrics.py",
        "src/docguard/engine/runner.py",
        "src/docguard/engine/comparator.py",
        "src/docguard/proposals/doc_diff.py",
        "src/docguard/proposals/generator.py",
        "src/docguard/cli/main.py",
        "demo_assistant/app.py",
        "demo_assistant/retriever.py",
        "demo_assistant/generator.py",
        "datasets/cloudpulse_v1.json",
        "datasets/cloudpulse_v2.json",
        "scripts/run_e2e_demo.py",
        "tests/conftest.py",
    ]
    for rel in expected_paths:
        assert (REPO_ROOT / rel).exists(), f"Missing required path: {rel}"


def test_t1_fa1_05_no_explicit_non_goals_in_repo() -> None:
    """T1-FA1-05: Confirm zero Explicit Non-Goals exist in repo/pyproject."""
    forbidden_dirs = [
        REPO_ROOT / "frontend",
        REPO_ROOT / ".github" / "workflows",
        REPO_ROOT / "k8s",
        REPO_ROOT / "kubernetes",
    ]
    for path in forbidden_dirs:
        assert not path.exists(), f"Forbidden directory found: {path}"
    for name in ("docker-compose.yml", "docker-compose.yaml", "package.json"):
        assert not (REPO_ROOT / name).exists(), f"Forbidden file: {name}"
    py_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for term in (
        "sqlalchemy",
        "alembic",
        "pgvector",
        "psycopg",
        "redis",
        "celery",
        "langgraph",
        "tailwindcss",
    ):
        assert term not in py_text


def test_t1_fa1_06_offline_unit_integration_pytest_skips_live_ollama() -> None:
    """T1-FA1-06: Offline unit+integration pytest passes and skips live_ollama."""
    proc = subprocess.run(
        [
            get_python_bin(),
            "-m",
            "pytest",
            "tests/unit",
            "tests/integration",
            "-rs",
        ],
        cwd=str(REPO_ROOT),
        env=clean_cli_env({"OLLAMA_BASE_URL": "http://127.0.0.1:1"}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "skipped" in proc.stdout.lower()


# ---------------------------------------------------------------------------
# FA2: Core Pydantic Schemas (T1-FA2-01 .. T1-FA2-06)
# ---------------------------------------------------------------------------


def test_t1_fa2_01_testcase_minimal_and_full_construction() -> None:
    """T1-FA2-01: TestCase retains defaults and accepts optional overrides."""
    from docguard.models.dataset import TestCase

    minimal = TestCase(
        id="tc-min",
        question="What is CloudPulse?",
        expected_answer="A cloud monitoring platform.",
        source_doc="overview.md",
        source_revision="v1",
    )
    assert minimal.min_semantic_score == 0.7
    assert minimal.required_keywords == []
    assert minimal.forbidden_keywords == []
    assert minimal.regex_patterns == []
    assert minimal.expected_sources == []
    assert minimal.max_latency_ms is None
    assert minimal.tags == []
    assert minimal.metadata == {}

    full = TestCase(
        id="tc-full",
        question="Daily free requests?",
        expected_answer="100 requests per day.",
        source_doc="pricing.md",
        source_revision="v1",
        required_keywords=["100"],
        forbidden_keywords=["500"],
        regex_patterns=[r"\b100\b"],
        expected_sources=["pricing.md"],
        min_semantic_score=0.85,
        max_latency_ms=500.0,
        tags=["pricing"],
        metadata={"tier": "free"},
    )
    assert full.min_semantic_score == 0.85
    assert full.max_latency_ms == 500.0
    assert full.metadata == {"tier": "free"}


def test_t1_fa2_02_dataset_json_roundtrip() -> None:
    """T1-FA2-02: Dataset round-trips cleanly via model_validate_json."""
    from docguard.models.dataset import Dataset, TestCase

    ds = Dataset(
        name="sample",
        version="1.0",
        source_revision="v1",
        description="Test dataset",
        cases=[
            TestCase(
                id="c1",
                question="Q1?",
                expected_answer="A1.",
                source_doc="a.md",
                source_revision="v1",
            ),
            TestCase(
                id="c2",
                question="Q2?",
                expected_answer="A2.",
                source_doc="b.md",
                source_revision="v1",
            ),
        ],
    )
    dumped = ds.model_dump_json()
    restored = Dataset.model_validate_json(dumped)
    assert restored.name == ds.name
    assert restored.source_revision == "v1"
    assert [c.id for c in restored.cases] == ["c1", "c2"]


def test_t1_fa2_03_run_report_json_roundtrip() -> None:
    """T1-FA2-03: RunReport serializes and validates losslessly."""
    from docguard.models.report import (
        AssertionCheck,
        CaseResult,
        DeterministicResult,
        RunReport,
        SemanticResult,
        TechnicalMetrics,
    )

    report = RunReport(
        run_id="run-001",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        dataset_name="cloudpulse",
        dataset_version="v1",
        source_revision="v1",
        target_url="http://127.0.0.1:8000",
        llm_model="fake",
        metrics=TechnicalMetrics(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            error_count=0,
            error_rate=0.0,
            latency_p50_ms=10.5,
            latency_p95_ms=10.5,
            total_estimated_tokens=50,
        ),
        pass_rate=1.0,
        overall_score=0.95,
        results=[
            CaseResult(
                case_id="c1",
                question="Q?",
                source_doc="pricing.md",
                source_revision="v1",
                answer="100 requests",
                sources=["pricing.md"],
                http_status=200,
                latency_ms=10.5,
                deterministic=DeterministicResult(
                    passed=True,
                    score=1.0,
                    checks=[AssertionCheck(name="kw", passed=True)],
                ),
                semantic=SemanticResult(
                    passed=True,
                    score=0.9,
                    reasoning="Accurate",
                    judge_model="fake",
                    estimated_tokens=50,
                ),
                passed=True,
                score=0.95,
            )
        ],
    )
    restored = RunReport.model_validate_json(report.model_dump_json())
    assert restored.run_id == "run-001"
    assert restored.pass_rate == 1.0
    assert restored.results[0].semantic is not None
    assert restored.results[0].semantic.score == 0.9


def test_t1_fa2_04_diff_report_all_case_verdict_values() -> None:
    """T1-FA2-04: DiffReport supports all 7 CaseVerdict enum values."""
    from docguard.models.report import CaseDiff, CaseVerdict, DiffReport

    verdicts = [
        CaseVerdict.UNCHANGED_PASS,
        CaseVerdict.UNCHANGED_FAIL,
        CaseVerdict.IMPROVEMENT,
        CaseVerdict.TRUE_REGRESSION,
        CaseVerdict.DOC_EVOLUTION,
        CaseVerdict.ADDED,
        CaseVerdict.REMOVED,
    ]
    expected_strings = {
        "unchanged_pass",
        "unchanged_fail",
        "improvement",
        "true_regression",
        "doc_evolution",
        "added",
        "removed",
    }
    assert {v.value for v in verdicts} == expected_strings

    diffs = [
        CaseDiff(case_id=f"c-{i}", verdict=v, reason=v.value)
        for i, v in enumerate(verdicts)
    ]
    report = DiffReport(
        baseline_run_id="base",
        candidate_run_id="cand",
        has_true_regression=True,
        true_regressions=1,
        doc_evolutions=1,
        improvements=1,
        unchanged_pass=1,
        unchanged_fail=1,
        added=1,
        removed=1,
        case_diffs=diffs,
    )
    payload = json.loads(report.model_dump_json())
    assert payload["has_true_regression"] is True
    assert {d["verdict"] for d in payload["case_diffs"]} == expected_strings


@pytest.mark.parametrize(
    "change_type",
    ["added", "modified", "deleted"],
    ids=["T1-FA2-05-added", "T1-FA2-05-modified", "T1-FA2-05-deleted"],
)
def test_t1_fa2_05_test_proposal_valid_change_types(change_type: Any) -> None:
    """T1-FA2-05: TestProposal validates added, modified, deleted change_types."""
    from docguard.models.proposal import TestProposal

    prop = TestProposal(
        proposal_id=f"p-{change_type}",
        source_file="pricing.md",
        section="Free Plan",
        change_type=change_type,
        source_revision="v2",
        question="What changed?",
        expected_answer="500 requests.",
        required_keywords=["500"],
        expected_sources=["pricing.md"],
        rationale="Docs updated.",
        diff_excerpt="+ 500",
    )
    assert prop.change_type == change_type
    assert prop.section == "Free Plan"


def test_t1_fa2_06_proposal_batch_json_roundtrip() -> None:
    """T1-FA2-06: ProposalBatch round-trips JSON preserving order and fields."""
    from docguard.models.proposal import ProposalBatch, TestProposal

    batch = ProposalBatch(
        source_revision="v2",
        changed_files=["pricing.md", "sla.md"],
        proposals=[
            TestProposal(
                proposal_id="p1",
                source_file="pricing.md",
                change_type="modified",
                source_revision="v2",
                question="Free limit?",
                expected_answer="500 requests/day.",
                rationale="Quota increased.",
            ),
            TestProposal(
                proposal_id="p2",
                source_file="sla.md",
                change_type="added",
                source_revision="v2",
                question="Enterprise SLA?",
                expected_answer="99.99%.",
                rationale="New doc added.",
            ),
        ],
    )
    restored = ProposalBatch.model_validate_json(batch.model_dump_json())
    assert restored.source_revision == "v2"
    assert restored.changed_files == ["pricing.md", "sla.md"]
    assert [p.proposal_id for p in restored.proposals] == ["p1", "p2"]


# ---------------------------------------------------------------------------
# FA3: SSRF Security Validator & Safe HTTP Client (T1-FA3-01 .. T1-FA3-06)
# ---------------------------------------------------------------------------


def test_t1_fa3_01_validate_public_https_url() -> None:
    """T1-FA3-01: Public HTTPS URL passes validate_assistant_url."""
    from docguard.connector.security import validate_assistant_url

    result = validate_assistant_url("https://api.example.com/v1", resolve_dns=False)
    assert result.startswith("https://api.example.com")


def test_t1_fa3_02_validate_public_ipv4_url() -> None:
    """T1-FA3-02: Public IPv4 URL passes validate_assistant_url."""
    from docguard.connector.security import validate_assistant_url

    result = validate_assistant_url("http://93.184.216.34:8080", resolve_dns=False)
    assert "93.184.216.34:8080" in result


def test_t1_fa3_03_validate_loopback_when_allow_localhost_true() -> None:
    """T1-FA3-03: Loopback URLs accepted when allow_localhost=True."""
    from docguard.connector.security import validate_assistant_url

    for url in (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000",
    ):
        validated = validate_assistant_url(
            url, allow_localhost=True, resolve_dns=False
        )
        assert validated.startswith("http://")


def test_t1_fa3_04_safe_client_health_against_real_demo_assistant() -> None:
    """T1-FA3-04: SafeAssistantClient.health() queries real demo_assistant."""
    from docguard.connector.http_client import SafeAssistantClient

    fastapi_app = create_demo_app(docs_version="v1", fault_mode="none")
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(fastapi_app),
    ) as client:
        health = client.health()
    assert health["status"] == "ok"
    assert health["docs_version"] == "v1"
    assert health["fault_mode"] == "none"
    assert health["source_revision"]


def test_t1_fa3_05_safe_client_ask_against_real_demo_assistant() -> None:
    """T1-FA3-05: SafeAssistantClient.ask() against real HTTP demo_assistant."""
    from docguard.connector.http_client import SafeAssistantClient

    with (
        run_demo_assistant_server(docs_version="v1", fault_mode="none") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        resp = client.ask("How many free daily requests does CloudPulse allow?")
        assert resp.http_status == 200
        assert resp.answer.strip()
        assert len(resp.sources) >= 1
        assert resp.latency_ms > 0.0
        assert resp.error is None


def test_t1_fa3_06_safe_client_forwards_fault_header() -> None:
    """T1-FA3-06: SafeAssistantClient forwards X-Fault-Mode header cleanly."""
    from docguard.connector.http_client import SafeAssistantClient

    fastapi_app = create_demo_app(docs_version="v1", fault_mode="none")
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(fastapi_app),
    ) as client:
        resp = client.ask(
            "What is the free plan limit?",
            headers={"X-Fault-Mode": "missing_citation"},
        )
    assert resp.http_status == 200
    assert resp.sources == []


# ---------------------------------------------------------------------------
# FA4: Pluggable LLM Layer (T1-FA4-01 .. T1-FA4-06)
# ---------------------------------------------------------------------------


def test_t1_fa4_01_providers_implement_llm_provider_abc() -> None:
    """T1-FA4-01: OllamaProvider and FakeLLMProvider implement LLMProvider."""
    from docguard.llm.base import LLMProvider
    from docguard.llm.ollama import OllamaProvider

    fake = make_fake_llm()
    ollama = OllamaProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"message": {"content": "ok"}})
        )
    )
    assert isinstance(fake, LLMProvider)
    assert isinstance(ollama, LLMProvider)
    assert isinstance(fake.model_name, str)
    assert isinstance(ollama.model_name, str)


def test_t1_fa4_02_llm_message_and_response_structures() -> None:
    """T1-FA4-02: LLMMessage and LLMResponse fields are accessible and typed."""
    from docguard.llm.base import LLMMessage, LLMResponse

    msg = LLMMessage(role="user", content="Evaluate answer")
    resp = LLMResponse(content='{"score": 1.0}', model="qwen2.5:7b")
    assert msg.role == "user"
    assert msg.content == "Evaluate answer"
    assert resp.content == '{"score": 1.0}'
    assert resp.model == "qwen2.5:7b"


def test_t1_fa4_03_ollama_provider_default_wire_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-FA4-03: OllamaProvider sends POST /api/chat with qwen2.5:7b default."""
    from docguard.llm.base import LLMMessage
    from docguard.llm.ollama import OllamaProvider

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("DOCGUARD_OLLAMA_MODEL", raising=False)
    captured: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "message": {"role": "assistant", "content": "hello"},
                "done": True,
                "prompt_eval_count": 12,
                "eval_count": 5,
            },
        )

    provider = OllamaProvider(transport=httpx.MockTransport(_handler))
    resp = provider.generate([LLMMessage(role="user", content="hi")])
    assert len(captured) == 1
    req_url, payload = captured[0]
    assert req_url == "http://localhost:11434/api/chat"
    assert payload["model"] == "qwen2.5:7b"
    assert payload["stream"] is False
    assert resp.content == "hello"


def test_t1_fa4_04_ollama_provider_model_and_url_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-FA4-04: Explicit model overrides env var; trailing slash normalized."""
    from docguard.llm.base import LLMMessage
    from docguard.llm.ollama import OllamaProvider

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/")
    monkeypatch.setenv("DOCGUARD_OLLAMA_MODEL", "qwen2.5:14b")
    captured: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "{}"}},
        )

    provider = OllamaProvider(transport=httpx.MockTransport(_handler))
    assert provider.model_name == "qwen2.5:14b"
    provider.generate(
        [LLMMessage(role="user", content="json")],
        model="qwen2.5:32b",
        json_mode=True,
    )
    req_url, payload = captured[0]
    assert req_url == "http://127.0.0.1:11435/api/chat"
    assert payload["model"] == "qwen2.5:32b"
    assert payload.get("format") == "json"

    explicit_provider = OllamaProvider(
        model="qwen2.5:32b",
        transport=httpx.MockTransport(_handler),
    )
    assert explicit_provider.model_name == "qwen2.5:32b"
    explicit_provider.generate([LLMMessage(role="user", content="check")])
    assert captured[-1][1]["model"] == "qwen2.5:32b"


def test_t1_fa4_05_fake_llm_provider_deterministic_output() -> None:
    """T1-FA4-05: FakeLLMProvider generates deterministic offline responses."""
    from docguard.llm.base import LLMMessage, LLMResponse

    llm = make_fake_llm(responses=['{"passed": true, "score": 0.95}'])
    resp = llm.generate([LLMMessage(role="user", content="grade")])
    assert isinstance(resp, LLMResponse)
    assert "0.95" in resp.content


def test_t1_fa4_06_fake_llm_provider_records_calls() -> None:
    """T1-FA4-06: FakeLLMProvider records multiple generate() invocations."""
    from docguard.llm.base import LLMMessage

    llm = make_fake_llm(responses=["first", "second"])
    llm.generate(
        [LLMMessage(role="user", content="prompt-1")],
        model="m1",
        temperature=0.2,
        json_mode=True,
    )
    llm.generate([LLMMessage(role="user", content="prompt-2")])
    calls = get_fake_llm_calls(llm)
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# FA5: Demo Assistant Server, Retriever, Generator & Datasets (T1-FA5-01..08)
# ---------------------------------------------------------------------------


def test_t1_fa5_01_demo_assistant_health_v1_and_v2() -> None:
    """T1-FA5-01: GET /health returns expected metadata for v1 and v2."""
    for version in ("v1", "v2"):
        app = create_demo_app(docs_version=version, fault_mode="none")
        with httpx.Client(
            transport=SyncASGITransport(app), base_url="http://test"
        ) as client:
            res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["docs_version"] == version
        assert body["generator_mode"] == "template"
        assert body["fault_mode"] == "none"
        assert body["source_revision"]


def test_t1_fa5_02_demo_assistant_v1_pricing_100() -> None:
    """T1-FA5-02: POST /ask on v1 answers 100 free daily requests."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res = client.post(
            "/ask",
            json={"question": "How many daily requests are in the Free plan?"},
        )
    assert res.status_code == 200
    data = res.json()
    assert "100" in data["answer"]
    assert data["docs_version"] == "v1"
    assert len(data["sources"]) >= 1
    assert len(data["retrieved_chunks"]) >= 1


def test_t1_fa5_03_demo_assistant_v2_pricing_500() -> None:
    """T1-FA5-03: POST /ask on v2 answers 500 free daily requests."""
    v1_app = create_demo_app(docs_version="v1", fault_mode="none")
    v2_app = create_demo_app(docs_version="v2", fault_mode="none")
    with (
        httpx.Client(
            transport=SyncASGITransport(v1_app), base_url="http://test"
        ) as c1,
        httpx.Client(
            transport=SyncASGITransport(v2_app), base_url="http://test"
        ) as c2,
    ):
        r1 = c1.post("/ask", json={"question": "Free plan daily requests limit?"})
        r2 = c2.post("/ask", json={"question": "Free plan daily requests limit?"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    d2 = r2.json()
    assert "500" in d2["answer"]
    assert d2["docs_version"] == "v2"
    assert d2["source_revision"] != r1.json()["source_revision"]


def test_t1_fa5_04_retriever_covers_distinct_cloudpulse_topics() -> None:
    """T1-FA5-04: Retriever returns relevant sources across CloudPulse topics."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    queries = [
        "How do I authenticate with API keys or bearer tokens?",
        "What are the rate limits for requests?",
        "How do webhooks verify signatures?",
        "What is the uptime SLA guarantee?",
        "How do I complete the quickstart installation?",
    ]
    all_sources: set[str] = set()
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        for query in queries:
            res = client.post("/ask", json={"question": query})
            assert res.status_code == 200
            data = res.json()
            assert data["retrieved_chunks"]
            all_sources.update(data["sources"])
    assert len(all_sources) >= 2


def test_t1_fa5_05_retriever_is_deterministic() -> None:
    """T1-FA5-05: Identical queries produce identical chunks and sources."""
    app = create_demo_app(docs_version="v1", fault_mode="none")
    q = {"question": "What is the free plan daily request quota?"}
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        r1 = client.post("/ask", json=q).json()
        r2 = client.post("/ask", json=q).json()
    assert r1["sources"] == r2["sources"]
    assert r1["retrieved_chunks"] == r2["retrieved_chunks"]
    assert r1["answer"] == r2["answer"]


def test_t1_fa5_06_fault_mode_stale_pricing_on_v2() -> None:
    """T1-FA5-06: stale_pricing on v2 emits stale 100 figure."""
    app = create_demo_app(docs_version="v2", fault_mode="none")
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        res = client.post(
            "/ask",
            json={
                "question": "How many free daily requests are included?",
                "fault_mode": "stale_pricing",
            },
        )
    assert res.status_code == 200
    data = res.json()
    assert "100" in data["answer"]
    assert data["docs_version"] == "v2"


@pytest.mark.parametrize(
    "fault_mode",
    ["missing_citation", "wrong_fact", "empty_answer", "high_latency"],
    ids=[
        "T1-FA5-07-missing_citation",
        "T1-FA5-07-wrong_fact",
        "T1-FA5-07-empty_answer",
        "T1-FA5-07-high_latency",
    ],
)
def test_t1_fa5_07_fault_modes_behavior(fault_mode: str) -> None:
    """T1-FA5-07: Exercise missing_citation, wrong_fact, empty_answer, high_latency."""
    app = create_demo_app(
        docs_version="v1", fault_mode="none", latency_delay_s=0.15
    )
    with httpx.Client(
        transport=SyncASGITransport(app), base_url="http://test"
    ) as client:
        t0 = time.monotonic()
        res = client.post(
            "/ask",
            json={"question": "What is the free plan limit?"},
            headers={"X-Fault-Mode": fault_mode},
        )
        elapsed = time.monotonic() - t0
    assert res.status_code == 200
    data = res.json()
    if fault_mode == "missing_citation":
        assert data["sources"] == []
    elif fault_mode == "wrong_fact":
        assert data["answer"].strip() != ""
        assert data["fault_mode"] == "wrong_fact"
    elif fault_mode == "empty_answer":
        assert data["answer"] == ""
    elif fault_mode == "high_latency":
        assert elapsed >= 0.05


def test_t1_fa5_08_cloudpulse_datasets_valid_and_aligned() -> None:
    """T1-FA5-08: cloudpulse_v1.json and v2.json have 15 valid aligned cases."""
    ds_v1 = load_cloudpulse_dataset("v1")
    ds_v2 = load_cloudpulse_dataset("v2")
    assert len(ds_v1.cases) >= 15
    assert len(ds_v2.cases) >= 15
    assert ds_v1.source_revision != ds_v2.source_revision
    p1 = find_pricing_case(ds_v1)
    p2 = find_pricing_case(ds_v2)
    assert "100" in p1.expected_answer or "100" in p1.required_keywords
    assert "500" in p2.expected_answer or "500" in p2.required_keywords


# ---------------------------------------------------------------------------
# FA6: Evaluators & Technical Metrics Aggregator (T1-FA6-01 .. T1-FA6-07)
# ---------------------------------------------------------------------------


def test_t1_fa6_01_deterministic_eval_all_checks_pass() -> None:
    """T1-FA6-01: evaluate_deterministic returns passed=True, score=1.0."""
    from docguard.evaluators.deterministic import evaluate_deterministic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="det-1",
        question="Free limit?",
        expected_answer="100 requests per day.",
        source_doc="pricing.md",
        source_revision="v1",
        required_keywords=["100", "requests"],
        forbidden_keywords=["500"],
        regex_patterns=[r"\b100\b"],
        expected_sources=["pricing.md"],
        max_latency_ms=250.0,
    )
    resp = make_assistant_response(
        answer="CloudPulse Free plan allows 100 requests per day.",
        sources=["pricing.md"],
        http_status=200,
        latency_ms=25.0,
    )
    res = evaluate_deterministic(case, resp)
    assert res.passed is True
    assert res.score == 1.0
    assert res.failures == []
    assert all(chk.passed for chk in res.checks)


def test_t1_fa6_02_deterministic_eval_keywords_and_forbidden() -> None:
    """T1-FA6-02: Case-insensitive required keywords and absent forbidden pass."""
    from docguard.evaluators.deterministic import evaluate_deterministic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="det-2",
        question="Auth header?",
        expected_answer="Use Bearer token.",
        source_doc="auth.md",
        source_revision="v1",
        required_keywords=["bearer", "token"],
        forbidden_keywords=["basic auth"],
    )
    resp = make_assistant_response(
        answer="Pass a BEARER Token in Authorization header.",
        sources=["auth.md"],
    )
    res = evaluate_deterministic(case, resp)
    assert res.passed is True
    assert res.score == 1.0


def test_t1_fa6_03_deterministic_eval_partial_score_on_citation_mismatch() -> None:
    """T1-FA6-03: Expected source check passes/fails with fractional score."""
    from docguard.evaluators.deterministic import evaluate_deterministic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="det-3",
        question="Free quota?",
        expected_answer="100 requests.",
        source_doc="pricing.md",
        source_revision="v1",
        required_keywords=["100"],
        expected_sources=["pricing.md"],
    )
    passing = evaluate_deterministic(
        case,
        make_assistant_response(answer="100 requests", sources=["pricing.md"]),
    )
    assert passing.passed is True

    partial = evaluate_deterministic(
        case,
        make_assistant_response(answer="100 requests", sources=["other.md"]),
    )
    assert partial.passed is False
    assert 0.0 < partial.score < 1.0


def test_t1_fa6_04_semantic_eval_valid_json_passes() -> None:
    """T1-FA6-04: evaluate_semantic grades passing FakeLLMProvider response."""
    from docguard.evaluators.semantic import evaluate_semantic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="sem-1",
        question="Free plan?",
        expected_answer="100 daily requests.",
        source_doc="pricing.md",
        source_revision="v1",
        min_semantic_score=0.7,
    )
    llm = make_fake_llm(
        responses=[
            json.dumps(
                {
                    "passed": True,
                    "score": 0.92,
                    "reasoning": "Covers 100 daily requests accurately.",
                }
            )
        ]
    )
    res = evaluate_semantic(
        case,
        make_assistant_response(answer="Free tier gives 100 daily requests."),
        llm,
    )
    assert res.passed is True
    assert res.score >= 0.9
    assert res.judge_model
    assert res.error is None


def test_t1_fa6_05_semantic_eval_enforces_min_semantic_score() -> None:
    """T1-FA6-05: Score below min_semantic_score produces passed=False."""
    from docguard.evaluators.semantic import evaluate_semantic
    from docguard.models.dataset import TestCase

    case = TestCase(
        id="sem-2",
        question="Free plan?",
        expected_answer="500 daily requests.",
        source_doc="pricing.md",
        source_revision="v2",
        min_semantic_score=0.8,
    )
    llm = make_fake_llm(
        responses=[
            json.dumps({"passed": True, "score": 0.45, "reasoning": "Wrong number"})
        ]
    )
    res = evaluate_semantic(
        case,
        make_assistant_response(answer="100 daily requests."),
        llm,
    )
    assert res.passed is False
    assert res.score < 0.8


def test_t1_fa6_06_metrics_aggregator_multi_case() -> None:
    """T1-FA6-06: compute_technical_metrics aggregates counts, p50, p95, tokens."""
    from docguard.evaluators.metrics import compute_technical_metrics
    from docguard.models.report import (
        CaseResult,
        DeterministicResult,
        SemanticResult,
    )

    latencies = [10.0, 20.0, 30.0, 40.0, 100.0]
    cases = [
        CaseResult(
            case_id=f"c-{i}",
            question="Q?",
            source_revision="v1",
            latency_ms=lat,
            error="boom" if i == 4 else None,
            deterministic=DeterministicResult(passed=(i < 3), score=1.0),
            semantic=SemanticResult(
                passed=(i < 3), score=0.9, estimated_tokens=20
            ),
            passed=(i < 3),
            score=0.9,
        )
        for i, lat in enumerate(latencies)
    ]
    metrics = compute_technical_metrics(cases)
    assert metrics.total_cases == 5
    assert metrics.passed_cases == 3
    assert metrics.failed_cases == 2
    assert metrics.error_count == 1
    assert metrics.error_rate == pytest.approx(0.2)
    assert metrics.latency_p50_ms == pytest.approx(30.0)
    assert metrics.latency_p95_ms >= 40.0
    assert metrics.total_estimated_tokens == 100


def test_t1_fa6_07_metrics_aggregator_single_case() -> None:
    """T1-FA6-07: compute_technical_metrics handles n=1 cleanly."""
    from docguard.evaluators.metrics import compute_technical_metrics
    from docguard.models.report import CaseResult, DeterministicResult

    single = CaseResult(
        case_id="only",
        question="Q?",
        source_revision="v1",
        latency_ms=42.5,
        deterministic=DeterministicResult(passed=True, score=1.0),
        passed=True,
        score=1.0,
    )
    metrics = compute_technical_metrics([single])
    assert metrics.total_cases == 1
    assert metrics.latency_p50_ms == pytest.approx(42.5)
    assert metrics.latency_p95_ms == pytest.approx(42.5)
    assert metrics.error_rate == 0.0


# ---------------------------------------------------------------------------
# FA7: Evaluation Runner & Baseline Comparator (T1-FA7-01 .. T1-FA7-07)
# ---------------------------------------------------------------------------


def test_t1_fa7_01_run_evaluation_full_v1_with_fake_llm() -> None:
    """T1-FA7-01: run_evaluation executes 15 v1 cases against demo_assistant."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation

    ds = load_cloudpulse_dataset("v1")
    app = create_demo_app(docs_version="v1", fault_mode="none")
    llm = make_fake_llm(
        default_response=json.dumps(
            {"passed": True, "score": 0.95, "reasoning": "Matches doc"}
        )
    )
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        report = run_evaluation(ds, client, llm=llm, use_semantic=True)
    assert len(report.results) == len(ds.cases)
    assert all(r.semantic is not None for r in report.results)
    assert report.metrics.total_cases == len(ds.cases)
    assert 0.0 <= report.pass_rate <= 1.0
    assert 0.0 <= report.overall_score <= 1.0


def test_t1_fa7_02_run_evaluation_deterministic_only() -> None:
    """T1-FA7-02: run_evaluation with use_semantic=False skips LLM judge."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation

    ds = load_cloudpulse_dataset("v1")
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        report = run_evaluation(ds, client, llm=None, use_semantic=False)
    assert len(report.results) == len(ds.cases)
    assert all(r.semantic is None for r in report.results)


def test_t1_fa7_03_run_report_traceability_metadata() -> None:
    """T1-FA7-03: RunReport captures dataset, target, model, run_id, timestamp."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation

    ds = load_cloudpulse_dataset("v1")
    app = create_demo_app(docs_version="v1", fault_mode="none")
    llm = make_fake_llm(
        default_response=json.dumps({"passed": True, "score": 0.9, "reasoning": "ok"}),
        model_name="fake-judge-v1",
    )
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        report = run_evaluation(ds, client, llm=llm, use_semantic=True)
    assert report.run_id
    assert isinstance(report.timestamp, datetime)
    assert report.dataset_name == ds.name
    assert report.dataset_version == ds.version
    assert report.source_revision == ds.source_revision
    assert "localhost:8000" in report.target_url
    assert report.llm_model


def _build_report(
    run_id: str,
    rev: str,
    cases: list[tuple[str, bool, float, str]],
) -> Any:
    """Build a synthetic RunReport for comparator testing."""
    from docguard.evaluators.metrics import compute_technical_metrics
    from docguard.models.report import CaseResult, DeterministicResult, RunReport

    results = [
        CaseResult(
            case_id=cid,
            question=f"Q {cid}",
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
    avg_score = (sum(r.score for r in results) / total) if total else 0.0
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
        overall_score=avg_score,
        results=results,
    )


def test_t1_fa7_04_compare_identical_passing_reports() -> None:
    """T1-FA7-04: Identical passing reports yield UNCHANGED_PASS only."""
    from docguard.engine.comparator import compare_reports
    from docguard.models.report import CaseVerdict

    base = _build_report("b", "v1", [("c1", True, 0.95, "v1")])
    cand = _build_report("c", "v1", [("c1", True, 0.95, "v1")])
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is False
    assert diff.true_regressions == 0
    assert diff.doc_evolutions == 0
    assert diff.case_diffs[0].verdict == CaseVerdict.UNCHANGED_PASS


def test_t1_fa7_05_compare_true_regression_unchanged_revision() -> None:
    """T1-FA7-05: True->False with unchanged source_revision -> TRUE_REGRESSION."""
    from docguard.engine.comparator import compare_reports
    from docguard.models.report import CaseVerdict

    base = _build_report("b", "v1", [("c1", True, 0.95, "v1")])
    cand = _build_report("c", "v1", [("c1", False, 0.20, "v1")])
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is True
    assert diff.true_regressions >= 1
    assert diff.case_diffs[0].verdict == CaseVerdict.TRUE_REGRESSION


def test_t1_fa7_06_compare_doc_evolution_changed_revision() -> None:
    """T1-FA7-06: Changed source_revision with shift -> DOC_EVOLUTION."""
    from docguard.engine.comparator import compare_reports
    from docguard.models.report import CaseVerdict

    base = _build_report("b", "v1", [("c1", True, 0.95, "v1")])
    cand = _build_report("c", "v2", [("c1", False, 0.40, "v2")])
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is False
    assert diff.doc_evolutions >= 1
    assert diff.case_diffs[0].verdict == CaseVerdict.DOC_EVOLUTION


def test_t1_fa7_07_compare_improvement_verdict() -> None:
    """T1-FA7-07: Fail->Pass on unchanged revision -> IMPROVEMENT."""
    from docguard.engine.comparator import compare_reports
    from docguard.models.report import CaseVerdict

    base = _build_report("b", "v1", [("c1", False, 0.30, "v1")])
    cand = _build_report("c", "v1", [("c1", True, 0.95, "v1")])
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is False
    assert diff.improvements >= 1
    assert diff.case_diffs[0].verdict == CaseVerdict.IMPROVEMENT


# ---------------------------------------------------------------------------
# FA8: Markdown Doc Diff Parser & Proposal Generator (T1-FA8-01 .. T1-FA8-06)
# ---------------------------------------------------------------------------


def test_t1_fa8_01_diff_directories_added_modified_deleted(tmp_path: Path) -> None:
    """T1-FA8-01: diff_directories detects added, modified, deleted .md files."""
    from docguard.proposals.doc_diff import diff_directories

    v1 = tmp_path / "v1"
    v2 = tmp_path / "v2"
    v1.mkdir()
    v2.mkdir()
    (v1 / "mod.md").write_text("# Old\n100\n", encoding="utf-8")
    (v2 / "mod.md").write_text("# New\n500\n", encoding="utf-8")
    (v1 / "gone.md").write_text("# Gone\n", encoding="utf-8")
    (v2 / "added.md").write_text("# Added\n", encoding="utf-8")

    diffs = diff_directories(v1, v2)
    by_type = {d.change_type for d in diffs}
    assert by_type == {"added", "modified", "deleted"}


def test_t1_fa8_02_diff_git_refs_on_temp_repo(
    temp_git_docs_repo: tuple[Path, str, str],
) -> None:
    """T1-FA8-02: diff_git_refs parses added/modified/deleted commits."""
    from docguard.proposals.doc_diff import diff_git_refs

    repo, v1_sha, v2_sha = temp_git_docs_repo
    diffs = diff_git_refs(repo, v1_sha, v2_sha)
    change_types = {d.change_type for d in diffs}
    assert {"added", "modified", "deleted"}.issubset(change_types)


def test_t1_fa8_03_diff_cloudpulse_v1_vs_v2_docs() -> None:
    """T1-FA8-03: diff_directories on demo_assistant v1 vs v2 detects pricing."""
    from docguard.proposals.doc_diff import diff_directories

    diffs = diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V2_DIR)
    assert len(diffs) >= 1
    combined = " ".join(str(d) for d in diffs)
    assert "pricing" in combined.lower()
    assert "500" in combined


def test_t1_fa8_04_generate_proposals_returns_valid_batch() -> None:
    """T1-FA8-04: generate_proposals returns validated ProposalBatch."""
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    diffs = diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V2_DIR)
    payload = json.dumps(
        {
            "proposals": [
                {
                    "proposal_id": "prop-1",
                    "source_file": "pricing.md",
                    "section": "Free Tier",
                    "change_type": "modified",
                    "source_revision": "v2",
                    "question": "Free daily request quota?",
                    "expected_answer": "500 requests per day.",
                    "required_keywords": ["500"],
                    "expected_sources": ["pricing.md"],
                    "rationale": "Updated quota.",
                    "diff_excerpt": "- 100\n+ 500",
                }
            ]
        }
    )
    llm = make_fake_llm(default_response=payload)
    batch = generate_proposals(diffs, llm, source_revision="v2")
    assert batch.source_revision == "v2"
    assert len(batch.proposals) >= 1
    assert batch.changed_files


def test_t1_fa8_05_generate_proposals_across_all_change_types(
    tmp_path: Path,
) -> None:
    """T1-FA8-05: generate_proposals preserves added, modified, deleted entries."""
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "a.md").write_text("old\n", encoding="utf-8")
    (d2 / "a.md").write_text("new\n", encoding="utf-8")
    (d1 / "b.md").write_text("removed\n", encoding="utf-8")
    (d2 / "c.md").write_text("added\n", encoding="utf-8")
    diffs = diff_directories(d1, d2)
    payload = json.dumps(
        {
            "proposals": [
                {
                    "proposal_id": "p-mod",
                    "source_file": "a.md",
                    "change_type": "modified",
                    "source_revision": "head",
                    "question": "Q mod?",
                    "expected_answer": "new",
                    "expected_sources": ["a.md"],
                    "rationale": "Modified.",
                    "diff_excerpt": "+new",
                },
                {
                    "proposal_id": "p-del",
                    "source_file": "b.md",
                    "change_type": "deleted",
                    "source_revision": "head",
                    "question": "Q del?",
                    "expected_answer": "Removed feature.",
                    "expected_sources": ["b.md"],
                    "rationale": "Deleted.",
                    "diff_excerpt": "-removed",
                },
                {
                    "proposal_id": "p-add",
                    "source_file": "c.md",
                    "change_type": "added",
                    "source_revision": "head",
                    "question": "Q add?",
                    "expected_answer": "added",
                    "expected_sources": ["c.md"],
                    "rationale": "Added.",
                    "diff_excerpt": "+added",
                },
            ]
        }
    )
    llm = make_fake_llm(default_response=payload)
    batch = generate_proposals(diffs, llm, source_revision="head")
    assert {p.change_type for p in batch.proposals} == {
        "added",
        "modified",
        "deleted",
    }


def test_t1_fa8_06_generate_proposals_forwards_model_override() -> None:
    """T1-FA8-06: generate_proposals passes model override to LLMProvider."""
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    diffs = diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V2_DIR)
    llm = make_fake_llm(default_response='{"proposals": []}')
    generate_proposals(diffs, llm, source_revision="v2", model="qwen2.5:14b")
    calls = get_fake_llm_calls(llm)
    assert len(calls) >= 1
    assert "qwen2.5:14b" in repr(calls[0])


# ---------------------------------------------------------------------------
# FA9: CLI Subcommands (T1-FA9-01 .. T1-FA9-08)
# ---------------------------------------------------------------------------


def test_t1_fa9_01_cli_run_writes_valid_run_report(tmp_path: Path) -> None:
    """T1-FA9-01: docguard run exits 0 and writes valid RunReport JSON."""
    from docguard.models.report import RunReport

    out_path = tmp_path / "report.json"
    with (
        run_demo_assistant_server(docs_version="v1", fault_mode="none") as url,
        run_ollama_stub() as stub,
    ):
        args = build_run_cli_args(
            dataset=DATASETS_DIR / "cloudpulse_v1.json",
            target=url,
            output=out_path,
            allow_localhost=True,
            fake_llm=True,
        )
        proc = run_cli_subprocess(
            args, env={"OLLAMA_BASE_URL": stub.base_url}
        )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert out_path.exists()
    report = RunReport.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert report.metrics.total_cases == 15


def test_t1_fa9_02_cli_run_no_semantic_mode(tmp_path: Path) -> None:
    """T1-FA9-02: docguard run with --no-semantic leaves semantic=None."""
    from docguard.models.report import RunReport

    out_path = tmp_path / "det_report.json"
    with run_demo_assistant_server(docs_version="v1", fault_mode="none") as url:
        args = build_run_cli_args(
            dataset=DATASETS_DIR / "cloudpulse_v1.json",
            target=url,
            output=out_path,
            allow_localhost=True,
            fake_llm=True,
            no_semantic=True,
        )
        proc = run_cli_subprocess(
            args, env={"OLLAMA_BASE_URL": "http://127.0.0.1:1"}
        )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    report = RunReport.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert all(r.semantic is None for r in report.results)


def test_t1_fa9_03_cli_compare_exits_zero_on_evolution(tmp_path: Path) -> None:
    """T1-FA9-03: docguard compare exits 0 when only DOC_EVOLUTION exists."""
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_p.write_text(
        _build_report("b", "v1", [("c1", True, 0.9, "v1")]).model_dump_json(),
        encoding="utf-8",
    )
    cand_p.write_text(
        _build_report("c", "v2", [("c1", False, 0.3, "v2")]).model_dump_json(),
        encoding="utf-8",
    )
    args = build_compare_cli_args(baseline=base_p, candidate=cand_p)
    proc = run_cli_subprocess(args)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "evolution" in proc.stdout.lower()


def test_t1_fa9_04_cli_compare_exits_one_on_true_regression(
    tmp_path: Path,
) -> None:
    """T1-FA9-04: docguard compare exits 1 and writes DiffReport on regression."""
    from docguard.models.report import DiffReport

    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    diff_p = tmp_path / "diff.json"
    base_p.write_text(
        _build_report("b", "v1", [("c1", True, 0.95, "v1")]).model_dump_json(),
        encoding="utf-8",
    )
    cand_p.write_text(
        _build_report("c", "v1", [("c1", False, 0.20, "v1")]).model_dump_json(),
        encoding="utf-8",
    )
    args = build_compare_cli_args(
        baseline=base_p, candidate=cand_p, output=diff_p
    )
    proc = run_cli_subprocess(args)
    assert proc.returncode == 1, proc.stdout + "\n" + proc.stderr
    diff = DiffReport.model_validate_json(diff_p.read_text(encoding="utf-8"))
    assert diff.has_true_regression is True


def test_t1_fa9_05_cli_propose_directory_diff(tmp_path: Path) -> None:
    """T1-FA9-05: docguard propose on local dirs writes ProposalBatch JSON."""
    from docguard.models.proposal import ProposalBatch

    out_p = tmp_path / "proposals.json"
    with run_ollama_stub() as stub:
        args = build_propose_cli_args(
            base_dir=DEMO_DOCS_V1_DIR,
            head_dir=DEMO_DOCS_V2_DIR,
            output=out_p,
            fake_llm=True,
        )
        proc = run_cli_subprocess(
            args, env={"OLLAMA_BASE_URL": stub.base_url}
        )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    batch = ProposalBatch.model_validate_json(out_p.read_text(encoding="utf-8"))
    assert len(batch.changed_files) >= 1


def test_t1_fa9_06_cli_propose_git_refs(
    temp_git_docs_repo: tuple[Path, str, str],
    tmp_path: Path,
) -> None:
    """T1-FA9-06: docguard propose on temp Git repo refs sets source_revision."""
    from docguard.models.proposal import ProposalBatch

    repo, v1_sha, v2_sha = temp_git_docs_repo
    out_p = tmp_path / "git_proposals.json"
    with run_ollama_stub() as stub:
        args = build_propose_cli_args(
            repo=repo,
            base_ref=v1_sha,
            head_ref=v2_sha,
            output=out_p,
            source_revision="v2",
            fake_llm=True,
        )
        proc = run_cli_subprocess(
            args, cwd=repo, env={"OLLAMA_BASE_URL": stub.base_url}
        )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    batch = ProposalBatch.model_validate_json(out_p.read_text(encoding="utf-8"))
    assert batch.source_revision == "v2"


def test_t1_fa9_07_cli_demo_help_and_offline_mode() -> None:
    """T1-FA9-07: docguard demo --help exits 0 and supports offline mode."""
    help_text = get_cli_help("demo")
    assert "demo" in help_text.lower()
    args, port, require_serve = build_demo_cli_args(prefer_serve=False)
    run_demo_subprocess(args, port=port, require_serve=require_serve)


def test_t1_fa9_08_cli_demo_serve_health_and_sigint() -> None:
    """T1-FA9-08: docguard demo server responds /health 200 and stops cleanly."""
    args, port, require_serve = build_demo_cli_args(prefer_serve=True)
    run_demo_subprocess(args, port=port, require_serve=require_serve)


# ---------------------------------------------------------------------------
# FA10: E2E Demo Script, Live Smoke Gating & Docs (T1-FA10-01 .. T1-FA10-05)
# ---------------------------------------------------------------------------


def test_t1_fa10_01_run_e2e_demo_script_offline() -> None:
    """T1-FA10-01: scripts/run_e2e_demo.py exits 0 offline."""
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


def test_t1_fa10_02_run_e2e_demo_proves_regression_and_evolution() -> None:
    """T1-FA10-02: run_e2e_demo.py output demonstrates regression & evolution."""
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
    assert proc.returncode == 0
    out = proc.stdout.lower()
    assert "regression" in out
    assert "evolution" in out
    assert "100" in out or "500" in out


def test_t1_fa10_03_live_ollama_tests_skipped_by_default() -> None:
    """T1-FA10-03: tests/integration/test_live_ollama.py skips without flag."""
    proc = subprocess.run(
        [
            get_python_bin(),
            "-m",
            "pytest",
            "tests/integration/test_live_ollama.py",
            "-rs",
        ],
        cwd=str(REPO_ROOT),
        env=clean_cli_env({"OLLAMA_BASE_URL": "http://127.0.0.1:1"}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode in (0, 5), proc.stdout + "\n" + proc.stderr
    assert "failed" not in proc.stdout.lower()
    assert "skipped" in proc.stdout.lower()


def test_t1_fa10_04_pytest_help_registers_live_ollama_option() -> None:
    """T1-FA10-04: --live-ollama option and live_ollama marker are registered."""
    proc = subprocess.run(
        [get_python_bin(), "-m", "pytest", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0
    assert "--live-ollama" in proc.stdout
    markers_proc = subprocess.run(
        [get_python_bin(), "-m", "pytest", "--markers"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert "live_ollama" in markers_proc.stdout


def test_t1_fa10_05_readme_documents_required_workflows() -> None:
    """T1-FA10-05: README.md documents install, CLI commands, demo, and live flag."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    for term in (
        "pip install",
        "docguard",
        "run",
        "compare",
        "propose",
        "demo",
        "run_e2e_demo.py",
        "--live-ollama",
    ):
        assert term in readme, f"README.md missing expected section/term: {term}"
