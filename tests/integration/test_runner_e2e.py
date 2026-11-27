"""Offline real-server integration tests for EvaluationRunner and compare_reports."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from demo_assistant.app import create_app
from docguard.connector.http_client import SafeAssistantClient
from docguard.engine import EvaluationRunner, compare_reports, run_evaluation
from docguard.llm import FakeLLMProvider, LLMProviderError, OllamaProvider
from docguard.models import CaseVerdict, Dataset, RunReport, TestCase

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"


@pytest.fixture(autouse=True)
def _force_offline_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure all tests in this module stay 100% offline with unreachable Ollama."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")


@contextmanager
def _run_real_server(
    *,
    docs_version: str = "v1",
    generator_mode: str = "template",
    fault_mode: str = "none",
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


def _load_dataset(version: str) -> Dataset:
    path = DATASETS_DIR / f"cloudpulse_{version}.json"
    return Dataset.model_validate_json(path.read_text(encoding="utf-8"))


def test_v1_clean_full_suite_with_fake_llm_and_json_roundtrip() -> None:
    """Real v1 server + cloudpulse_v1.json + FakeLLMProvider -> 15/15 pass and JSON round-trip."""
    ds_v1 = _load_dataset("v1")
    llm = FakeLLMProvider(
        default_response=json.dumps(
            {"passed": True, "score": 0.94, "reasoning": "Accurate v1 response."}
        )
    )

    with (
        _run_real_server(docs_version="v1", fault_mode="none") as base_url,
        SafeAssistantClient(base_url, allow_localhost=True) as client,
    ):
        report = run_evaluation(ds_v1, client, llm, use_semantic=True)

    assert len(report.results) == 15
    assert report.metrics.total_cases == 15
    assert report.metrics.passed_cases == 15
    assert report.metrics.failed_cases == 0
    assert report.metrics.error_count == 0
    assert report.metrics.error_rate == 0.0
    assert report.pass_rate == 1.0
    assert report.overall_score == pytest.approx(0.97)
    assert report.target_url == base_url
    assert report.llm_model == "fake-qwen2.5:7b"
    assert report.run_id.startswith("run-")
    assert len(llm.calls) == 15
    assert all(r.passed for r in report.results)
    assert all(r.semantic is not None and r.semantic.passed for r in report.results)

    reloaded = RunReport.model_validate_json(report.model_dump_json())
    assert reloaded == report


def test_v1_clean_deterministic_only_and_runner_validation() -> None:
    """use_semantic=False -> 15/15 pass, semantic is None, llm_model=='none'; invalid args fail."""
    ds_v1 = _load_dataset("v1")
    with (
        _run_real_server(docs_version="v1", fault_mode="none") as base_url,
        SafeAssistantClient(base_url, allow_localhost=True) as client,
    ):
        with pytest.raises(ValueError, match="llm"):
            EvaluationRunner(client, llm=None, use_semantic=True)
        with pytest.raises(ValueError, match="model"):
            EvaluationRunner(client, llm=FakeLLMProvider(), model="   ")

        runner = EvaluationRunner(client, llm=None, use_semantic=False)
        report = runner.run(ds_v1)

        empty_ds = Dataset(name="empty", version="1.0.0", source_revision="v1", cases=[])
        empty_report = runner.run(empty_ds)

    assert len(report.results) == 15
    assert report.metrics.passed_cases == 15
    assert report.pass_rate == 1.0
    assert report.overall_score == 1.0
    assert report.llm_model == "none"
    assert report.metrics.total_estimated_tokens == 0
    assert all(r.semantic is None for r in report.results)

    assert empty_report.metrics.total_cases == 0
    assert empty_report.pass_rate == 0.0
    assert empty_report.overall_score == 0.0
    assert empty_report.results == []


def test_v2_clean_vs_v2_stale_pricing_detects_true_regression() -> None:
    """v2 clean vs v2 stale_pricing flags TRUE_REGRESSION on cp-01 only."""
    ds_v2 = _load_dataset("v2")
    llm_base = FakeLLMProvider(
        default_response=json.dumps({"passed": True, "score": 0.96, "reasoning": "Accurate."})
    )

    def _stale_aware_responder(messages: Any) -> str:
        user_msg = messages[-1].content
        if "100 daily" in user_msg and "Expected answer: The CloudPulse Free plan" in user_msg:
            return json.dumps(
                {
                    "passed": False,
                    "score": 0.20,
                    "reasoning": "Returned stale quota 100 instead of 500.",
                }
            )
        return json.dumps({"passed": True, "score": 0.96, "reasoning": "Accurate."})

    llm_cand = FakeLLMProvider(responder=_stale_aware_responder)

    with (
        _run_real_server(docs_version="v2", fault_mode="none") as clean_url,
        SafeAssistantClient(clean_url, allow_localhost=True) as clean_client,
    ):
        baseline = run_evaluation(ds_v2, clean_client, llm_base, use_semantic=True)

    with (
        _run_real_server(docs_version="v2", fault_mode="stale_pricing") as stale_url,
        SafeAssistantClient(stale_url, allow_localhost=True) as stale_client,
    ):
        candidate = run_evaluation(ds_v2, stale_client, llm_cand, use_semantic=True)

    assert baseline.metrics.passed_cases == 15
    assert candidate.metrics.passed_cases == 14

    diff = compare_reports(baseline, candidate)
    assert diff.has_true_regression is True
    assert diff.true_regressions == 1
    assert diff.unchanged_pass == 14
    verdicts = {d.case_id: d.verdict for d in diff.case_diffs}
    assert verdicts["cp-01"] == CaseVerdict.TRUE_REGRESSION


def test_v1_clean_vs_v2_clean_classifies_doc_evolution_and_no_docs_version_override() -> None:
    """v1 vs v2 clean -> has_true_regression=False, doc_evolutions=2, unchanged_pass=13."""
    ds_v1 = _load_dataset("v1")
    ds_v2 = _load_dataset("v2")
    llm_v1 = FakeLLMProvider()
    llm_v2 = FakeLLMProvider()

    with (
        _run_real_server(docs_version="v1", fault_mode="none") as v1_url,
        SafeAssistantClient(v1_url, allow_localhost=True) as v1_client,
    ):
        report_v1 = run_evaluation(ds_v1, v1_client, llm_v1, use_semantic=True)

    with (
        _run_real_server(docs_version="v2", fault_mode="none") as v2_url,
        SafeAssistantClient(v2_url, allow_localhost=True) as v2_client,
    ):
        report_v2 = run_evaluation(ds_v2, v2_client, llm_v2, use_semantic=True)
        # Also verify runner does NOT pass docs_version override on v2 server
        v1_on_v2_report = run_evaluation(ds_v1, v2_client, llm=None, use_semantic=False)

    diff = compare_reports(report_v1, report_v2)
    assert diff.has_true_regression is False
    assert diff.true_regressions == 0
    assert diff.doc_evolutions == 2
    assert diff.unchanged_pass == 13
    verdicts = {d.case_id: d.verdict for d in diff.case_diffs}
    assert verdicts["cp-01"] == CaseVerdict.DOC_EVOLUTION
    assert verdicts["cp-11"] == CaseVerdict.DOC_EVOLUTION

    v1_on_v2_failed = {r.case_id for r in v1_on_v2_report.results if not r.passed}
    assert {"cp-01", "cp-11"}.issubset(v1_on_v2_failed)


def test_fault_modes_resilient_continuation_and_technical_metrics() -> None:
    """missing_citation, empty_answer, wrong_fact, high_latency, http_500 aggregate cleanly."""
    ds_v1 = _load_dataset("v1")
    subset = Dataset(
        name="fault-subset",
        version="1.0.0",
        source_revision="v1",
        cases=[
            ds_v1.cases[0].model_copy(update={"max_latency_ms": 50.0}),
            ds_v1.cases[1].model_copy(update={"max_latency_ms": 50.0}),
            ds_v1.cases[2].model_copy(update={"max_latency_ms": 50.0}),
        ],
    )

    # 1. missing_citation
    with (
        _run_real_server(docs_version="v1", fault_mode="missing_citation") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        r_miss = run_evaluation(subset, client, llm=None, use_semantic=False)
    assert len(r_miss.results) == 3
    assert all(not r.passed for r in r_miss.results)
    assert all(0.0 < r.score < 1.0 for r in r_miss.results)
    assert r_miss.metrics.error_count == 0

    # 2. empty_answer (with semantic enabled: semantic short-circuits without calling LLM)
    llm_unused = FakeLLMProvider()
    with (
        _run_real_server(docs_version="v1", fault_mode="empty_answer") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        r_empty = run_evaluation(subset, client, llm=llm_unused, use_semantic=True)
    assert len(r_empty.results) == 3
    assert r_empty.metrics.passed_cases == 0
    assert len(llm_unused.calls) == 0
    assert all(r.semantic is not None and not r.semantic.passed for r in r_empty.results)

    # 3. wrong_fact
    with (
        _run_real_server(docs_version="v1", fault_mode="wrong_fact") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        r_wrong = run_evaluation(subset, client, llm=None, use_semantic=False)
    assert len(r_wrong.results) == 3
    assert r_wrong.metrics.passed_cases == 0

    # 4. high_latency with max_latency_ms=50ms and server delay=0.12s
    with (
        _run_real_server(
            docs_version="v1", fault_mode="high_latency", latency_delay_s=0.12
        ) as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        r_lat = run_evaluation(subset, client, llm=None, use_semantic=False)
    assert len(r_lat.results) == 3
    assert r_lat.metrics.passed_cases == 0
    assert r_lat.metrics.latency_p50_ms >= 100.0
    assert r_lat.metrics.latency_p95_ms >= r_lat.metrics.latency_p50_ms

    # 5. http_500
    with (
        _run_real_server(docs_version="v1", fault_mode="http_500") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        r_500 = run_evaluation(subset, client, llm=FakeLLMProvider(), use_semantic=True)
    assert len(r_500.results) == 3
    assert r_500.metrics.passed_cases == 0
    assert r_500.metrics.error_count == 3
    assert r_500.metrics.error_rate == 1.0
    assert all(r.http_status == 500 for r in r_500.results)


def test_mid_suite_llm_provider_error_captured_without_aborting() -> None:
    """FakeLLMProvider(fail_on_call=2) records SemanticResult.error without aborting run."""
    ds_v1 = _load_dataset("v1")
    subset = Dataset(
        name="mid-llm-fail",
        version="1.0.0",
        source_revision="v1",
        cases=ds_v1.cases[:3],
    )
    llm = FakeLLMProvider(
        fail_on_call=2,
        error=LLMProviderError("simulated mid-suite judge failure"),
        default_response=json.dumps({"passed": True, "score": 0.9, "reasoning": "ok"}),
    )

    with (
        _run_real_server(docs_version="v1", fault_mode="none") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        report = run_evaluation(subset, client, llm=llm, use_semantic=True)

    assert len(report.results) == 3
    assert report.metrics.passed_cases == 2
    assert report.metrics.failed_cases == 1
    assert report.metrics.error_count == 1
    assert report.metrics.error_rate == pytest.approx(1.0 / 3.0)
    assert report.results[0].passed is True
    assert report.results[1].passed is False
    assert report.results[1].semantic is not None
    assert report.results[1].semantic.error == "simulated mid-suite judge failure"
    assert report.results[2].passed is True


def test_ollama_provider_mock_transport_wired_into_run_evaluation() -> None:
    """OllamaProvider(transport=httpx.MockTransport(...)) verifies wire JSON offline."""
    ds_v1 = _load_dataset("v1")
    subset = Dataset(
        name="ollama-wire",
        version="1.0.0",
        source_revision="v1",
        cases=list(ds_v1.cases[:2])
        + [
            TestCase(
                id="cp-03-copy",
                question=ds_v1.cases[2].question,
                expected_answer=ds_v1.cases[2].expected_answer,
                source_doc=ds_v1.cases[2].source_doc,
                source_revision="v1",
                required_keywords=ds_v1.cases[2].required_keywords,
                expected_sources=ds_v1.cases[2].expected_sources,
            )
        ],
    )

    wire_requests: list[dict[str, Any]] = []

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content.decode("utf-8"))
        wire_requests.append(payload)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "passed": True,
                            "score": 0.92,
                            "reasoning": "Answer aligns with documentation.",
                        }
                    ),
                },
                "done": True,
                "prompt_eval_count": 40,
                "eval_count": 20,
            },
        )

    ollama = OllamaProvider(
        base_url="http://mock-ollama.local:11434",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(_ollama_handler),
    )

    with (
        _run_real_server(docs_version="v1", fault_mode="none") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        report = run_evaluation(
            subset, client, ollama, use_semantic=True, model="qwen2.5:14b"
        )

    assert len(wire_requests) == 3
    for payload in wire_requests:
        assert payload["stream"] is False
        assert payload["format"] == "json"
        assert payload["model"] == "qwen2.5:14b"
        assert len(payload["messages"]) == 2

    assert report.llm_model == "qwen2.5:14b"
    assert report.metrics.passed_cases == 3
    assert report.metrics.total_estimated_tokens == 180
    assert report.pass_rate == 1.0
