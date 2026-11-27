"""Tier 3 E2E tests: Cross-Feature Combinations (22 pairwise cases)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from .conftest import (
    DATASETS_DIR,
    DEMO_DOCS_V1_DIR,
    DEMO_DOCS_V2_DIR,
    SyncASGITransport,
    build_compare_cli_args,
    build_demo_cli_args,
    build_propose_cli_args,
    build_run_cli_args,
    create_demo_app,
    find_pricing_case,
    get_fake_llm_calls,
    load_cloudpulse_dataset,
    make_fake_llm,
    run_cli_subprocess,
    run_demo_assistant_server,
    run_demo_subprocess,
    run_ollama_stub,
    run_redirect_server,
)


def test_t3_01_full_pipeline_v1_clean_passes_all_cases() -> None:
    """T3-01: demo_assistant(v1,none) x SafeAssistantClient x runner passes 15/15."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation

    ds = load_cloudpulse_dataset("v1")
    llm = make_fake_llm(
        default_response=json.dumps(
            {"passed": True, "score": 0.95, "reasoning": "Grounded in v1."}
        )
    )
    with (
        run_demo_assistant_server(docs_version="v1", fault_mode="none") as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        report = run_evaluation(ds, client, llm=llm, use_semantic=True)

    assert report.metrics.total_cases == 15
    assert report.metrics.passed_cases == 15
    assert report.metrics.error_count == 0
    assert report.pass_rate == 1.0
    assert report.overall_score >= 0.7
    assert all(
        r.semantic is not None and r.semantic.passed for r in report.results
    )
    assert len(get_fake_llm_calls(llm)) == 15


def test_t3_02_stale_pricing_on_v2_fails_only_pricing_case() -> None:
    """T3-02: demo_assistant(v2,stale_pricing) fails pricing case, passes others."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation

    ds = load_cloudpulse_dataset("v2")
    pricing_case = find_pricing_case(ds)
    llm = make_fake_llm(
        default_response=json.dumps(
            {"passed": True, "score": 0.9, "reasoning": "Judge pass."}
        )
    )
    with (
        run_demo_assistant_server(
            docs_version="v2", fault_mode="stale_pricing"
        ) as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        report = run_evaluation(ds, client, llm=llm, use_semantic=True)

    by_id = {r.case_id: r for r in report.results}
    pricing_res = by_id[pricing_case.id]
    assert pricing_res.passed is False
    assert pricing_res.deterministic.passed is False
    assert "100" in pricing_res.answer
    other_passed = [
        r for r in report.results if r.case_id != pricing_case.id and r.passed
    ]
    assert len(other_passed) == len(ds.cases) - 1


def test_t3_03_missing_citation_fails_citation_check_preserving_answer() -> None:
    """T3-03: missing_citation clears sources while preserving answer text."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.evaluators.deterministic import evaluate_deterministic

    ds = load_cloudpulse_dataset("v1")
    case = next(c for c in ds.cases if c.expected_sources)
    app = create_demo_app(docs_version="v1", fault_mode="none")
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        resp = client.ask(
            case.question, headers={"X-Fault-Mode": "missing_citation"}
        )
    assert resp.http_status == 200
    assert resp.error is None
    assert resp.sources == []
    assert resp.answer.strip() != ""
    det = evaluate_deterministic(case, resp)
    assert det.passed is False
    assert any("expected_source" in f for f in det.failures)
    assert all(
        c.name.startswith("expected_source:")
        for c in det.checks
        if not c.passed
    )


def test_t3_04_empty_answer_fails_deterministic_and_semantic_cleanly() -> None:
    """T3-04: empty_answer fails deterministic and semantic without crashing."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation
    from docguard.models.dataset import Dataset

    ds = load_cloudpulse_dataset("v1")
    subset = Dataset(
        name="empty-sub",
        version=ds.version,
        source_revision=ds.source_revision,
        cases=ds.cases[:2],
    )
    app = create_demo_app(docs_version="v1", fault_mode="empty_answer")
    llm = make_fake_llm(
        default_response=json.dumps(
            {"passed": False, "score": 0.0, "reasoning": "Empty."}
        )
    )
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        report = run_evaluation(subset, client, llm=llm, use_semantic=True)
    assert all(r.http_status == 200 for r in report.results)
    assert all(r.error is None for r in report.results)
    assert all(r.answer == "" for r in report.results)
    assert all(r.passed is False for r in report.results)
    assert all(r.deterministic.passed is False for r in report.results)
    assert all(
        r.semantic is not None
        and r.semantic.passed is False
        and r.semantic.score == 0.0
        and r.semantic.error is None
        for r in report.results
    )


def test_t3_05_high_latency_triggers_latency_failure_and_p95_spike() -> None:
    """T3-05: high_latency exceeds max_latency_ms and raises latency_p95_ms."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation
    from docguard.models.dataset import Dataset

    ds = load_cloudpulse_dataset("v1")
    tight_case = ds.cases[0].model_copy(update={"max_latency_ms": 20.0})
    subset = Dataset(
        name="lat-sub",
        version=ds.version,
        source_revision=ds.source_revision,
        cases=[tight_case],
    )
    with (
        run_demo_assistant_server(
            docs_version="v1", fault_mode="high_latency", latency_delay_s=0.15
        ) as url,
        SafeAssistantClient(url, allow_localhost=True) as client,
    ):
        report = run_evaluation(subset, client, llm=None, use_semantic=False)

    assert report.results[0].http_status == 200
    assert report.results[0].error is None
    assert report.results[0].passed is False
    assert report.metrics.latency_p95_ms >= 100.0
    assert any(
        "max_latency_ms" in f for f in report.results[0].deterministic.failures
    )


def test_t3_06_partial_http_500_continues_suite_and_increments_errors() -> None:
    """T3-06: Partial HTTP 500 does not abort runner; error_rate reflects it."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation
    from docguard.models.dataset import Dataset

    ds = load_cloudpulse_dataset("v1")
    subset = Dataset(
        name="err-sub",
        version=ds.version,
        source_revision=ds.source_revision,
        cases=ds.cases[:4],
    )
    app = create_demo_app(docs_version="v1", fault_mode="none")
    asgi = SyncASGITransport(app)
    seen = 0

    def _mixed_handler(req: httpx.Request) -> httpx.Response:
        nonlocal seen
        seen += 1
        if seen == 2:
            return httpx.Response(500, text="Injected 500")
        return asgi.handle_request(req)

    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=httpx.MockTransport(_mixed_handler),
    ) as client:
        report = run_evaluation(subset, client, llm=None, use_semantic=False)
    assert len(report.results) == 4
    assert report.metrics.error_count == 1
    assert report.metrics.error_rate == pytest.approx(0.25)
    assert report.results[1].http_status == 500
    assert report.results[1].passed is False
    assert report.results[1].error is not None
    assert all(
        report.results[i].passed and report.results[i].http_status == 200
        for i in (0, 2, 3)
    )


def test_t3_07_diff_directories_added_md_to_proposals(tmp_path: Path) -> None:
    """T3-07: diff_directories + generate_proposals captures added .md."""
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    d1 = tmp_path / "v1"
    d2 = tmp_path / "v2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "overview.md").write_text("# Overview\nCloudPulse.\n", encoding="utf-8")
    (d2 / "overview.md").write_text("# Overview\nCloudPulse.\n", encoding="utf-8")
    (d2 / "sla_enterprise.md").write_text(
        "# Enterprise SLA\n99.99% uptime guarantee.\n", encoding="utf-8"
    )
    diffs = diff_directories(d1, d2)
    assert len(diffs) == 1
    assert diffs[0].source_file == "sla_enterprise.md"
    assert diffs[0].change_type == "added"
    llm = make_fake_llm(
        responses=[
            json.dumps(
                {
                    "proposals": [
                        {
                            "proposal_id": "p-sla",
                            "source_file": "sla_enterprise.md",
                            "change_type": "added",
                            "source_revision": "v2",
                            "question": "What is the Enterprise SLA uptime?",
                            "expected_answer": "99.99% uptime guarantee.",
                            "required_keywords": ["99.99%"],
                            "expected_sources": ["sla_enterprise.md"],
                            "rationale": "New Enterprise SLA doc added.",
                            "diff_excerpt": "+ 99.99% uptime guarantee.",
                        }
                    ]
                }
            )
        ]
    )
    batch = generate_proposals(diffs, llm, source_revision="v2")
    assert batch.changed_files == ["sla_enterprise.md"]
    assert any(
        p.change_type == "added" and "sla_enterprise.md" in p.source_file
        for p in batch.proposals
    )


def test_t3_08_diff_v1_v2_docs_to_pricing_proposal() -> None:
    """T3-08: diff_directories(v1, v2) + generate_proposals captures 100->500."""
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    diffs = diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V2_DIR)
    assert any(
        d.source_file == "pricing.md"
        and d.change_type == "modified"
        and "100" in d.diff_text
        and "500" in d.diff_text
        for d in diffs
    )
    llm = make_fake_llm(
        responses=[
            json.dumps(
                {
                    "proposals": [
                        {
                            "proposal_id": "p-price",
                            "source_file": "pricing.md",
                            "change_type": "modified",
                            "source_revision": "v2",
                            "question": "Free daily request quota?",
                            "expected_answer": "500 daily requests.",
                            "required_keywords": ["500"],
                            "expected_sources": ["pricing.md"],
                            "rationale": "Updated from 100 to 500.",
                            "diff_excerpt": "- 100\n+ 500",
                        }
                    ]
                }
            )
        ]
    )
    batch = generate_proposals(diffs, llm, source_revision="v2")
    assert "pricing.md" in batch.changed_files
    calls = get_fake_llm_calls(llm)
    assert len(calls) == 1
    prompt_content = calls[0].messages[-1].content
    assert "pricing.md" in prompt_content
    assert "500" in prompt_content
    assert any(
        p.change_type == "modified"
        and "pricing.md" in p.source_file
        and "500" in p.diff_excerpt
        for p in batch.proposals
    )


def test_t3_09_diff_git_refs_deleted_md_to_proposal(tmp_path: Path) -> None:
    """T3-09: diff_git_refs + generate_proposals captures deleted legacy_api.md."""
    from docguard.proposals.doc_diff import diff_git_refs
    from docguard.proposals.generator import generate_proposals

    repo = tmp_path / "git_del"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Test"], check=True
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "t@e.com"], check=True
    )
    (repo / "legacy_api.md").write_text("# Legacy API\nOld.\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "c1"], check=True)
    c1 = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (repo / "legacy_api.md").unlink()
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "c2"], check=True)
    c2 = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    diffs = diff_git_refs(repo, c1, c2)
    assert len(diffs) == 1
    assert diffs[0].source_file == "legacy_api.md"
    assert diffs[0].change_type == "deleted"
    llm = make_fake_llm(
        responses=[
            json.dumps(
                {
                    "proposals": [
                        {
                            "proposal_id": "p-del",
                            "source_file": "legacy_api.md",
                            "change_type": "deleted",
                            "source_revision": "c2",
                            "question": "Is legacy API still supported?",
                            "expected_answer": "Legacy API has been removed.",
                            "expected_sources": [],
                            "rationale": "legacy_api.md deleted.",
                            "diff_excerpt": "- # Legacy API",
                        }
                    ]
                }
            )
        ]
    )
    batch = generate_proposals(diffs, llm, source_revision="c2")
    assert batch.changed_files == ["legacy_api.md"]
    calls = get_fake_llm_calls(llm)
    assert len(calls) == 1
    prompt_content = calls[0].messages[-1].content
    assert "legacy_api.md" in prompt_content
    assert "deleted" in prompt_content
    assert any(
        p.change_type == "deleted" and "legacy_api.md" in p.source_file
        for p in batch.proposals
    )


def test_t3_10_proposal_batch_converts_cleanly_to_dataset() -> None:
    """T3-10: TestProposal converts cleanly into validated TestCase & Dataset."""
    from docguard.models.dataset import Dataset, TestCase
    from docguard.models.proposal import ProposalBatch, TestProposal

    batch = ProposalBatch(
        source_revision="v2",
        changed_files=["pricing.md"],
        proposals=[
            TestProposal(
                proposal_id="prop-to-tc",
                source_file="pricing.md",
                change_type="modified",
                source_revision="v2",
                question="Free plan daily limit?",
                expected_answer="500 requests per day.",
                required_keywords=["500"],
                expected_sources=["pricing.md"],
                rationale="Pricing update.",
            )
        ],
    )
    cases = [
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
    ]
    ds = Dataset(
        name="from-proposals",
        version="2.0",
        source_revision=batch.source_revision,
        cases=cases,
    )
    assert len(ds.cases) == 1
    assert ds.source_revision == "v2"
    assert ds.cases[0].source_doc == "pricing.md"
    assert ds.cases[0].required_keywords == ["500"]


def test_t3_11_runner_v1_clean_vs_wrong_fact_detects_true_regression() -> None:
    """T3-11: v1 clean vs v1 wrong_fact flags TRUE_REGRESSION."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.comparator import compare_reports
    from docguard.engine.runner import run_evaluation
    from docguard.models.report import CaseVerdict

    ds = load_cloudpulse_dataset("v1")
    clean_app = create_demo_app(docs_version="v1", fault_mode="none")
    bad_app = create_demo_app(docs_version="v1", fault_mode="wrong_fact")

    with (
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=SyncASGITransport(clean_app),
        ) as base_client,
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=SyncASGITransport(bad_app),
        ) as cand_client,
    ):
        base_report = run_evaluation(ds, base_client, llm=None, use_semantic=False)
        cand_report = run_evaluation(ds, cand_client, llm=None, use_semantic=False)
    assert base_report.pass_rate == 1.0
    diff = compare_reports(base_report, cand_report)
    assert diff.has_true_regression is True
    assert any(
        d.verdict == CaseVerdict.TRUE_REGRESSION for d in diff.case_diffs
    )


def test_t3_12_runner_v1_vs_v2_detects_doc_evolution_without_regression() -> None:
    """T3-12: v1 vs v2 with changed source_revision flags zero true regressions."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.comparator import compare_reports
    from docguard.engine.runner import run_evaluation

    ds_v1 = load_cloudpulse_dataset("v1")
    ds_v2 = load_cloudpulse_dataset("v2")
    app_v1 = create_demo_app(docs_version="v1", fault_mode="none")
    app_v2 = create_demo_app(docs_version="v2", fault_mode="none")

    with (
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=SyncASGITransport(app_v1),
        ) as c1,
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=SyncASGITransport(app_v2),
        ) as c2,
    ):
        r1 = run_evaluation(ds_v1, c1, llm=None, use_semantic=False)
        r2 = run_evaluation(ds_v2, c2, llm=None, use_semantic=False)
    diff = compare_reports(r1, r2)
    assert r1.pass_rate == 1.0
    assert r2.pass_rate == 1.0
    assert diff.has_true_regression is False
    assert diff.true_regressions == 0
    assert diff.doc_evolutions >= 1
    assert diff.unchanged_pass >= 1


def test_t3_13_runner_v2_vs_stale_pricing_flags_true_regression() -> None:
    """T3-13: v2 clean vs v2 stale_pricing yields TRUE_REGRESSION on pricing."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.comparator import compare_reports
    from docguard.engine.runner import run_evaluation
    from docguard.models.report import CaseVerdict

    ds_v2 = load_cloudpulse_dataset("v2")
    pricing_case = find_pricing_case(ds_v2)
    clean_app = create_demo_app(docs_version="v2", fault_mode="none")
    stale_app = create_demo_app(docs_version="v2", fault_mode="stale_pricing")

    with (
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=SyncASGITransport(clean_app),
        ) as c_clean,
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=SyncASGITransport(stale_app),
        ) as c_stale,
    ):
        base = run_evaluation(ds_v2, c_clean, llm=None, use_semantic=False)
        cand = run_evaluation(ds_v2, c_stale, llm=None, use_semantic=False)
    diff = compare_reports(base, cand)
    assert diff.has_true_regression is True
    by_id = {d.case_id: d for d in diff.case_diffs}
    assert by_id[pricing_case.id].verdict == CaseVerdict.TRUE_REGRESSION


def test_t3_14_compare_no_semantic_vs_with_semantic_runs() -> None:
    """T3-14: Comparator compares deterministic-only vs semantic RunReports."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.comparator import compare_reports
    from docguard.engine.runner import run_evaluation

    ds = load_cloudpulse_dataset("v1")
    app = create_demo_app(docs_version="v1", fault_mode="none")
    llm = make_fake_llm(
        default_response=json.dumps(
            {"passed": True, "score": 0.95, "reasoning": "ok"}
        )
    )
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=SyncASGITransport(app),
    ) as client:
        r_det = run_evaluation(ds, client, llm=None, use_semantic=False)
        r_sem = run_evaluation(ds, client, llm=llm, use_semantic=True)
    diff = compare_reports(r_det, r_sem)
    assert r_det.llm_model == "none"
    assert all(r.semantic is None for r in r_det.results)
    assert r_sem.llm_model != "none"
    assert all(r.semantic is not None for r in r_sem.results)
    assert diff.baseline_run_id == r_det.run_id
    assert diff.candidate_run_id == r_sem.run_id
    assert diff.has_true_regression is False
    assert diff.unchanged_pass == len(ds.cases)
    assert diff.metrics_delta["total_estimated_tokens_delta"] > 0


def test_t3_15_security_blocks_demo_assistant_without_allow_localhost() -> None:
    """T3-15: SafeAssistantClient rejects demo_assistant URL without opt-in."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.connector.security import SSRFError

    with (
        run_demo_assistant_server(docs_version="v1", fault_mode="none") as url,
        pytest.raises(SSRFError),
    ):
        SafeAssistantClient(url, allow_localhost=False)


def test_t3_16_security_blocks_redirect_to_metadata_even_with_localhost_ok(
) -> None:
    """T3-16: Local server redirecting 302 -> metadata IP is blocked."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.connector.security import SSRFError

    with (
        run_redirect_server("http://169.254.169.254/latest/meta-data/") as srv,
        SafeAssistantClient(srv.base_url, allow_localhost=True) as client,
    ):
        try:
            resp = client.ask("Test redirect")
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


def test_t3_17_cli_run_requires_allow_localhost_for_local_server(
    tmp_path: Path,
) -> None:
    """T3-17: CLI docguard run rejects localhost unless --allow-localhost given."""
    from docguard.models.report import RunReport

    out = tmp_path / "out.json"
    with (
        run_demo_assistant_server(docs_version="v1", fault_mode="none") as url,
        run_ollama_stub() as stub,
    ):
        denied = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v1.json",
                target=url,
                allow_localhost=False,
                fake_llm=True,
            ),
            env={"OLLAMA_BASE_URL": stub.base_url},
        )
        assert denied.returncode != 0
        err = " ".join((denied.stderr + " " + denied.stdout).split()).lower()
        assert "blocked" in err
        assert "loopback" in err or "allow_localhost" in err or "ssrf" in err
        assert "no such option" not in err

        allowed = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v1.json",
                target=url,
                output=out,
                allow_localhost=True,
                fake_llm=True,
            ),
            env={"OLLAMA_BASE_URL": stub.base_url},
        )
        assert allowed.returncode == 0, allowed.stdout + "\n" + allowed.stderr
        assert out.exists()
        report = RunReport.model_validate_json(out.read_text(encoding="utf-8"))
        assert report.metrics.total_cases == 15
        assert report.pass_rate == 1.0


def test_t3_18_cli_run_to_compare_chain_detects_regression(
    tmp_path: Path,
) -> None:
    """T3-18: CLI run -> run(regressed) -> compare exits 1 with DiffReport."""
    from docguard.models.report import DiffReport

    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    diff_p = tmp_path / "diff.json"
    with run_ollama_stub() as stub:
        env = {"OLLAMA_BASE_URL": stub.base_url}
        with run_demo_assistant_server(docs_version="v2", fault_mode="none") as u1:
            p1 = run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v2.json",
                    target=u1,
                    output=base_p,
                    allow_localhost=True,
                    fake_llm=True,
                    no_semantic=True,
                ),
                env=env,
            )
            assert p1.returncode == 0, p1.stderr
        with run_demo_assistant_server(
            docs_version="v2", fault_mode="stale_pricing"
        ) as u2:
            p2 = run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v2.json",
                    target=u2,
                    output=cand_p,
                    allow_localhost=True,
                    fake_llm=True,
                    no_semantic=True,
                ),
                env=env,
            )
            assert p2.returncode == 0, p2.stderr

    cmp_proc = run_cli_subprocess(
        build_compare_cli_args(
            baseline=base_p, candidate=cand_p, output=diff_p
        )
    )
    assert cmp_proc.returncode == 1
    diff = DiffReport.model_validate_json(diff_p.read_text(encoding="utf-8"))
    assert diff.has_true_regression is True


def test_t3_19_cli_run_compare_propose_chain_on_evolution(
    tmp_path: Path,
) -> None:
    """T3-19: CLI run(v1)->run(v2)->compare(exit 0)->propose writes batch."""
    from docguard.models.proposal import ProposalBatch
    from docguard.models.report import DiffReport

    r1_p = tmp_path / "v1.json"
    r2_p = tmp_path / "v2.json"
    diff_p = tmp_path / "diff.json"
    prop_p = tmp_path / "props.json"
    with run_ollama_stub() as stub:
        env = {"OLLAMA_BASE_URL": stub.base_url}
        with run_demo_assistant_server(docs_version="v1", fault_mode="none") as u1:
            p1 = run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v1.json",
                    target=u1,
                    output=r1_p,
                    allow_localhost=True,
                    fake_llm=True,
                    no_semantic=True,
                ),
                env=env,
            )
            assert p1.returncode == 0
        with run_demo_assistant_server(docs_version="v2", fault_mode="none") as u2:
            p2 = run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v2.json",
                    target=u2,
                    output=r2_p,
                    allow_localhost=True,
                    fake_llm=True,
                    no_semantic=True,
                ),
                env=env,
            )
            assert p2.returncode == 0
        cmp_p = run_cli_subprocess(
            build_compare_cli_args(
                baseline=r1_p, candidate=r2_p, output=diff_p
            )
        )
        assert cmp_p.returncode == 0, cmp_p.stdout + "\n" + cmp_p.stderr
        assert "doc evolution" in cmp_p.stdout.lower()
        diff = DiffReport.model_validate_json(diff_p.read_text(encoding="utf-8"))
        assert diff.has_true_regression is False
        assert diff.doc_evolutions >= 1
        prop_proc = run_cli_subprocess(
            build_propose_cli_args(
                base_dir=DEMO_DOCS_V1_DIR,
                head_dir=DEMO_DOCS_V2_DIR,
                output=prop_p,
                fake_llm=True,
            ),
            env=env,
        )
        assert prop_proc.returncode == 0, prop_proc.stderr
    batch = ProposalBatch.model_validate_json(prop_p.read_text(encoding="utf-8"))
    assert "pricing.md" in batch.changed_files
    assert "webhooks.md" in batch.changed_files
    assert len(batch.proposals) >= 1


def test_t3_20_cli_demo_exercises_real_assistant_offline() -> None:
    """T3-20: docguard demo exercises demo_assistant cleanly offline."""
    asked = False

    def _verify_ask(live_port: int) -> None:
        nonlocal asked
        r = httpx.post(
            f"http://127.0.0.1:{live_port}/ask",
            json={"question": "What is the free plan limit?"},
            timeout=2.0,
            trust_env=False,
        )
        assert r.status_code == 200
        payload = r.json()
        assert "100" in str(payload.get("answer", ""))
        assert "pricing.md" in payload.get("sources", [])
        asked = True

    serve_args, serve_port, require_serve = build_demo_cli_args(
        prefer_serve=True
    )
    serve_res = run_demo_subprocess(
        serve_args,
        port=serve_port,
        require_serve=require_serve,
        on_healthy=_verify_ask,
    )
    assert serve_res.output.strip() != ""
    if require_serve:
        assert serve_res.mode == "serve"
        assert asked is True
    else:
        assert "regression" in serve_res.output.lower()
        assert "evolution" in serve_res.output.lower()

    oneshot_args, oneshot_port, oneshot_require_serve = build_demo_cli_args(
        prefer_serve=False
    )
    oneshot_res = run_demo_subprocess(
        oneshot_args,
        port=oneshot_port,
        require_serve=oneshot_require_serve,
    )
    assert oneshot_res.mode == "one_shot"
    oneshot_out = oneshot_res.output.lower()
    assert "regression" in oneshot_out
    assert "evolution" in oneshot_out


def test_t3_21_ollama_provider_mock_transport_with_semantic_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3-21: OllamaProvider(MockTransport) x evaluate_semantic wire contract."""
    from docguard.evaluators.semantic import evaluate_semantic
    from docguard.llm.ollama import OllamaProvider
    from docguard.models.dataset import TestCase

    monkeypatch.setenv("DOCGUARD_OLLAMA_MODEL", "qwen2.5:7b")
    seen_payloads: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {"passed": True, "score": 0.91, "reasoning": "Exact."}
                    ),
                },
                "prompt_eval_count": 30,
                "eval_count": 15,
            },
        )

    provider = OllamaProvider(transport=httpx.MockTransport(_handler))
    case = TestCase(
        id="t3-sem",
        question="Free limit?",
        expected_answer="500 requests.",
        source_doc="pricing.md",
        source_revision="v2",
    )
    from .conftest import make_assistant_response

    res = evaluate_semantic(
        case, make_assistant_response(answer="500 requests daily."), provider
    )
    assert res.passed is True
    assert res.score == pytest.approx(0.91)
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["model"] == "qwen2.5:7b"
    assert seen_payloads[0]["stream"] is False


def test_t3_22_ollama_provider_mock_transport_with_proposal_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3-22: OllamaProvider(MockTransport) x generate_proposals wire contract."""
    from docguard.llm.ollama import OllamaProvider
    from docguard.proposals.doc_diff import diff_directories
    from docguard.proposals.generator import generate_proposals

    monkeypatch.delenv("DOCGUARD_OLLAMA_MODEL", raising=False)
    seen_urls: list[str] = []
    seen_payloads: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "proposals": [
                                {
                                    "proposal_id": "p-ollama-1",
                                    "source_file": "pricing.md",
                                    "change_type": "modified",
                                    "source_revision": "v2",
                                    "question": "Free requests?",
                                    "expected_answer": "500 requests.",
                                    "rationale": "Updated limit.",
                                }
                            ]
                        }
                    ),
                },
            },
        )

    diffs = diff_directories(DEMO_DOCS_V1_DIR, DEMO_DOCS_V2_DIR)
    provider = OllamaProvider(transport=httpx.MockTransport(_handler))
    batch = generate_proposals(diffs, provider, source_revision="v2")
    assert len(seen_urls) == 1
    assert seen_urls[0].endswith("/api/chat")
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["model"] == "qwen2.5:7b"
    assert seen_payloads[0]["stream"] is False
    assert seen_payloads[0]["format"] == "json"
    assert "pricing.md" in batch.changed_files
    assert len(batch.proposals) == 1
    assert batch.proposals[0].source_revision == "v2"
