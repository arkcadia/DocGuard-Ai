"""Tier 4 E2E tests: Real-World Application Scenarios (7 workflows)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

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
    get_python_bin,
    load_cloudpulse_dataset,
    make_fake_llm,
    run_cli_subprocess,
    run_demo_assistant_server,
    run_demo_subprocess,
    run_redirect_server,
)


def test_t4_01_cloudpulse_regression_gate_ci_failure(tmp_path: Path) -> None:
    """T4-01: CloudPulse v2 clean vs stale_pricing blocks CI with exit 1."""
    from docguard.models.report import CaseVerdict, DiffReport, RunReport

    ds_v2 = load_cloudpulse_dataset("v2")
    pricing_case = find_pricing_case(ds_v2)
    base_p = tmp_path / "baseline_v2.json"
    cand_p = tmp_path / "candidate_v2_regressed.json"
    diff_p = tmp_path / "diff.json"

    env = {"OLLAMA_BASE_URL": "http://127.0.0.1:1"}
    with run_demo_assistant_server(docs_version="v2", fault_mode="none") as u1:
        p1 = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v2.json",
                target=u1,
                output=base_p,
                allow_localhost=True,
                fake_llm=True,
            ),
            env=env,
        )
        assert p1.returncode == 0, p1.stdout + "\n" + p1.stderr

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
            ),
            env=env,
        )
        assert p2.returncode == 0, p2.stdout + "\n" + p2.stderr

    base_rep = RunReport.model_validate_json(base_p.read_text(encoding="utf-8"))
    cand_rep = RunReport.model_validate_json(cand_p.read_text(encoding="utf-8"))
    assert base_rep.pass_rate == 1.0
    cand_by_id = {r.case_id: r for r in cand_rep.results}
    assert cand_by_id[pricing_case.id].passed is False
    assert "100" in cand_by_id[pricing_case.id].answer

    cmp_proc = run_cli_subprocess(
        build_compare_cli_args(
            baseline=base_p, candidate=cand_p, output=diff_p
        )
    )
    assert cmp_proc.returncode == 1
    diff = DiffReport.model_validate_json(diff_p.read_text(encoding="utf-8"))
    assert diff.has_true_regression is True
    assert diff.true_regressions >= 1
    diff_by_id = {d.case_id: d for d in diff.case_diffs}
    assert diff_by_id[pricing_case.id].verdict == CaseVerdict.TRUE_REGRESSION


def test_t4_02_cloudpulse_v1_to_v2_evolution_and_proposal_loop(
    tmp_path: Path,
) -> None:
    """T4-02: v1->v2 doc evolution exits 0 on compare and proposes pricing test."""
    from docguard.models.proposal import ProposalBatch
    from docguard.models.report import CaseVerdict, DiffReport, RunReport

    ds_v2 = load_cloudpulse_dataset("v2")
    pricing_case = find_pricing_case(ds_v2)
    r1_p = tmp_path / "v1_report.json"
    r2_p = tmp_path / "v2_report.json"
    diff_p = tmp_path / "evolution_diff.json"
    prop_p = tmp_path / "proposals.json"

    env = {"OLLAMA_BASE_URL": "http://127.0.0.1:1"}
    with run_demo_assistant_server(docs_version="v1", fault_mode="none") as u1:
        p1 = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v1.json",
                target=u1,
                output=r1_p,
                allow_localhost=True,
                fake_llm=True,
            ),
            env=env,
        )
        assert p1.returncode == 0, p1.stderr

    with run_demo_assistant_server(docs_version="v2", fault_mode="none") as u2:
        p2 = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v2.json",
                target=u2,
                output=r2_p,
                allow_localhost=True,
                fake_llm=True,
            ),
            env=env,
        )
        assert p2.returncode == 0, p2.stderr

    r1 = RunReport.model_validate_json(r1_p.read_text(encoding="utf-8"))
    r2 = RunReport.model_validate_json(r2_p.read_text(encoding="utf-8"))
    assert r1.pass_rate == 1.0
    assert r2.pass_rate == 1.0

    cmp_proc = run_cli_subprocess(
        build_compare_cli_args(
            baseline=r1_p, candidate=r2_p, output=diff_p
        )
    )
    assert cmp_proc.returncode == 0, cmp_proc.stdout + "\n" + cmp_proc.stderr
    diff = DiffReport.model_validate_json(diff_p.read_text(encoding="utf-8"))
    assert diff.has_true_regression is False
    assert diff.true_regressions == 0
    assert diff.doc_evolutions >= 1
    assert diff.unchanged_pass >= 1
    diff_by_id = {d.case_id: d for d in diff.case_diffs}
    assert diff_by_id[pricing_case.id].verdict == CaseVerdict.DOC_EVOLUTION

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
    assert len(batch.proposals) >= 1
    assert any("pricing" in f.lower() for f in batch.changed_files)
    pricing_proposals = [
        p for p in batch.proposals if "pricing" in p.source_file.lower()
    ]
    assert len(pricing_proposals) >= 1
    assert any(
        "500"
        in " ".join(
            [
                p.expected_answer,
                *p.required_keywords,
                p.diff_excerpt,
                p.rationale,
            ]
        )
        for p in pricing_proposals
    )


def test_t4_03_doc_evolution_vs_unupdated_dataset_trap(tmp_path: Path) -> None:
    """T4-03: Running v1 dataset on v2 assistant flags failure until bumped."""
    from docguard.models.report import CaseVerdict, DiffReport, RunReport

    ds_v1 = load_cloudpulse_dataset("v1")
    ds_v2 = load_cloudpulse_dataset("v2")
    p_v1 = find_pricing_case(ds_v1)
    p_v2 = find_pricing_case(ds_v2)
    assert p_v1.id == p_v2.id
    r_base = tmp_path / "base_v1.json"
    r_trap = tmp_path / "stale_ds_on_v2.json"
    r_fixed = tmp_path / "updated_ds_on_v2.json"
    diff_trap_p = tmp_path / "diff_trap.json"
    diff_ok_p = tmp_path / "diff_ok.json"

    env = {"OLLAMA_BASE_URL": "http://127.0.0.1:1"}
    with run_demo_assistant_server(docs_version="v1", fault_mode="none") as u1:
        assert (
            run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v1.json",
                    target=u1,
                    output=r_base,
                    allow_localhost=True,
                    fake_llm=True,
                    no_semantic=True,
                ),
                env=env,
            ).returncode
            == 0
        )

    with run_demo_assistant_server(docs_version="v2", fault_mode="none") as u2:
        assert (
            run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v1.json",
                    target=u2,
                    output=r_trap,
                    allow_localhost=True,
                    fake_llm=True,
                    no_semantic=True,
                ),
                env=env,
            ).returncode
            == 0
        )
        assert (
            run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v2.json",
                    target=u2,
                    output=r_fixed,
                    allow_localhost=True,
                    fake_llm=True,
                    no_semantic=True,
                ),
                env=env,
            ).returncode
            == 0
        )

    trap_rep = RunReport.model_validate_json(r_trap.read_text(encoding="utf-8"))
    trap_by_id = {r.case_id: r for r in trap_rep.results}
    assert trap_by_id[p_v1.id].passed is False

    cmp_trap = run_cli_subprocess(
        build_compare_cli_args(
            baseline=r_base, candidate=r_trap, output=diff_trap_p
        )
    )
    assert cmp_trap.returncode == 1
    assert (
        DiffReport.model_validate_json(
            diff_trap_p.read_text(encoding="utf-8")
        ).has_true_regression
        is True
    )

    cmp_ok = run_cli_subprocess(
        build_compare_cli_args(
            baseline=r_base, candidate=r_fixed, output=diff_ok_p
        )
    )
    assert cmp_ok.returncode == 0
    ok_diff = DiffReport.model_validate_json(
        diff_ok_p.read_text(encoding="utf-8")
    )
    assert ok_diff.has_true_regression is False
    assert ok_diff.true_regressions == 0
    assert ok_diff.doc_evolutions >= 1
    ok_by_id = {d.case_id: d for d in ok_diff.case_diffs}
    assert ok_by_id[p_v1.id].verdict == CaseVerdict.DOC_EVOLUTION


def test_t4_04_degraded_production_rag_audit(tmp_path: Path) -> None:
    """T4-04: Partial degradation captures metrics, failures, and blocks CI."""
    from docguard.connector.http_client import SafeAssistantClient
    from docguard.engine.runner import run_evaluation
    from docguard.models.dataset import Dataset
    from docguard.models.report import DiffReport

    ds = load_cloudpulse_dataset("v1")
    subset = Dataset(
        name=ds.name,
        version=ds.version,
        source_revision=ds.source_revision,
        cases=[
            c.model_copy(update={"max_latency_ms": 50.0})
            for c in ds.cases[:5]
        ],
    )
    app = create_demo_app(
        docs_version="v1", fault_mode="none", latency_delay_s=0.12
    )
    asgi = SyncASGITransport(app)
    llm = make_fake_llm(
        default_response=json.dumps(
            {"passed": True, "score": 0.92, "reasoning": "Healthy."}
        )
    )
    with SafeAssistantClient(
        "http://localhost:8000", allow_localhost=True, transport=asgi
    ) as healthy_client:
        healthy = run_evaluation(
            subset,
            healthy_client,
            llm=llm,
            use_semantic=True,
        )
    assert healthy.pass_rate == 1.0
    assert healthy.metrics.error_count == 0

    faults = [
        "missing_citation",
        "empty_answer",
        "high_latency",
        "http_500",
        "none",
    ]
    idx = 0

    def _degraded_transport(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        fault = faults[idx % len(faults)]
        idx += 1
        headers = dict(req.headers)
        headers["x-fault-mode"] = fault
        proxied = httpx.Request(
            req.method, req.url, headers=headers, content=req.content
        )
        return asgi.handle_request(proxied)

    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=httpx.MockTransport(_degraded_transport),
    ) as degraded_client:
        degraded = run_evaluation(
            subset,
            degraded_client,
            llm=llm,
            use_semantic=True,
        )
    assert len(degraded.results) == 5
    assert degraded.metrics.error_count >= 1
    assert degraded.metrics.error_rate > 0.0
    assert degraded.metrics.latency_p95_ms >= 50.0
    assert degraded.metrics.failed_cases >= 3

    base_p = tmp_path / "healthy.json"
    deg_p = tmp_path / "degraded.json"
    diff_p = tmp_path / "audit_diff.json"
    base_p.write_text(healthy.model_dump_json(), encoding="utf-8")
    deg_p.write_text(degraded.model_dump_json(), encoding="utf-8")

    cmp_proc = run_cli_subprocess(
        build_compare_cli_args(
            baseline=base_p, candidate=deg_p, output=diff_p
        )
    )
    assert cmp_proc.returncode == 1
    diff = DiffReport.model_validate_json(diff_p.read_text(encoding="utf-8"))
    assert diff.has_true_regression is True


def test_t4_05_git_diff_to_proposal_to_dataset_execution(
    temp_git_docs_repo: tuple[Path, str, str],
    tmp_path: Path,
) -> None:
    """T4-05: Git v1..v2 -> docguard propose -> Dataset -> docguard run."""
    from docguard.models.dataset import Dataset, TestCase
    from docguard.models.proposal import ProposalBatch
    from docguard.models.report import RunReport

    repo, v1_sha, v2_sha = temp_git_docs_repo
    prop_p = tmp_path / "git_proposals.json"
    ds_p = tmp_path / "generated_dataset.json"
    rep_p = tmp_path / "generated_run.json"

    env = {"OLLAMA_BASE_URL": "http://127.0.0.1:1"}
    prop_proc = run_cli_subprocess(
        build_propose_cli_args(
            repo=repo,
            base_ref=v1_sha,
            head_ref=v2_sha,
            output=prop_p,
            source_revision="v2",
            fake_llm=True,
        ),
        cwd=repo,
        env=env,
    )
    assert prop_proc.returncode == 0, prop_proc.stdout + "\n" + prop_proc.stderr

    batch = ProposalBatch.model_validate_json(prop_p.read_text(encoding="utf-8"))
    assert all("notes.txt" not in f for f in batch.changed_files)
    for expected_md in ("pricing.md", "webhooks_v2.md", "deprecated.md"):
        assert any(
            Path(f).name == expected_md for f in batch.changed_files
        ), f"Expected {expected_md} in changed_files={batch.changed_files}"
    assert len(batch.proposals) >= 1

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
        name="git-generated",
        version="2.0",
        source_revision=batch.source_revision,
        cases=cases,
    )
    ds_p.write_text(ds.model_dump_json(indent=2), encoding="utf-8")

    with run_demo_assistant_server(docs_version="v2", fault_mode="none") as url:
        run_proc = run_cli_subprocess(
            build_run_cli_args(
                dataset=ds_p,
                target=url,
                output=rep_p,
                allow_localhost=True,
                fake_llm=True,
            ),
            env=env,
        )
        assert run_proc.returncode == 0, run_proc.stdout + "\n" + run_proc.stderr

    report = RunReport.model_validate_json(rep_p.read_text(encoding="utf-8"))
    assert report.metrics.total_cases == len(cases)
    assert report.metrics.error_count == 0
    assert len(report.results) == len(cases) >= 1
    assert report.pass_rate == 1.0


def test_t4_06_ssrf_defense_in_depth_and_local_opt_in(tmp_path: Path) -> None:
    """T4-06: CLI blocks metadata, RFC1918, file://, unflagged localhost, 302."""
    from docguard.models.report import RunReport

    out_p = tmp_path / "local_ok.json"
    with (
        run_demo_assistant_server(docs_version="v1", fault_mode="none") as url,
        run_redirect_server("http://169.254.169.254/latest/meta-data/") as redir,
    ):
        env = {"OLLAMA_BASE_URL": "http://127.0.0.1:1"}
        blocked_targets: list[tuple[str, bool]] = [
            ("http://169.254.169.254/latest/meta-data/", True),
            ("http://10.0.0.10:8000", True),
            ("file:///etc/passwd", True),
            (url, False),
        ]
        for bad_url, allow_lh in blocked_targets:
            proc = run_cli_subprocess(
                build_run_cli_args(
                    dataset=DATASETS_DIR / "cloudpulse_v1.json",
                    target=bad_url,
                    allow_localhost=allow_lh,
                    fake_llm=True,
                ),
                env=env,
            )
            assert proc.returncode != 0, f"Expected SSRF block for {bad_url}"
            combined_err = (proc.stdout + "\n" + proc.stderr).lower()
            assert "usage:" not in combined_err, combined_err
            assert any(
                kw in combined_err
                for kw in (
                    "ssrf",
                    "blocked",
                    "loopback",
                    "localhost",
                    "scheme",
                    "non-public",
                    "allow_localhost",
                )
            ), combined_err

        # Redirector 302 -> metadata must never succeed without error
        redir_out = tmp_path / "redir.json"
        redir_proc = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v1.json",
                target=redir.base_url,
                output=redir_out,
                allow_localhost=True,
                fake_llm=True,
                no_semantic=True,
            ),
            env=env,
        )
        assert redir_proc.returncode != 0 or redir_out.exists(), (
            redir_proc.stdout + "\n" + redir_proc.stderr
        )
        ssrf_kws = (
            "redirect",
            "ssrf",
            "blocked",
            "disallowed",
            "forbidden",
            "unsafe",
            "link-local",
            "metadata",
        )
        if redir_out.exists():
            assert len(redir.hits) >= 1
            redir_report = RunReport.model_validate_json(
                redir_out.read_text(encoding="utf-8")
            )
            assert redir_report.pass_rate < 1.0
            assert (
                redir_report.metrics.error_count
                == redir_report.metrics.total_cases
            )
            assert len(redir_report.results) >= 1
            for res in redir_report.results:
                assert res.passed is False
                err_l = (res.error or "").lower()
                assert res.http_status == 302 or any(
                    kw in err_l for kw in ssrf_kws
                ), (
                    "Expected SSRF/redirect rejection, "
                    f"got status={res.http_status}, error={res.error!r}"
                )
        else:
            combined = (redir_proc.stdout + "\n" + redir_proc.stderr).lower()
            assert "assertionerror" not in combined
            assert "attributeerror" not in combined
            assert any(kw in combined for kw in ssrf_kws), (
                redir_proc.stdout + "\n" + redir_proc.stderr
            )

        ok_proc = run_cli_subprocess(
            build_run_cli_args(
                dataset=DATASETS_DIR / "cloudpulse_v1.json",
                target=url,
                output=out_p,
                allow_localhost=True,
                fake_llm=True,
            ),
            env=env,
        )
        assert ok_proc.returncode == 0, ok_proc.stdout + "\n" + ok_proc.stderr
        assert out_p.exists()


def test_t4_07_developer_onboarding_demo_script_and_cli() -> None:
    """T4-07: scripts/run_e2e_demo.py and docguard demo succeed offline."""
    script_proc = subprocess.run(
        [get_python_bin(), str(REPO_ROOT / "scripts" / "run_e2e_demo.py")],
        cwd=str(REPO_ROOT),
        env=clean_cli_env({"OLLAMA_BASE_URL": "http://127.0.0.1:1"}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45.0,
        check=False,
    )
    assert script_proc.returncode == 0, (
        script_proc.stdout + "\n" + script_proc.stderr
    )
    out = script_proc.stdout.lower()
    assert "regression" in out
    assert "evolution" in out

    args, port, require_serve = build_demo_cli_args(prefer_serve=False)
    demo_res = run_demo_subprocess(args, port=port, require_serve=require_serve)
    demo_out = demo_res.output.lower()
    assert "regression" in demo_out
    assert "evolution" in demo_out
