"""Offline CLI integration tests for `docguard` subcommands."""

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
from typer.testing import CliRunner

from demo_assistant.app import create_app
from docguard.cli.main import app
from docguard.models import DiffReport, ProposalBatch, RunReport

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
DOCS_V1_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v1"
DOCS_V2_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v2"

runner = CliRunner()


@pytest.fixture(autouse=True)
def _force_offline_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep all CLI tests 100% offline."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")


@contextmanager
def _run_demo_server(*, docs_version: str = "v1", fault_mode: str = "none") -> Iterator[str]:
    """Boot a temporary local demo_assistant HTTP server on 127.0.0.1."""
    fastapi_app = create_app(
        docs_version=docs_version,
        generator_mode="template",
        fault_mode=fault_mode,
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])

    server = uvicorn.Server(
        uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 5.0
    try:
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{base_url}/health", timeout=0.5, trust_env=False).status_code == 200:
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


def test_cli_help_lists_subcommands() -> None:
    """`docguard --help` lists run, compare, propose, and demo."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("run", "compare", "propose", "demo"):
        assert cmd in result.stdout


def test_cli_run_blocks_localhost_by_default() -> None:
    """`docguard run` exits 2 when targeting localhost without --allow-localhost."""
    result = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(DATASETS_DIR / "cloudpulse_v1.json"),
            "--target",
            "http://127.0.0.1:8000",
            "--no-semantic",
        ],
    )
    assert result.exit_code == 2


def test_cli_run_and_compare_evolution_vs_regression(tmp_path: Path) -> None:
    """`docguard run` + `compare` exits 0 on v1->v2 evolution and exits 1 on true regression."""
    v1_out = tmp_path / "v1.json"
    v2_out = tmp_path / "v2.json"
    stale_out = tmp_path / "v2_stale.json"

    with _run_demo_server(docs_version="v1", fault_mode="none") as v1_url:
        res_v1 = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                str(DATASETS_DIR / "cloudpulse_v1.json"),
                "--target",
                v1_url,
                "--allow-localhost",
                "--fake-llm",
                "--output",
                str(v1_out),
            ],
        )
    assert res_v1.exit_code == 0, res_v1.stdout
    report_v1 = RunReport.model_validate_json(v1_out.read_text(encoding="utf-8"))
    assert report_v1.pass_rate == 1.0

    with _run_demo_server(docs_version="v2", fault_mode="none") as v2_url:
        res_v2 = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                str(DATASETS_DIR / "cloudpulse_v2.json"),
                "--target",
                v2_url,
                "--allow-localhost",
                "--no-semantic",
                "--output",
                str(v2_out),
            ],
        )
    assert res_v2.exit_code == 0, res_v2.stdout
    report_v2 = RunReport.model_validate_json(v2_out.read_text(encoding="utf-8"))
    assert report_v2.pass_rate == 1.0
    assert all(r.semantic is None for r in report_v2.results)

    with _run_demo_server(docs_version="v2", fault_mode="stale_pricing") as stale_url:
        res_stale = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                str(DATASETS_DIR / "cloudpulse_v2.json"),
                "--target",
                stale_url,
                "--allow-localhost",
                "--no-semantic",
                "--output",
                str(stale_out),
            ],
        )
    assert res_stale.exit_code == 0, res_stale.stdout

    evo_diff_out = tmp_path / "evolution.json"
    evo_res = runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(v1_out),
            "--candidate",
            str(v2_out),
            "--output",
            str(evo_diff_out),
        ],
    )
    assert evo_res.exit_code == 0, evo_res.stdout
    evo_diff = DiffReport.model_validate_json(evo_diff_out.read_text(encoding="utf-8"))
    assert evo_diff.has_true_regression is False
    assert evo_diff.doc_evolutions == 2

    reg_diff_out = tmp_path / "regression.json"
    reg_md_out = tmp_path / "regression.md"
    reg_res = runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(v2_out),
            "--candidate",
            str(stale_out),
            "--output",
            str(reg_diff_out),
            "--markdown-out",
            str(reg_md_out),
        ],
    )
    assert reg_res.exit_code == 1, reg_res.stdout
    reg_diff = DiffReport.model_validate_json(reg_diff_out.read_text(encoding="utf-8"))
    assert reg_diff.has_true_regression is True
    assert reg_diff.true_regressions >= 1
    reg_md = reg_md_out.read_text(encoding="utf-8")
    assert "Blocked (Exit 1)" in reg_md
    assert "Regressions & Failures" in reg_md


def test_cli_run_writes_markdown_out(tmp_path: Path) -> None:
    """`docguard run --markdown-out` writes a GitHub Markdown summary."""
    md_out = tmp_path / "run.md"
    with _run_demo_server(docs_version="v2", fault_mode="none") as v2_url:
        res = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                str(DATASETS_DIR / "cloudpulse_v2.json"),
                "--target",
                v2_url,
                "--allow-localhost",
                "--no-semantic",
                "--markdown-out",
                str(md_out),
            ],
        )
    assert res.exit_code == 0, res.stdout
    md = md_out.read_text(encoding="utf-8")
    assert "DocGuard Evaluation — All Passing" in md
    assert "100% (15/15)" in md


def test_cli_propose_directory_diff(tmp_path: Path) -> None:
    """`docguard propose` + `apply-proposals` round-trips into a valid runnable Dataset."""
    out_file = tmp_path / "proposals.json"
    result = runner.invoke(
        app,
        [
            "propose",
            "--base-dir",
            str(DOCS_V1_DIR),
            "--head-dir",
            str(DOCS_V2_DIR),
            "--source-revision",
            "v2",
            "--fake-llm",
            "--output",
            str(out_file),
        ],
    )
    assert result.exit_code == 0, result.stdout
    batch = ProposalBatch.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert batch.source_revision == "v2"
    assert "pricing.md" in batch.changed_files
    assert len(batch.proposals) >= 1

    updated_ds_path = tmp_path / "cloudpulse_v2_applied.json"
    first_pid = batch.proposals[0].proposal_id
    apply_res = runner.invoke(
        app,
        [
            "apply-proposals",
            "--dataset",
            str(DATASETS_DIR / "cloudpulse_v1.json"),
            "--proposals",
            str(out_file),
            "--only",
            first_pid,
            "--version",
            "2.1",
            "--output",
            str(updated_ds_path),
        ],
    )
    assert apply_res.exit_code == 0, apply_res.stdout
    from docguard.models import Dataset

    updated_ds = Dataset.model_validate_json(updated_ds_path.read_text(encoding="utf-8"))
    assert updated_ds.version == "2.1"
    assert updated_ds.source_revision == "v2"
    assert len(updated_ds.cases) == 16

    bad_apply = runner.invoke(
        app,
        [
            "apply-proposals",
            "--dataset",
            str(DATASETS_DIR / "cloudpulse_v1.json"),
            "--proposals",
            str(out_file),
            "--only",
            "nonexistent-prop",
            "--output",
            str(tmp_path / "bad.json"),
        ],
    )
    assert bad_apply.exit_code == 2


def test_cli_run_with_toml_config_and_concurrency_preserves_order(tmp_path: Path) -> None:
    """`docguard run --config docguard.toml --concurrency 4` preserves exact case order."""
    out_seq = tmp_path / "seq.json"
    out_par = tmp_path / "par.json"

    with _run_demo_server(docs_version="v2", fault_mode="none") as v2_url:
        cfg_file = tmp_path / "docguard.toml"
        cfg_file.write_text(
            f"""
target_url = "{v2_url}"
allow_localhost = true

[judge]
provider = "fake"

[runner]
concurrency = 4
timeout = 10.0
""".strip(),
            encoding="utf-8",
        )
        res_seq = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                str(DATASETS_DIR / "cloudpulse_v2.json"),
                "--config",
                str(cfg_file),
                "--concurrency",
                "1",
                "--output",
                str(out_seq),
            ],
        )
        res_par = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                str(DATASETS_DIR / "cloudpulse_v2.json"),
                "--config",
                str(cfg_file),
                "--output",
                str(out_par),
            ],
        )

    assert res_seq.exit_code == 0, res_seq.stdout
    assert res_par.exit_code == 0, res_par.stdout
    rep_seq = RunReport.model_validate_json(out_seq.read_text(encoding="utf-8"))
    rep_par = RunReport.model_validate_json(out_par.read_text(encoding="utf-8"))
    assert [r.case_id for r in rep_par.results] == [r.case_id for r in rep_seq.results]
    assert rep_par.pass_rate == 1.0
    assert rep_par.metrics.passed_cases == 15


def test_cli_demo_one_shot_offline() -> None:
    """`docguard demo` runs the offline showcase covering both evolution and regression."""
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 0, result.stdout
    output_lower = result.stdout.lower()
    assert "evolution" in output_lower
    assert "regression" in output_lower
