"""Offline integration tests for the DocGuard AI Health Pulse UI server and CLI hooks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from docguard.cli.main import app as cli_app
from docguard.ui.server import create_ui_app

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
cli_runner = CliRunner()


@pytest.fixture(autouse=True)
def _force_offline_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure UI tests never depend on a live Ollama daemon."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")


def test_ui_server_preloaded_demo_and_live_fault_flow() -> None:
    """Preloaded demo UI detects stale_pricing regression and supports switching to v1->v2."""
    ui_app = create_ui_app(preload_demo=True)
    client = TestClient(ui_app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["runs_loaded"] == 3

    # Root HTML page renders with live mode enabled
    page = client.get("/")
    assert page.status_code == 200
    assert '"static_mode": false' in page.text
    assert "Plain View" in page.text
    assert "Expert Diagnostics" in page.text

    # Default comparison is v2 clean -> v2 stale_pricing (blocked with 1 true regression)
    dash_resp = client.get("/api/dashboard")
    assert dash_resp.status_code == 200
    dash = dash_resp.json()
    assert dash["mode"] == "compare"
    assert dash["gate"]["status"] == "blocked"
    assert dash["gate"]["true_regressions"] == 1
    assert len(dash["trend"]) == 3

    cp01 = next(c for c in dash["cases"] if c["case_id"] == "cp-01")
    assert cp01["verdict"] == "true_regression"
    assert "pricing.md" in cp01["plain_title"]

    # Switch comparison to v1 clean -> v2 clean (ready to ship, 2 safe doc evolutions)
    v1_id = dash["trend"][0]["run_id"]
    v2_id = dash["trend"][1]["run_id"]
    evo_resp = client.get(f"/api/dashboard?baseline_id={v1_id}&candidate_id={v2_id}")
    assert evo_resp.status_code == 200
    evo = evo_resp.json()
    assert evo["gate"]["status"] == "ready"
    assert evo["gate"]["true_regressions"] == 0
    assert evo["gate"]["doc_evolutions"] == 2

    # Explicitly clearing baseline (?baseline_id=) switches to single-run mode
    single_resp = client.get(f"/api/dashboard?baseline_id=&candidate_id={v2_id}")
    assert single_resp.status_code == 200
    assert single_resp.json()["mode"] == "single"
    assert single_resp.json()["baseline_run_id"] is None

    # Run a new live demo fault (missing_citation) and verify trend grows to 4 runs
    fault_resp = client.post(
        "/api/runs/demo",
        json={
            "docs_version": "v2",
            "fault_mode": "missing_citation",
            "use_semantic": False,
            "fake_llm": True,
            "baseline_id": v2_id,
        },
    )
    assert fault_resp.status_code == 200
    fault_data = fault_resp.json()
    assert len(fault_data["dashboard"]["trend"]) == 4
    assert fault_data["dashboard"]["gate"]["true_regressions"] == 15
    bucket_keys = {b["key"] for b in fault_data["dashboard"]["failure_buckets"]}
    assert "missing_citation" in bucket_keys

    # Standalone HTML export works and sets static_mode: true
    export_resp = client.get(f"/api/export/html?baseline_id={v1_id}&candidate_id={v2_id}")
    assert export_resp.status_code == 200
    assert "attachment" in export_resp.headers.get("content-disposition", "")
    assert '"static_mode": true' in export_resp.text


def test_ui_server_ssrf_and_validation_guards() -> None:
    """Custom runs enforce SSRF default-deny and uploads validate RunReport schemas."""
    ui_app = create_ui_app(preload_demo=False)
    client = TestClient(ui_app)

    # Empty mode works cleanly
    empty_dash = client.get("/api/dashboard").json()
    assert empty_dash["mode"] == "empty"

    # SSRF blocks localhost when allow_localhost=False
    blocked = client.post(
        "/api/runs/execute",
        json={
            "dataset_name": "cloudpulse_v2.json",
            "target_url": "http://127.0.0.1:8000",
            "allow_localhost": False,
            "use_semantic": False,
        },
    )
    assert blocked.status_code == 400
    assert (
        "loopback" in blocked.json()["detail"].lower()
        or "localhost" in blocked.json()["detail"].lower()
    )

    # Path traversal dataset name is rejected
    traversal = client.post(
        "/api/runs/execute",
        json={
            "dataset_name": "../pyproject.toml",
            "target_url": "http://127.0.0.1:8000",
            "allow_localhost": True,
            "use_semantic": False,
        },
    )
    assert traversal.status_code == 400

    # Invalid uploaded RunReport JSON returns 422
    bad_upload = client.post(
        "/api/runs/upload",
        json={"label": "broken", "role": "candidate", "report": {"not": "a report"}},
    )
    assert bad_upload.status_code == 422

    # Demo proposals endpoint generates real v1 -> v2 proposals
    prop_resp = client.post("/api/proposals/demo")
    assert prop_resp.status_code == 200
    batch = prop_resp.json()["batch"]
    assert "pricing.md" in batch["changed_files"]
    assert len(batch["proposals"]) >= 1

    first_pid = batch["proposals"][0]["proposal_id"]
    apply_resp = client.post(
        "/api/proposals/apply",
        json={
            "dataset_name": "cloudpulse_v1.json",
            "batch": batch,
            "decisions": [
                {
                    "proposal_id": first_pid,
                    "action": "approve",
                    "question": "Edited Free plan quota question?",
                    "expected_answer": "500 daily API requests.",
                    "required_keywords": ["500"],
                }
            ],
            "new_version": "2.1",
        },
    )
    assert apply_resp.status_code == 200
    applied = apply_resp.json()
    assert applied["filename"] == "cloudpulse_v2.json"
    assert len(applied["result"]["added_case_ids"]) == 1
    assert applied["result"]["dataset"]["version"] == "2.1"

    # Path traversal rejected
    trav_apply = client.post(
        "/api/proposals/apply",
        json={
            "dataset_name": "../datasets/cloudpulse_v1.json",
            "batch": batch,
            "decisions": [],
        },
    )
    assert trav_apply.status_code == 400

    # Unknown proposal ID rejected with 422
    bad_pid = client.post(
        "/api/proposals/apply",
        json={
            "dataset_name": "cloudpulse_v1.json",
            "batch": batch,
            "decisions": [{"proposal_id": "missing-pid", "action": "approve"}],
        },
    )
    assert bad_pid.status_code == 422


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def test_cli_ui_help_and_html_out_export(tmp_path: Path) -> None:
    """CLI exposes `ui` subcommand and `compare --html-out` writes standalone HTML."""
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "120"}
    help_res = cli_runner.invoke(cli_app, ["--help"], env=plain_env)
    assert help_res.exit_code == 0
    assert "ui" in _strip_ansi(help_res.stdout)

    ui_help = cli_runner.invoke(cli_app, ["ui", "--help"], env=plain_env)
    assert ui_help.exit_code == 0
    assert "--reports-dir" in _strip_ansi(ui_help.stdout)

    # Export a standalone HTML report via CLI using real preloaded demo reports
    ui_app = create_ui_app(preload_demo=True)
    runs = ui_app.state.ui_state.list_runs()
    base_json = tmp_path / "base.json"
    cand_json = tmp_path / "cand.json"
    html_file = tmp_path / "diff_report.html"
    base_json.write_text(runs[1][1].model_dump_json(indent=2), encoding="utf-8")
    cand_json.write_text(runs[2][1].model_dump_json(indent=2), encoding="utf-8")

    cmp_res = cli_runner.invoke(
        cli_app,
        [
            "compare",
            "--baseline",
            str(base_json),
            "--candidate",
            str(cand_json),
            "--html-out",
            str(html_file),
        ],
    )
    assert cmp_res.exit_code == 1  # True regression detected
    assert html_file.exists()
    content = html_file.read_text(encoding="utf-8")
    assert '"static_mode": true' in content
    assert "TRUE_REGRESSION" in content or "true_regression" in content


def test_ui_store_dir_persists_runs_across_restarts_and_exposes_matrix_outcomes(
    tmp_path: Path,
) -> None:
    """Runs saved via store_dir survive server restarts and include matrix case_outcomes."""
    store_dir = tmp_path / "persisted_runs"
    app1 = create_ui_app(preload_demo=False, store_dir=store_dir)
    client1 = TestClient(app1)

    r1 = client1.post(
        "/api/runs/demo",
        json={"docs_version": "v2", "fault_mode": "none", "use_semantic": False},
    )
    assert r1.status_code == 200
    r2 = client1.post(
        "/api/runs/demo",
        json={"docs_version": "v2", "fault_mode": "stale_pricing", "use_semantic": False},
    )
    assert r2.status_code == 200

    # Recreate a brand-new FastAPI app pointing at the same store_dir
    app2 = create_ui_app(preload_demo=False, store_dir=store_dir)
    client2 = TestClient(app2)
    dash = client2.get("/api/dashboard").json()
    assert dash["mode"] == "compare"
    assert len(dash["trend"]) == 2
    assert "cp-01" in dash["trend"][0]["case_outcomes"]
    assert dash["trend"][0]["case_outcomes"]["cp-01"]["passed"] is True
    assert dash["trend"][1]["case_outcomes"]["cp-01"]["passed"] is False
