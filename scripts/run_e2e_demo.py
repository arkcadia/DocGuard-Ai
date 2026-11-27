#!/usr/bin/env python3
"""Reproducible offline end-to-end demo proving DocGuard AI's core regression loop."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table

from demo_assistant.app import create_app
from docguard.connector.http_client import SafeAssistantClient
from docguard.engine.comparator import compare_reports
from docguard.engine.runner import run_evaluation
from docguard.llm.base import LLMMessage
from docguard.llm.fake import FakeLLMProvider
from docguard.models.dataset import Dataset
from docguard.models.report import CaseVerdict, DiffReport, RunReport
from docguard.proposals.doc_diff import diff_directories
from docguard.proposals.generator import generate_proposals

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_V1_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v1"
DOCS_V2_DIR = REPO_ROOT / "demo_assistant" / "docs" / "v2"
DATASET_V1_PATH = REPO_ROOT / "datasets" / "cloudpulse_v1.json"
DATASET_V2_PATH = REPO_ROOT / "datasets" / "cloudpulse_v2.json"


@contextmanager
def _run_demo_server(
    *,
    docs_version: str,
    fault_mode: str = "none",
) -> Iterator[str]:
    """Start a real ephemeral `demo_assistant` uvicorn HTTP server on 127.0.0.1:0."""
    fastapi_app = create_app(
        docs_version=docs_version,
        generator_mode="template",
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


def _clean_judge_responder(_messages: Sequence[LLMMessage]) -> str:
    return json.dumps(
        {
            "passed": True,
            "score": 0.95,
            "reasoning": "Answer accurately aligns with CloudPulse documentation.",
        }
    )


def _stale_aware_responder(messages: Sequence[LLMMessage]) -> str:
    user_msg = messages[-1].content
    if "100 daily" in user_msg and "Expected answer: The CloudPulse Free plan" in user_msg:
        return json.dumps(
            {
                "passed": False,
                "score": 0.20,
                "reasoning": "Stale answer returned 100 daily requests instead of 500.",
            }
        )
    return _clean_judge_responder(messages)


def _proposal_responder(_messages: Sequence[LLMMessage]) -> str:
    return json.dumps(
        {
            "proposals": [
                {
                    "proposal_id": "prop-pricing-001",
                    "source_file": "pricing.md",
                    "section": "Free Plan",
                    "change_type": "modified",
                    "source_revision": "v2",
                    "question": (
                        "How many daily API requests are included in the CloudPulse Free plan?"
                    ),
                    "expected_answer": (
                        "The CloudPulse Free plan includes 500 daily API requests."
                    ),
                    "required_keywords": ["500", "Free"],
                    "expected_sources": ["pricing.md"],
                    "rationale": (
                        "Free plan daily request quota increased from 100 to 500 in v2."
                    ),
                    "diff_excerpt": "- 100 daily API requests\n+ 500 daily API requests",
                },
                {
                    "proposal_id": "prop-webhooks-002",
                    "source_file": "webhooks.md",
                    "section": "Delivery & Retries",
                    "change_type": "modified",
                    "source_revision": "v2",
                    "question": "What is the CloudPulse webhook retry schedule?",
                    "expected_answer": (
                        "CloudPulse waits 10 seconds before retrying and makes up to 5 attempts."
                    ),
                    "required_keywords": ["10-second", "5"],
                    "expected_sources": ["webhooks.md"],
                    "rationale": (
                        "Webhook retry policy updated from 5s/3 attempts to 10s/5 attempts."
                    ),
                    "diff_excerpt": "- 5-second delay, 3 attempts\n+ 10-second delay, 5 attempts",
                },
            ]
        }
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"E2E demo verification failed: {message}")


def _print_diff_summary(console: Console, title: str, diff: DiffReport) -> None:
    table = Table(title=escape_markup(title))
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("has_true_regression", str(diff.has_true_regression))
    table.add_row("True Regressions", str(diff.true_regressions))
    table.add_row("Doc Evolutions", str(diff.doc_evolutions))
    table.add_row("Improvements", str(diff.improvements))
    table.add_row("Unchanged Pass", str(diff.unchanged_pass))
    table.add_row("Unchanged Fail", str(diff.unchanged_fail))
    console.print(table)


def main() -> int:
    """Execute the full DocGuard AI offline end-to-end demonstration."""
    console = Console()
    console.print("[bold]DocGuard AI — End-to-End Regression & Evolution Demo (Offline)[/bold]")

    ds_v1 = Dataset.model_validate_json(DATASET_V1_PATH.read_text(encoding="utf-8"))
    ds_v2 = Dataset.model_validate_json(DATASET_V2_PATH.read_text(encoding="utf-8"))

    # Step 1: Run v1 baseline against clean v1 demo_assistant
    with (
        _run_demo_server(docs_version="v1", fault_mode="none") as v1_url,
        SafeAssistantClient(v1_url, allow_localhost=True) as v1_client,
    ):
        report_v1: RunReport = run_evaluation(
            ds_v1,
            v1_client,
            FakeLLMProvider(responder=_clean_judge_responder),
            use_semantic=True,
        )

    _require(
        report_v1.metrics.total_cases == 15 and report_v1.pass_rate == 1.0,
        f"Expected 15/15 passing on v1 clean, got {report_v1.metrics.passed_cases}/"
        f"{report_v1.metrics.total_cases}",
    )

    # Step 2: Run v2 candidate against clean v2 demo_assistant
    with (
        _run_demo_server(docs_version="v2", fault_mode="none") as v2_url,
        SafeAssistantClient(v2_url, allow_localhost=True) as v2_client,
    ):
        report_v2: RunReport = run_evaluation(
            ds_v2,
            v2_client,
            FakeLLMProvider(responder=_clean_judge_responder),
            use_semantic=True,
        )

    _require(
        report_v2.metrics.total_cases == 15 and report_v2.pass_rate == 1.0,
        f"Expected 15/15 passing on v2 clean, got {report_v2.metrics.passed_cases}/"
        f"{report_v2.metrics.total_cases}",
    )

    # Step 3: Compare v1 -> v2 (Legitimate Documentation Evolution)
    evolution_diff = compare_reports(report_v1, report_v2)
    _require(
        evolution_diff.has_true_regression is False,
        "Expected has_true_regression=False for v1->v2 evolution, got True",
    )
    _require(
        evolution_diff.true_regressions == 0,
        f"Expected true_regressions==0 for v1->v2 evolution, got {evolution_diff.true_regressions}",
    )
    _require(
        evolution_diff.doc_evolutions == 2,
        f"Expected doc_evolutions==2 for v1->v2 evolution, got {evolution_diff.doc_evolutions}",
    )

    console.print(
        "\n[bold green]1. Legitimate Documentation Evolution (v1 -> v2)[/bold green] "
        "— pricing quota updated from 100 to 500 daily requests; webhook retries updated."
    )
    _print_diff_summary(console, "v1 -> v2 Doc Evolution Comparison", evolution_diff)

    # Step 4: Run v2 against stale_pricing fault mode & detect True Regression
    with (
        _run_demo_server(docs_version="v2", fault_mode="stale_pricing") as stale_url,
        SafeAssistantClient(stale_url, allow_localhost=True) as stale_client,
    ):
        report_v2_stale: RunReport = run_evaluation(
            ds_v2,
            stale_client,
            FakeLLMProvider(responder=_stale_aware_responder),
            use_semantic=True,
        )

    regression_diff = compare_reports(report_v2, report_v2_stale)
    _require(
        regression_diff.has_true_regression is True,
        "Expected has_true_regression=True for v2 stale_pricing regression",
    )
    _require(
        regression_diff.true_regressions >= 1,
        f"Expected true_regressions>=1, got {regression_diff.true_regressions}",
    )

    stale_pricing_case = next(
        (res for res in report_v2_stale.results if res.case_id == "cp-01"),
        None,
    )
    _require(
        stale_pricing_case is not None and not stale_pricing_case.passed,
        "Expected cp-01 to fail under stale_pricing fault mode",
    )
    regressed_diffs = [
        d for d in regression_diff.case_diffs if d.verdict == CaseVerdict.TRUE_REGRESSION
    ]
    _require(
        any(d.case_id == "cp-01" for d in regressed_diffs),
        "Expected cp-01 to be flagged as TRUE_REGRESSION",
    )

    console.print(
        "\n[bold red]2. True Regression Detected (v2 clean -> v2 stale_pricing)[/bold red] "
        "— assistant returned stale 100 daily requests instead of documented 500 on unchanged v2."
    )
    _print_diff_summary(console, "v2 Clean vs v2 Stale Pricing Regression", regression_diff)

    # Step 5: Generate candidate test proposals from v1 -> v2 Markdown diff
    diffs = diff_directories(DOCS_V1_DIR, DOCS_V2_DIR)
    batch = generate_proposals(
        diffs,
        FakeLLMProvider(responder=_proposal_responder),
        source_revision="v2",
    )
    _require(
        len(batch.changed_files) == 2,
        f"Expected 2 changed files between v1 and v2 docs, got {batch.changed_files}",
    )
    _require(
        len(batch.proposals) >= 1,
        "Expected at least 1 generated TestProposal from v1 -> v2 Markdown diff",
    )

    prop_table = Table(title="3. Generated Test Proposals from Markdown Diff (v1 -> v2)")
    prop_table.add_column("ID", style="cyan")
    prop_table.add_column("File")
    prop_table.add_column("Type")
    prop_table.add_column("Keywords")
    prop_table.add_column("Question")
    for proposal in batch.proposals:
        prop_table.add_row(
            escape_markup(proposal.proposal_id),
            escape_markup(proposal.source_file),
            escape_markup(proposal.change_type),
            escape_markup(", ".join(proposal.required_keywords)),
            escape_markup(proposal.question),
        )
    console.print("\n")
    console.print(prop_table)
    console.print(
        "\n[bold green]E2E Demo Completed Successfully:[/bold green] "
        "verified legitimate doc evolution (exit 0), true regression detection (exit 1 gate), "
        "and Markdown-diff proposal generation."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
