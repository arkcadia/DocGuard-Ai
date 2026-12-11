"""Typer + Rich CLI entrypoints for DocGuard AI."""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, NoReturn

import httpx
import typer
import uvicorn
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table

from demo_assistant.app import create_app
from demo_assistant.generator import (
    VALID_DOCS_VERSIONS,
    VALID_FAULT_MODES,
    VALID_GENERATOR_MODES,
)
from docguard.config import DocGuardConfig, load_config
from docguard.connector.http_client import SafeAssistantClient
from docguard.connector.security import SSRFError
from docguard.engine.comparator import compare_reports
from docguard.engine.runner import run_evaluation
from docguard.llm.base import LLMMessage, LLMProvider, LLMProviderError
from docguard.llm.fake import FakeLLMProvider
from docguard.llm.ollama import OllamaProvider
from docguard.llm.openai_compat import OpenAICompatibleProvider
from docguard.models.dataset import Dataset
from docguard.models.proposal import ProposalBatch
from docguard.models.report import CaseVerdict, DiffReport, RunReport
from docguard.proposals.applier import ApplyDecision, apply_proposals
from docguard.proposals.doc_diff import diff_directories, diff_git_refs
from docguard.proposals.generator import generate_proposals
from docguard.reporters.markdown import render_diff_markdown, render_run_markdown
from docguard.ui.export import render_standalone_html
from docguard.ui.server import create_ui_app

app = typer.Typer(
    name="docguard",
    help="DocGuard AI — regression-testing engine for documentation-grounded RAG assistants.",
    no_args_is_help=True,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DATASETS_DIR = _REPO_ROOT / "datasets"


def _stdout_console() -> Console:
    """Create a fresh stdout Console per call so Typer CliRunner captures output."""
    return Console()


def _stderr_console() -> Console:
    """Create a fresh stderr Console per call so Typer CliRunner captures errors."""
    return Console(stderr=True)


def _fail(message: str, code: int = 2) -> NoReturn:
    """Print an error message to stderr and exit with a non-zero status code."""
    _stderr_console().print(f"[red]Error:[/red] {escape_markup(message)}")
    raise typer.Exit(code=code)


def _write_text_output(path: Path, content: str) -> None:
    """Write UTF-8 text content to `path`, creating parent directories if needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        _fail(f"Failed to write output file {path}: {exc}", code=2)


def _write_json_output(path: Path, content: str) -> None:
    """Write UTF-8 JSON content to `path`, creating parent directories if needed."""
    _write_text_output(path, content + "\n")


def _build_llm(*, fake_llm: bool, model: str | None) -> LLMProvider:
    """Instantiate either FakeLLMProvider or OllamaProvider with model validation."""
    if model is not None and not model.strip():
        _fail("model must not be empty or whitespace-only", code=2)
    if fake_llm:
        resolved = model.strip() if model is not None else "fake-qwen2.5:7b"
        return FakeLLMProvider(model=resolved)
    try:
        return OllamaProvider(model=model)
    except ValueError as exc:
        _fail(str(exc), code=2)


def _load_dataset(path: Path) -> Dataset:
    """Read and validate a Dataset JSON file."""
    if not path.exists():
        _fail(f"Dataset file not found: {path}", code=2)
    if not path.is_file():
        _fail(f"Dataset path is not a file: {path}", code=2)
    try:
        raw = path.read_text(encoding="utf-8")
        return Dataset.model_validate_json(raw)
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        _fail(f"Invalid dataset file {path}: {exc}", code=2)


def _load_run_report(path: Path, label: str) -> RunReport:
    """Read and validate a RunReport JSON file."""
    if not path.exists():
        _fail(f"{label} report file not found: {path}", code=2)
    if not path.is_file():
        _fail(f"{label} report path is not a file: {path}", code=2)
    try:
        raw = path.read_text(encoding="utf-8")
        return RunReport.model_validate_json(raw)
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        _fail(f"Invalid {label} RunReport file {path}: {exc}", code=2)


def _render_run_report(console: Console, report: RunReport) -> None:
    """Render a Rich summary and per-case table for a RunReport."""
    console.print(
        f"[bold]DocGuard Evaluation[/bold] | dataset={escape_markup(report.dataset_name)} "
        f"v{escape_markup(report.dataset_version)} "
        f"(rev={escape_markup(report.source_revision)}) | "
        f"model={escape_markup(report.llm_model)}"
    )
    console.print(
        f"Pass rate: {report.pass_rate:.1%} "
        f"({report.metrics.passed_cases}/{report.metrics.total_cases}) | "
        f"Overall score: {report.overall_score:.3f} | "
        f"Errors: {report.metrics.error_count} ({report.metrics.error_rate:.1%}) | "
        f"Latency p50/p95: {report.metrics.latency_p50_ms:.1f}/"
        f"{report.metrics.latency_p95_ms:.1f} ms | "
        f"Tokens: {report.metrics.total_estimated_tokens}"
    )

    table = Table(title=f"Run {escape_markup(report.run_id)}")
    table.add_column("Case ID", style="cyan")
    table.add_column("Passed")
    table.add_column("Score", justify="right")
    table.add_column("Det", justify="right")
    table.add_column("Sem", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Error")

    for res in report.results:
        sem_str = f"{res.semantic.score:.2f}" if res.semantic is not None else "-"
        status_str = "[green]PASS[/green]" if res.passed else "[red]FAIL[/red]"
        err_str = res.error or (res.semantic.error if res.semantic else "") or ""
        table.add_row(
            escape_markup(res.case_id),
            status_str,
            f"{res.score:.3f}",
            f"{res.deterministic.score:.2f}",
            sem_str,
            f"{res.latency_ms:.1f}",
            escape_markup(err_str[:60]),
        )

    console.print(table)


def _render_diff_report(console: Console, diff: DiffReport) -> None:
    """Render a Rich summary and per-case diff table for a DiffReport."""
    status_label = (
        "[red]TRUE REGRESSION DETECTED[/red]"
        if diff.has_true_regression
        else "[green]NO TRUE REGRESSION[/green]"
    )
    console.print(
        f"[bold]DocGuard Comparison[/bold] | {escape_markup(diff.baseline_run_id)} -> "
        f"{escape_markup(diff.candidate_run_id)} | {status_label}"
    )

    summary_table = Table(title="Comparison Summary")
    summary_table.add_column("Category", style="cyan")
    summary_table.add_column("Count", justify="right")
    summary_table.add_row("True Regression", str(diff.true_regressions))
    summary_table.add_row("Doc Evolution", str(diff.doc_evolutions))
    if diff.flaky_cases > 0:
        summary_table.add_row("Flaky", str(diff.flaky_cases))
    summary_table.add_row("Improvement", str(diff.improvements))
    summary_table.add_row("Unchanged Pass", str(diff.unchanged_pass))
    summary_table.add_row("Unchanged Fail", str(diff.unchanged_fail))
    summary_table.add_row("Added", str(diff.added))
    summary_table.add_row("Removed", str(diff.removed))
    console.print(summary_table)

    case_table = Table(title="Case Diffs")
    case_table.add_column("Case ID", style="cyan")
    case_table.add_column("Verdict")
    case_table.add_column("Pass (Base -> Cand)")
    case_table.add_column("Score (Base -> Cand)", justify="right")
    case_table.add_column("Reason")

    for cd in diff.case_diffs:
        verdict_label = escape_markup(cd.verdict.value)
        if cd.verdict == CaseVerdict.TRUE_REGRESSION:
            verdict_display = f"[red]{verdict_label}[/red]"
        elif cd.verdict in (CaseVerdict.DOC_EVOLUTION, CaseVerdict.FLAKY):
            verdict_display = f"[yellow]{verdict_label}[/yellow]"
        elif cd.verdict == CaseVerdict.IMPROVEMENT:
            verdict_display = f"[green]{verdict_label}[/green]"
        else:
            verdict_display = verdict_label

        base_p = "-" if cd.baseline_passed is None else ("PASS" if cd.baseline_passed else "FAIL")
        cand_p = "-" if cd.candidate_passed is None else ("PASS" if cd.candidate_passed else "FAIL")
        base_s = "-" if cd.baseline_score is None else f"{cd.baseline_score:.2f}"
        cand_s = "-" if cd.candidate_score is None else f"{cd.candidate_score:.2f}"
        case_table.add_row(
            escape_markup(cd.case_id),
            verdict_display,
            f"{base_p} -> {cand_p}",
            f"{base_s} -> {cand_s}",
            escape_markup(cd.reason),
        )

    console.print(case_table)


def _stale_aware_responder(messages: Sequence[LLMMessage]) -> str:
    """FakeLLMProvider responder that grades stale 100-req pricing answers accurately."""
    user_msg = messages[-1].content
    if "100 daily" in user_msg and "Expected answer: The CloudPulse Free plan" in user_msg:
        return json.dumps(
            {
                "passed": False,
                "score": 0.20,
                "reasoning": "Returned stale Free plan quota of 100 daily requests instead of 500.",
            }
        )
    return json.dumps(
        {
            "passed": True,
            "score": 0.95,
            "reasoning": "Answer accurately matches the reference documentation.",
        }
    )


def _ensure_semantic_judge_ok(report: RunReport) -> None:
    """Fail fast when semantic LLM evaluation reports a judge/provider error."""
    for res in report.results:
        if res.error is not None or not res.answer.strip():
            continue
        if res.semantic is not None and res.semantic.error is not None:
            _fail(
                f"Ollama semantic evaluation failed ({res.case_id}): {res.semantic.error}",
                code=2,
            )


@contextmanager
def _ephemeral_demo_server(
    *,
    docs_version: str = "v1",
    fault_mode: str = "none",
    generator_mode: str = "template",
    latency_delay_s: float | None = None,
) -> Iterator[str]:
    """Start a real ephemeral demo_assistant uvicorn server on 127.0.0.1:0."""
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


@app.command("run")
def run_cmd(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", "-d", help="Path to evaluation Dataset JSON file."),
    ],
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Assistant base URL (http/https; or set in --config)."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional path to docguard.toml or docguard.json config."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write RunReport JSON."),
    ] = None,
    html_out: Annotated[
        Path | None,
        typer.Option(
            "--html-out",
            help="Optional path to write a standalone Health Pulse HTML report.",
        ),
    ] = None,
    markdown_out: Annotated[
        Path | None,
        typer.Option(
            "--markdown-out",
            help="Optional path to write a GitHub-flavored Markdown summary.",
        ),
    ] = None,
    allow_localhost: Annotated[
        bool,
        typer.Option("--allow-localhost", help="Allow loopback/localhost assistant URLs."),
    ] = False,
    fake_llm: Annotated[
        bool,
        typer.Option("--fake-llm", help="Use deterministic offline FakeLLMProvider."),
    ] = False,
    no_semantic: Annotated[
        bool,
        typer.Option("--no-semantic", help="Skip LLM-as-a-Judge semantic evaluation."),
    ] = False,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="Judge provider override: ollama, openai_compat, or fake.",
        ),
    ] = None,
    judge_base_url: Annotated[
        str | None,
        typer.Option("--judge-base-url", help="Override base URL for judge provider."),
    ] = None,
    judge_api_key_env: Annotated[
        str | None,
        typer.Option(
            "--judge-api-key-env",
            help="Environment variable name holding judge API key (for openai_compat).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override judge model name (default: qwen2.5:7b)."),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option(
            "--concurrency",
            "-j",
            help="Number of concurrent case evaluations (1-32).",
        ),
    ] = None,
    trials: Annotated[
        int,
        typer.Option(
            "--trials",
            help="Number of repeated trials per case for flake detection (1-10).",
        ),
    ] = 1,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="HTTP request timeout in seconds."),
    ] = None,
) -> None:
    """Run an evaluation dataset against a target HTTP RAG assistant."""
    ds = _load_dataset(dataset)
    if model is not None and not model.strip():
        _fail("model must not be empty or whitespace-only", code=2)

    cfg = DocGuardConfig()
    if config is not None:
        try:
            cfg = load_config(config)
        except (FileNotFoundError, OSError, ValueError, ValidationError) as exc:
            _fail(f"Invalid config ({config}): {exc}", code=2)

    resolved_target = target if target is not None else cfg.target_url
    if not resolved_target or not resolved_target.strip():
        _fail("Missing target URL: pass --target URL or set target_url in --config.", code=2)

    resolved_allow_localhost = allow_localhost or cfg.allow_localhost
    resolved_timeout = timeout if timeout is not None else cfg.runner.timeout
    resolved_concurrency = concurrency if concurrency is not None else cfg.runner.concurrency
    resolved_model = model if model is not None else cfg.judge.model

    if fake_llm:
        resolved_provider = "fake"
    elif provider is not None:
        resolved_provider = provider.strip().lower()
    else:
        resolved_provider = cfg.judge.provider

    if resolved_provider not in {"ollama", "openai_compat", "fake"}:
        _fail(
            f"Unsupported --provider {resolved_provider!r}; "
            "expected 'ollama', 'openai_compat', or 'fake'.",
            code=2,
        )

    llm: LLMProvider | None
    if no_semantic:
        llm = None
    elif resolved_provider == "fake":
        llm = _build_llm(fake_llm=True, model=resolved_model)
    elif resolved_provider == "openai_compat":
        try:
            llm = OpenAICompatibleProvider(
                base_url=judge_base_url if judge_base_url is not None else cfg.judge.base_url,
                model=resolved_model,
                api_key_env=(
                    judge_api_key_env if judge_api_key_env is not None else cfg.judge.api_key_env
                ),
                allow_localhost=resolved_allow_localhost or cfg.judge.allow_localhost,
                timeout=cfg.judge.timeout,
            )
        except (SSRFError, ValueError) as exc:
            _fail(str(exc), code=2)
    else:
        try:
            llm = OllamaProvider(
                base_url=judge_base_url if judge_base_url is not None else cfg.judge.base_url,
                model=resolved_model,
                timeout=cfg.judge.timeout,
            )
        except ValueError as exc:
            _fail(str(exc), code=2)

    try:
        with SafeAssistantClient(
            resolved_target,
            allow_localhost=resolved_allow_localhost,
            timeout=resolved_timeout,
            adapter=cfg.adapter,
        ) as client:
            report = run_evaluation(
                ds,
                client,
                llm=llm,
                use_semantic=not no_semantic,
                model=resolved_model,
                concurrency=resolved_concurrency,
                trials=trials,
            )
    except (SSRFError, ValueError, RuntimeError) as exc:
        _fail(str(exc), code=2)

    if output is not None:
        _write_json_output(output, report.model_dump_json(indent=2))
    if html_out is not None:
        _write_text_output(html_out, render_standalone_html(candidate=report))
    if markdown_out is not None:
        _write_text_output(markdown_out, render_run_markdown(report))
    _render_run_report(_stdout_console(), report)


@app.command("compare")
def compare_cmd(
    baseline: Annotated[
        Path,
        typer.Option("--baseline", "-b", help="Path to baseline RunReport JSON."),
    ],
    candidate: Annotated[
        Path,
        typer.Option("--candidate", "-c", help="Path to candidate RunReport JSON."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write DiffReport JSON."),
    ] = None,
    html_out: Annotated[
        Path | None,
        typer.Option(
            "--html-out",
            help="Optional path to write a standalone Health Pulse HTML comparison report.",
        ),
    ] = None,
    markdown_out: Annotated[
        Path | None,
        typer.Option(
            "--markdown-out",
            help="Optional path to write a GitHub-flavored Markdown PR summary.",
        ),
    ] = None,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold",
            help="Score drop threshold for true regression detection (0.0-1.0).",
        ),
    ] = 0.15,
    fail_on_flaky: Annotated[
        bool,
        typer.Option(
            "--fail-on-flaky/--no-fail-on-flaky",
            help="Treat flaky multi-trial cases as blocking CI regressions (exit 1).",
        ),
    ] = False,
) -> None:
    """Compare candidate vs. baseline RunReports and exit 1 on true regressions."""
    base_report = _load_run_report(baseline, "Baseline")
    cand_report = _load_run_report(candidate, "Candidate")

    try:
        diff = compare_reports(
            base_report,
            cand_report,
            score_drop_threshold=threshold,
            fail_on_flaky=fail_on_flaky,
        )
    except ValueError as exc:
        _fail(str(exc), code=2)

    if output is not None:
        _write_json_output(output, diff.model_dump_json(indent=2))
    if html_out is not None:
        _write_text_output(
            html_out,
            render_standalone_html(
                candidate=cand_report,
                baseline=base_report,
                diff=diff,
                threshold=threshold,
            ),
        )
    if markdown_out is not None:
        _write_text_output(
            markdown_out,
            render_diff_markdown(
                diff,
                baseline=base_report,
                candidate=cand_report,
                threshold=threshold,
            ),
        )
    _render_diff_report(_stdout_console(), diff)

    if diff.has_true_regression:
        raise typer.Exit(code=1)


@app.command("propose")
def propose_cmd(
    base_dir: Annotated[
        Path | None,
        typer.Option("--base-dir", help="Baseline Markdown docs directory."),
    ] = None,
    head_dir: Annotated[
        Path | None,
        typer.Option("--head-dir", help="Updated Markdown docs directory."),
    ] = None,
    repo: Annotated[
        Path | None,
        typer.Option("--repo", help="Git repository path (used with --base-ref/--head-ref)."),
    ] = None,
    base_ref: Annotated[
        str | None,
        typer.Option("--base-ref", help="Baseline Git commit/tag/ref."),
    ] = None,
    head_ref: Annotated[
        str | None,
        typer.Option("--head-ref", help="Target Git commit/tag/ref."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write ProposalBatch JSON."),
    ] = None,
    source_revision: Annotated[
        str,
        typer.Option("--source-revision", help="Revision label attached to generated proposals."),
    ] = "head",
    fake_llm: Annotated[
        bool,
        typer.Option("--fake-llm", help="Use deterministic offline FakeLLMProvider."),
    ] = False,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override LLM model name (default: qwen2.5:7b)."),
    ] = None,
) -> None:
    """Generate candidate TestProposals from directory or Git Markdown diffs."""
    has_dir_args = base_dir is not None or head_dir is not None
    has_git_args = repo is not None or base_ref is not None or head_ref is not None

    if has_dir_args and has_git_args:
        _fail(
            "Specify either directory diff (--base-dir/--head-dir) or "
            "Git diff (--base-ref/--head-ref), not both.",
            code=2,
        )
    if not has_dir_args and not has_git_args:
        _fail(
            "Specify either --base-dir and --head-dir, or --base-ref and --head-ref.",
            code=2,
        )
    if has_dir_args and (base_dir is None or head_dir is None):
        _fail("Both --base-dir and --head-dir are required for directory diffs.", code=2)
    if has_git_args and (base_ref is None or head_ref is None):
        _fail("Both --base-ref and --head-ref are required for Git diffs.", code=2)
    if not source_revision.strip():
        _fail("source_revision must not be empty or whitespace-only", code=2)

    try:
        if has_dir_args:
            assert base_dir is not None and head_dir is not None
            diffs = diff_directories(base_dir, head_dir)
        else:
            assert base_ref is not None and head_ref is not None
            diffs = diff_git_refs(repo or Path.cwd(), base_ref, head_ref)
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        _fail(str(exc), code=2)

    llm = _build_llm(fake_llm=fake_llm, model=model)

    try:
        batch = generate_proposals(
            diffs,
            llm,
            source_revision=source_revision,
            model=model,
        )
    except (LLMProviderError, ValueError) as exc:
        _fail(str(exc), code=2)

    if output is not None:
        _write_json_output(output, batch.model_dump_json(indent=2))

    console = _stdout_console()
    console.print(
        f"[bold]DocGuard Proposals[/bold] | "
        f"source_revision={escape_markup(batch.source_revision)} | "
        f"changed_files={len(batch.changed_files)} | proposals={len(batch.proposals)}"
    )
    table = Table(title="Candidate Test Proposals")
    table.add_column("ID", style="cyan")
    table.add_column("File")
    table.add_column("Type")
    table.add_column("Question")
    table.add_column("Keywords")
    for prop in batch.proposals:
        table.add_row(
            escape_markup(prop.proposal_id),
            escape_markup(prop.source_file),
            escape_markup(prop.change_type),
            escape_markup(prop.question),
            escape_markup(", ".join(prop.required_keywords)),
        )
    console.print(table)


def _write_atomic_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a temporary sibling file and os.replace."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".docguard-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    except OSError as exc:
        _fail(f"Failed to write output file {path}: {exc}", code=2)


def _load_proposal_batch(path: Path) -> ProposalBatch:
    if not path.exists() or not path.is_file():
        _fail(f"Proposals file not found: {path}", code=2)
    try:
        raw = path.read_text(encoding="utf-8")
        return ProposalBatch.model_validate_json(raw)
    except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
        _fail(f"Invalid ProposalBatch JSON ({path}): {exc}", code=2)


def _parse_csv_ids(raw: str | None) -> list[str]:
    if raw is None:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


@app.command("apply-proposals")
def apply_proposals_cmd(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", "-d", help="Path to existing Dataset JSON file."),
    ],
    proposals: Annotated[
        Path,
        typer.Option("--proposals", "-p", help="Path to ProposalBatch JSON file."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Path to write updated Dataset JSON."),
    ] = None,
    in_place: Annotated[
        bool,
        typer.Option("--in-place", help="Atomically update --dataset in place."),
    ] = False,
    only: Annotated[
        str | None,
        typer.Option("--only", help="Comma-separated proposal IDs to approve."),
    ] = None,
    exclude: Annotated[
        str | None,
        typer.Option("--exclude", help="Comma-separated proposal IDs to reject."),
    ] = None,
    version: Annotated[
        str | None,
        typer.Option("--version", help="Optional updated Dataset.version string."),
    ] = None,
    source_revision: Annotated[
        str | None,
        typer.Option(
            "--source-revision",
            help="Optional source_revision override (defaults to ProposalBatch.source_revision).",
        ),
    ] = None,
    update_existing: Annotated[
        bool,
        typer.Option(
            "--update-existing",
            help="Update existing cases matching source_doc + question instead of appending.",
        ),
    ] = False,
) -> None:
    """Apply reviewed TestProposals into an updated versioned Dataset JSON."""
    if output is not None and in_place:
        _fail("Use either --output or --in-place, not both.", code=2)
    if output is None and not in_place:
        _fail("Specify either --output PATH or --in-place.", code=2)

    ds = _load_dataset(dataset)
    batch = _load_proposal_batch(proposals)

    only_ids = _parse_csv_ids(only)
    exclude_ids = _parse_csv_ids(exclude)
    if only_ids and exclude_ids:
        _fail("Use either --only or --exclude, not both.", code=2)

    valid_ids = {p.proposal_id for p in batch.proposals}
    for pid in (*only_ids, *exclude_ids):
        if pid not in valid_ids:
            _fail(f"Unknown proposal_id {pid!r} (not found in {proposals}).", code=2)

    decisions: list[ApplyDecision] | None = None
    if only_ids:
        only_set = set(only_ids)
        decisions = [
            ApplyDecision(
                proposal_id=p.proposal_id,
                action="approve" if p.proposal_id in only_set else "reject",
            )
            for p in batch.proposals
        ]
    elif exclude_ids:
        excl_set = set(exclude_ids)
        decisions = [
            ApplyDecision(
                proposal_id=p.proposal_id,
                action="reject" if p.proposal_id in excl_set else "approve",
            )
            for p in batch.proposals
        ]

    try:
        applied = apply_proposals(
            ds,
            batch,
            decisions=decisions,
            new_version=version,
            new_source_revision=source_revision,
            update_existing_matching_doc=update_existing,
        )
    except ValueError as exc:
        _fail(str(exc), code=2)

    dest = dataset if in_place else output
    assert dest is not None
    serialized = applied.dataset.model_dump_json(indent=2) + "\n"
    if in_place:
        _write_atomic_text(dest, serialized)
    else:
        _write_text_output(dest, serialized)

    console = _stdout_console()
    console.print(
        f"[bold]DocGuard Apply Proposals[/bold] | "
        f"dataset={escape_markup(applied.dataset.name)} | "
        f"version={escape_markup(applied.dataset.version)} | "
        f"source_revision={escape_markup(applied.dataset.source_revision)} | "
        f"added={len(applied.added_case_ids)} | "
        f"updated={len(applied.updated_case_ids)} | "
        f"skipped={len(applied.skipped_proposal_ids)} | "
        f"total_cases={len(applied.dataset.cases)}"
    )
    table = Table(title="Dataset Update Summary")
    table.add_column("Action", style="cyan")
    table.add_column("IDs")
    table.add_row("Added", ", ".join(applied.added_case_ids) or "-")
    table.add_row("Updated", ", ".join(applied.updated_case_ids) or "-")
    table.add_row("Skipped", ", ".join(applied.skipped_proposal_ids) or "-")
    console.print(table)


@app.command("demo")
def demo_cmd(
    serve: Annotated[
        bool,
        typer.Option(
            "--serve/--no-serve",
            help="Serve demo_assistant over HTTP instead of running a one-shot showcase.",
        ),
    ] = False,
    docs_version: Annotated[
        str,
        typer.Option("--docs-version", help="CloudPulse documentation version (v1 or v2)."),
    ] = "v1",
    fault_mode: Annotated[
        str,
        typer.Option("--fault-mode", help="Demo assistant fault-injection mode."),
    ] = "none",
    generator_mode: Annotated[
        str,
        typer.Option(
            "--generator-mode",
            help="Demo assistant generator mode (template or ollama).",
        ),
    ] = "template",
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host when --serve is enabled."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Bind port when --serve is enabled."),
    ] = 8000,
    latency_ms: Annotated[
        float | None,
        typer.Option("--latency-ms", help="Delay in ms for high_latency fault mode."),
    ] = None,
    fake_llm: Annotated[
        bool,
        typer.Option(
            "--fake-llm/--no-fake-llm",
            help="Use deterministic offline FakeLLMProvider in one-shot demo mode.",
        ),
    ] = True,
) -> None:
    """Serve the CloudPulse demo assistant or run a local one-shot evaluation showcase."""
    if docs_version not in VALID_DOCS_VERSIONS:
        allowed_v = ", ".join(sorted(VALID_DOCS_VERSIONS))
        _fail(f"Invalid --docs-version {docs_version!r}; expected one of: {allowed_v}", code=2)
    if fault_mode not in VALID_FAULT_MODES:
        allowed_f = ", ".join(sorted(VALID_FAULT_MODES))
        _fail(f"Invalid --fault-mode {fault_mode!r}; expected one of: {allowed_f}", code=2)
    if generator_mode not in VALID_GENERATOR_MODES:
        allowed_g = ", ".join(sorted(VALID_GENERATOR_MODES))
        _fail(f"Invalid --generator-mode {generator_mode!r}; expected one of: {allowed_g}", code=2)
    if not host.strip():
        _fail("--host must not be empty", code=2)
    if not (1 <= port <= 65535):
        _fail(f"Invalid --port {port}; expected 1..65535", code=2)
    if latency_ms is not None and (
        isinstance(latency_ms, bool) or not math.isfinite(latency_ms) or latency_ms < 0.0
    ):
        _fail(f"Invalid --latency-ms {latency_ms}; expected a non-negative finite number", code=2)

    latency_delay_s = latency_ms / 1000.0 if latency_ms is not None else None
    console = _stdout_console()

    if serve:
        try:
            fastapi_app = create_app(
                docs_version=docs_version,
                generator_mode=generator_mode,
                fault_mode=fault_mode,
                latency_delay_s=latency_delay_s,
            )
        except ValueError as exc:
            _fail(str(exc), code=2)

        console.print(
            f"[bold green]CloudPulse Demo Assistant[/bold green] listening at "
            f"http://{escape_markup(host)}:{port} (docs={escape_markup(docs_version)}, "
            f"generator={escape_markup(generator_mode)}, "
            f"fault={escape_markup(fault_mode)})"
        )
        sys.stdout.flush()
        config = uvicorn.Config(fastapi_app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        server.run()
        return

    ds_v1 = _load_dataset(_DEFAULT_DATASETS_DIR / "cloudpulse_v1.json")
    ds_v2 = _load_dataset(_DEFAULT_DATASETS_DIR / "cloudpulse_v2.json")

    def _make_judge(*, stale_aware: bool = False) -> LLMProvider:
        if fake_llm:
            return FakeLLMProvider(
                responder=_stale_aware_responder if stale_aware else None,
            )
        return OllamaProvider()

    try:
        with (
            _ephemeral_demo_server(docs_version="v1", fault_mode="none") as v1_url,
            SafeAssistantClient(v1_url, allow_localhost=True) as v1_client,
        ):
            report_v1 = run_evaluation(
                ds_v1,
                v1_client,
                llm=_make_judge(),
                use_semantic=True,
            )
        if not fake_llm:
            _ensure_semantic_judge_ok(report_v1)

        with (
            _ephemeral_demo_server(docs_version="v2", fault_mode="none") as v2_url,
            SafeAssistantClient(v2_url, allow_localhost=True) as v2_client,
        ):
            report_v2 = run_evaluation(
                ds_v2,
                v2_client,
                llm=_make_judge(),
                use_semantic=True,
            )
        if not fake_llm:
            _ensure_semantic_judge_ok(report_v2)

        with (
            _ephemeral_demo_server(docs_version="v2", fault_mode="stale_pricing") as stale_url,
            SafeAssistantClient(stale_url, allow_localhost=True) as stale_client,
        ):
            report_v2_stale = run_evaluation(
                ds_v2,
                stale_client,
                llm=_make_judge(stale_aware=True),
                use_semantic=True,
            )
        if not fake_llm:
            _ensure_semantic_judge_ok(report_v2_stale)

        custom_report: RunReport | None = None
        if docs_version != "v1" or fault_mode != "none" or generator_mode != "template":
            custom_ds = ds_v1 if docs_version == "v1" else ds_v2
            with (
                _ephemeral_demo_server(
                    docs_version=docs_version,
                    fault_mode=fault_mode,
                    generator_mode=generator_mode,
                    latency_delay_s=latency_delay_s,
                ) as custom_url,
                SafeAssistantClient(custom_url, allow_localhost=True) as custom_client,
            ):
                custom_report = run_evaluation(
                    custom_ds,
                    custom_client,
                    llm=_make_judge(stale_aware=fault_mode == "stale_pricing"),
                    use_semantic=True,
                )
            if not fake_llm:
                _ensure_semantic_judge_ok(custom_report)
    except typer.Exit:
        raise
    except (SSRFError, ValueError, RuntimeError) as exc:
        _fail(str(exc), code=2)

    evolution_diff = compare_reports(report_v1, report_v2)
    if evolution_diff.has_true_regression or evolution_diff.doc_evolutions <= 0:
        _fail(
            "Demo Scenario 1 (v1 -> v2) did not produce expected legitimate doc evolution "
            f"(has_true_regression={evolution_diff.has_true_regression}, "
            f"doc_evolutions={evolution_diff.doc_evolutions}).",
            code=2,
        )

    regression_diff = compare_reports(report_v2, report_v2_stale)
    if not regression_diff.has_true_regression:
        _fail(
            "Demo Scenario 2 (v2 clean vs v2 stale_pricing) did not detect a true regression; "
            "check judge and assistant setup.",
            code=2,
        )

    console.print("[bold]DocGuard AI One-Shot Local Demo[/bold]")
    console.print(
        "\n[bold cyan]Scenario 1: Legitimate Documentation Evolution (v1 -> v2)[/bold cyan]"
    )
    _render_diff_report(console, evolution_diff)

    console.print(
        "\n[bold cyan]Scenario 2: True Regression Detection "
        "(v2 clean vs v2 stale_pricing)[/bold cyan]"
    )
    _render_diff_report(console, regression_diff)

    if custom_report is not None:
        console.print(
            f"\n[bold cyan]Scenario 3: Custom Target Probe "
            f"(docs={escape_markup(docs_version)}, fault={escape_markup(fault_mode)}, "
            f"generator={escape_markup(generator_mode)})[/bold cyan]"
        )
        _render_run_report(console, custom_report)

    sys.stdout.flush()


@app.command("ui")
def ui_cmd(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host for the local Health Pulse UI server."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Bind port for the local Health Pulse UI server."),
    ] = 8765,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", "-b", help="Optional baseline RunReport JSON to preload."),
    ] = None,
    candidate: Annotated[
        Path | None,
        typer.Option("--candidate", "-c", help="Optional candidate RunReport JSON to preload."),
    ] = None,
    reports_dir: Annotated[
        Path | None,
        typer.Option(
            "--reports-dir",
            help="Optional directory of RunReport JSON files to load into trend history.",
        ),
    ] = None,
    store_dir: Annotated[
        Path | None,
        typer.Option(
            "--store-dir",
            help="Optional directory to persist UI-triggered runs across restarts.",
        ),
    ] = None,
    persist: Annotated[
        bool,
        typer.Option(
            "--persist/--no-persist",
            help="Auto-persist UI runs in .docguard/runs/ (shorthand for --store-dir).",
        ),
    ] = False,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold",
            help="Score drop threshold for true regression detection (0.0-1.0).",
        ),
    ] = 0.15,
    demo: Annotated[
        bool,
        typer.Option(
            "--demo/--no-demo",
            help="Preload built-in offline CloudPulse v1/v2 demo runs when no reports are given.",
        ),
    ] = True,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Automatically open the UI URL in a browser."),
    ] = False,
) -> None:
    """Launch the local Health Pulse analytics UI (Plain View + Expert Diagnostics)."""
    if not host.strip():
        _fail("--host must not be empty", code=2)
    if not (1 <= port <= 65535):
        _fail(f"Invalid --port {port}; expected 1..65535", code=2)
    if isinstance(threshold, bool) or not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        _fail("threshold must be a finite number between 0.0 and 1.0", code=2)

    loaded_runs: list[tuple[str, RunReport]] = []
    if reports_dir is not None:
        if not reports_dir.exists() or not reports_dir.is_dir():
            _fail(f"Reports directory not found: {reports_dir}", code=2)
        dir_reports: list[tuple[str, RunReport]] = []
        for path in sorted(reports_dir.glob("*.json")):
            try:
                rep = RunReport.model_validate_json(path.read_text(encoding="utf-8"))
                dir_reports.append((path.stem, rep))
            except (OSError, UnicodeDecodeError, ValidationError):
                continue
        dir_reports.sort(key=lambda item: item[1].timestamp)
        loaded_runs.extend(dir_reports)

    base_report = _load_run_report(baseline, "Baseline") if baseline is not None else None
    cand_report = _load_run_report(candidate, "Candidate") if candidate is not None else None

    if base_report is None and cand_report is None and len(loaded_runs) >= 2:
        base_report = loaded_runs[-2][1]
        cand_report = loaded_runs[-1][1]

    resolved_store_dir = (
        store_dir if store_dir is not None else (Path(".docguard/runs") if persist else None)
    )
    should_preload_demo = demo and not loaded_runs and base_report is None and cand_report is None

    ui_app = create_ui_app(
        baseline=base_report,
        candidate=cand_report,
        initial_runs=loaded_runs,
        preload_demo=should_preload_demo,
        threshold=threshold,
        store_dir=resolved_store_dir,
    )

    url = f"http://{host}:{port}"
    console = _stdout_console()
    mode_note = (
        "preloaded CloudPulse demo runs"
        if should_preload_demo
        else f"{len(ui_app.state.ui_state.list_runs())} loaded run(s)"
    )
    console.print(
        f"[bold green]DocGuard Health Pulse UI[/bold green] listening at {escape_markup(url)} "
        f"({escape_markup(mode_note)})"
    )
    sys.stdout.flush()

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    config = uvicorn.Config(ui_app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.run()


if __name__ == "__main__":  # pragma: no cover
    app()
