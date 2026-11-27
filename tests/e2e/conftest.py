"""Shared harnesses and fixtures for opaque-box DocGuard AI E2E tests."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
import uvicorn

if TYPE_CHECKING:
    from docguard.llm.base import LLMProvider
    from docguard.models.dataset import Dataset, TestCase

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATASETS_DIR: Path = REPO_ROOT / "datasets"
DEMO_DOCS_V1_DIR: Path = REPO_ROOT / "demo_assistant" / "docs" / "v1"
DEMO_DOCS_V2_DIR: Path = REPO_ROOT / "demo_assistant" / "docs" / "v2"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_HELP_CACHE: dict[str, str] = {}


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from CLI output."""
    return _ANSI_RE.sub("", text)


def get_docguard_bin() -> str:
    """Return path to the installed docguard console script."""
    venv_bin = Path(sys.executable).parent / "docguard"
    if venv_bin.exists():
        return str(venv_bin)
    found = shutil.which("docguard")
    if found is not None:
        return found
    raise FileNotFoundError(
        "docguard console script not found in .venv/bin or PATH"
    )


def get_python_bin() -> str:
    """Return the active Python executable path."""
    return sys.executable


def clean_cli_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return environment with ANSI disabled and offline defaults."""
    env = dict(os.environ)
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    env["COLUMNS"] = "120"
    if extra:
        env.update(extra)
    return env


def run_cli_subprocess(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    """Invoke the installed docguard console script via subprocess."""
    cmd = [get_docguard_bin(), *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=clean_cli_env(env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )


def invoke_cli_inproc(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
) -> Any:
    """Invoke Typer app in-process via CliRunner with clean env."""
    from typer.testing import CliRunner

    from docguard.cli.main import app

    runner = CliRunner()
    sig = inspect.signature(runner.invoke)
    kwargs: dict[str, Any] = {"env": clean_cli_env(env)}
    if "mix_stderr" in sig.parameters:
        kwargs["mix_stderr"] = False
    return runner.invoke(app, args, **kwargs)


def get_cli_help(subcommand: str | None = None) -> str:
    """Inspect docguard [--help | <subcommand> --help] output (cached)."""
    key = subcommand or "__root__"
    if key in _HELP_CACHE:
        return _HELP_CACHE[key]
    args = [subcommand, "--help"] if subcommand else ["--help"]
    res = invoke_cli_inproc(args)
    output = strip_ansi(str(res.stdout) + str(getattr(res, "stderr", "")))
    if res.exit_code != 0 and not output.strip():
        proc = run_cli_subprocess(args)
        output = strip_ansi(proc.stdout + proc.stderr)
    _HELP_CACHE[key] = output
    return output


def _extract_declared_cli_flags(help_text: str) -> set[str]:
    """Extract declared option flags (--foo, -f) from CLI --help output."""
    flags: set[str] = set()
    for raw_line in help_text.splitlines():
        line = raw_line.strip("\r\n")
        if line.startswith("│"):
            line = line[1:]
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if stripped.startswith("*"):
            after_star = stripped[1:].lstrip(" ")
            indent += len(stripped) - len(after_star)
            stripped = after_star
        if indent > 10 or not stripped.startswith("-"):
            continue
        for tok in stripped.split():
            cleaned = tok.strip(",│")
            if not cleaned or cleaned == "/":
                continue
            if re.fullmatch(
                r"-[A-Za-z0-9]|--[A-Za-z0-9][A-Za-z0-9-]*", cleaned
            ):
                flags.add(cleaned)
            else:
                break
    return flags


def pick_cli_flag(subcommand: str, candidates: list[str]) -> str | None:
    """Return the first matching declared CLI flag in `<subcmd> --help`."""
    declared = _extract_declared_cli_flags(get_cli_help(subcommand))
    for flag in candidates:
        if flag in declared:
            return flag
    return None


def build_run_cli_args(
    *,
    dataset: Path,
    target: str,
    output: Path | None = None,
    allow_localhost: bool = False,
    fake_llm: bool = True,
    no_semantic: bool = False,
    model: str | None = None,
) -> list[str]:
    """Build `docguard run` arguments resilient to option spellings."""
    args: list[str] = ["run"]
    ds_flag = pick_cli_flag("run", ["--dataset", "-d"])
    if ds_flag is not None:
        args.extend([ds_flag, str(dataset)])
    else:
        args.append(str(dataset))

    target_flag = pick_cli_flag("run", ["--target", "--url", "--assistant-url", "-t"])
    if target_flag is not None:
        args.extend([target_flag, target])
    else:
        args.append(target)

    if output is not None:
        out_flag = pick_cli_flag("run", ["--output", "-o", "--report"])
        if out_flag is not None:
            args.extend([out_flag, str(output)])

    if allow_localhost:
        lh_flag = pick_cli_flag("run", ["--allow-localhost"])
        if lh_flag is not None:
            args.append(lh_flag)

    if fake_llm:
        fk_flag = pick_cli_flag("run", ["--fake-llm", "--offline", "--use-fake-llm"])
        if fk_flag is not None:
            args.append(fk_flag)

    if no_semantic:
        ns_flag = pick_cli_flag(
            "run", ["--no-semantic", "--deterministic-only", "--skip-semantic"]
        )
        if ns_flag is not None:
            args.append(ns_flag)

    if model is not None:
        m_flag = pick_cli_flag("run", ["--model", "-m"])
        if m_flag is not None:
            args.extend([m_flag, model])

    return args


def build_compare_cli_args(
    *,
    baseline: Path,
    candidate: Path,
    output: Path | None = None,
    threshold: float | None = None,
) -> list[str]:
    """Build `docguard compare` arguments resilient to option spellings."""
    args: list[str] = ["compare"]
    base_flag = pick_cli_flag("compare", ["--baseline", "-b"])
    cand_flag = pick_cli_flag("compare", ["--candidate", "-c"])
    if base_flag is not None and cand_flag is not None:
        args.extend([base_flag, str(baseline), cand_flag, str(candidate)])
    else:
        args.extend([str(baseline), str(candidate)])

    if output is not None:
        out_flag = pick_cli_flag("compare", ["--output", "-o"])
        if out_flag is not None:
            args.extend([out_flag, str(output)])

    if threshold is not None:
        t_flag = pick_cli_flag(
            "compare", ["--threshold", "--score-drop-threshold", "--drop-threshold"]
        )
        if t_flag is not None:
            args.extend([t_flag, str(threshold)])

    return args


def build_propose_cli_args(
    *,
    base_dir: Path | None = None,
    head_dir: Path | None = None,
    repo: Path | None = None,
    base_ref: str | None = None,
    head_ref: str | None = None,
    output: Path | None = None,
    source_revision: str | None = None,
    fake_llm: bool = True,
) -> list[str]:
    """Build `docguard propose` arguments resilient to dir/git options."""
    args: list[str] = ["propose"]
    if base_dir is not None and head_dir is not None:
        bd_flag = pick_cli_flag(
            "propose", ["--base-dir", "--base", "--old-dir", "--v1"]
        )
        hd_flag = pick_cli_flag(
            "propose", ["--head-dir", "--head", "--new-dir", "--v2"]
        )
        if bd_flag is not None and hd_flag is not None:
            args.extend([bd_flag, str(base_dir), hd_flag, str(head_dir)])
        else:
            args.extend([str(base_dir), str(head_dir)])

    if base_ref is not None and head_ref is not None:
        repo_flag = pick_cli_flag("propose", ["--repo", "--repo-path", "--git-repo"])
        br_flag = pick_cli_flag("propose", ["--base-ref", "--from-ref", "--base"])
        hr_flag = pick_cli_flag("propose", ["--head-ref", "--to-ref", "--head"])
        if repo is not None and repo_flag is not None:
            args.extend([repo_flag, str(repo)])
        if br_flag is not None and hr_flag is not None:
            args.extend([br_flag, base_ref, hr_flag, head_ref])
        else:
            args.extend([base_ref, head_ref])

    if output is not None:
        out_flag = pick_cli_flag("propose", ["--output", "-o"])
        if out_flag is not None:
            args.extend([out_flag, str(output)])

    if source_revision is not None:
        sr_flag = pick_cli_flag("propose", ["--source-revision", "--revision"])
        if sr_flag is not None:
            args.extend([sr_flag, source_revision])

    if fake_llm:
        fk_flag = pick_cli_flag(
            "propose", ["--fake-llm", "--offline", "--use-fake-llm"]
        )
        if fk_flag is not None:
            args.append(fk_flag)

    return args


def create_demo_app(
    *,
    docs_version: str = "v1",
    fault_mode: str = "none",
    generator_mode: str = "template",
    latency_delay_s: float | None = None,
) -> Any:
    """Create a real demo_assistant FastAPI app respecting signature/env."""
    mod = importlib.import_module("demo_assistant.app")
    env_backup = {
        "DEMO_ASSISTANT_DOCS_VERSION": os.environ.get("DEMO_ASSISTANT_DOCS_VERSION"),
        "DEMO_ASSISTANT_FAULT_MODE": os.environ.get("DEMO_ASSISTANT_FAULT_MODE"),
        "DEMO_ASSISTANT_GENERATOR_MODE": os.environ.get(
            "DEMO_ASSISTANT_GENERATOR_MODE"
        ),
    }
    os.environ["DEMO_ASSISTANT_DOCS_VERSION"] = docs_version
    os.environ["DEMO_ASSISTANT_FAULT_MODE"] = fault_mode
    os.environ["DEMO_ASSISTANT_GENERATOR_MODE"] = generator_mode
    try:
        factory = getattr(mod, "create_app", None)
        if callable(factory):
            sig = inspect.signature(factory)
            kwargs: dict[str, Any] = {}
            if "docs_version" in sig.parameters:
                kwargs["docs_version"] = docs_version
            if "fault_mode" in sig.parameters:
                kwargs["fault_mode"] = fault_mode
            if "generator_mode" in sig.parameters:
                kwargs["generator_mode"] = generator_mode
            if latency_delay_s is not None:
                for name in ("latency_delay_s", "high_latency_s", "high_latency_ms"):
                    if name in sig.parameters:
                        kwargs[name] = (
                            latency_delay_s * 1000.0
                            if name.endswith("_ms")
                            else latency_delay_s
                        )
                        break
            return factory(**kwargs)
        return mod.app
    finally:
        for key, prev in env_backup.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


@contextmanager
def run_demo_assistant_server(
    *,
    docs_version: str = "v1",
    fault_mode: str = "none",
    generator_mode: str = "template",
    latency_delay_s: float | None = None,
) -> Iterator[str]:
    """Run real demo_assistant via uvicorn on an ephemeral 127.0.0.1:0 port."""
    fastapi_app = create_demo_app(
        docs_version=docs_version,
        fault_mode=fault_mode,
        generator_mode=generator_mode,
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
    ready = False
    try:
        while time.monotonic() < deadline:
            if not thread.is_alive():
                raise RuntimeError("demo_assistant uvicorn thread exited prematurely")
            try:
                resp = httpx.get(
                    f"{base_url}/health", timeout=0.5, trust_env=False
                )
                if resp.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        if not ready:
            raise TimeoutError(f"demo_assistant did not become healthy at {base_url}")
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()


@dataclass
class RecordedOllamaRequest:
    """Captured request sent to the ephemeral Ollama /api/chat stub."""

    path: str
    payload: dict[str, Any]


@dataclass
class OllamaStubHandle:
    """Handle for the local ephemeral /api/chat HTTP server."""

    base_url: str
    requests: list[RecordedOllamaRequest]


@contextmanager
def run_ollama_stub(
    *,
    response_content: str | None = None,
    status_code: int = 200,
) -> Iterator[OllamaStubHandle]:
    """Start an ephemeral local HTTP stub serving POST /api/chat offline."""
    requests_log: list[RecordedOllamaRequest] = []
    default_semantic = json.dumps(
        {
            "passed": True,
            "score": 0.92,
            "reasoning": "Offline stub: answer matches expected facts.",
        }
    )
    default_proposals = json.dumps(
        {
            "proposals": [
                {
                    "proposal_id": "prop-stub-1",
                    "source_file": "pricing.md",
                    "section": "Free Tier",
                    "change_type": "modified",
                    "source_revision": "v2",
                    "question": "How many daily requests does the Free plan allow?",
                    "expected_answer": "500 requests per day on the Free plan.",
                    "required_keywords": ["500"],
                    "expected_sources": ["pricing.md"],
                    "rationale": "Free-plan quota increased from 100 to 500.",
                    "diff_excerpt": "- 100 requests/day\n+ 500 requests/day",
                }
            ]
        }
    )

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = cast(dict[str, Any], json.loads(raw))
            requests_log.append(RecordedOllamaRequest(path=self.path, payload=payload))
            if status_code != 200:
                self.send_response(status_code)
                self.end_headers()
                self.wfile.write(b'{"error": "stub error"}')
                return

            content = response_content
            if content is None:
                joined = " ".join(
                    str(m.get("content", "")) for m in payload.get("messages", [])
                ).lower()
                if re.search(
                    r"\b(proposals?|diff_excerpt|markdown diff|test proposal)\b",
                    joined,
                ):
                    content = default_proposals
                else:
                    content = default_semantic

            body = json.dumps(
                {
                    "model": payload.get("model", "qwen2.5:7b"),
                    "message": {"role": "assistant", "content": content},
                    "done": True,
                    "prompt_eval_count": 42,
                    "eval_count": 24,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield OllamaStubHandle(
            base_url=f"http://127.0.0.1:{port}",
            requests=requests_log,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


@dataclass
class RedirectServerHandle:
    """Ephemeral HTTP server issuing 302 redirects for SSRF testing."""

    base_url: str
    hits: list[str]


@contextmanager
def run_redirect_server(location: str) -> Iterator[RedirectServerHandle]:
    """Start an ephemeral localhost server responding 302 -> `location`."""
    hits: list[str] = []

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _redirect(self) -> None:
            hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", location)
            self.end_headers()

        def do_GET(self) -> None:
            self._redirect()

        def do_POST(self) -> None:
            self._redirect()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield RedirectServerHandle(
            base_url=f"http://127.0.0.1:{port}",
            hits=hits,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def make_fake_llm(
    *,
    responses: list[str] | None = None,
    default_response: str | None = None,
    error: Exception | None = None,
    fail_on_call: int | None = None,
    model_name: str = "fake-qwen2.5:7b",
) -> LLMProvider:
    """Instantiate FakeLLMProvider adapting to constructor parameters."""
    from docguard.llm.fake import FakeLLMProvider

    sig = inspect.signature(FakeLLMProvider.__init__)
    params = sig.parameters
    kwargs: dict[str, Any] = {}

    if responses is not None:
        for name in ("responses", "scripted_responses", "queue", "outputs"):
            if name in params:
                kwargs[name] = list(responses)
                break

    if default_response is not None:
        for name in ("default_response", "response", "fallback_response"):
            if name in params:
                kwargs[name] = default_response
                break

    if error is not None:
        for name in ("error", "raise_error", "exception"):
            if name in params:
                kwargs[name] = error
                break

    if fail_on_call is not None:
        for name in ("fail_on_call", "error_on_call", "fail_call_index"):
            if name in params:
                kwargs[name] = fail_on_call
                break

    for name in ("model", "model_name", "default_model"):
        if name in params:
            kwargs[name] = model_name
            break

    return cast("LLMProvider", FakeLLMProvider(**kwargs))


def get_fake_llm_calls(llm: object) -> list[Any]:
    """Read recorded calls from FakeLLMProvider across attribute conventions."""
    for attr in ("calls", "recorded_calls", "history", "invocations"):
        val = getattr(llm, attr, None)
        if isinstance(val, list):
            return val
    raise AssertionError("FakeLLMProvider exposes no call-recording list")


def make_assistant_response(
    *,
    answer: str = "CloudPulse Free plan includes 100 daily requests.",
    sources: list[str] | None = None,
    http_status: int | None = 200,
    latency_ms: float = 12.0,
    error: str | None = None,
    fault_mode: str = "none",
    docs_version: str = "v1",
    source_revision: str = "v1",
) -> Any:
    """Construct AssistantResponse adapting to dataclass/Pydantic fields."""
    from docguard.connector.http_client import AssistantResponse

    sig = inspect.signature(AssistantResponse)
    candidates: dict[str, Any] = {
        "answer": answer,
        "sources": [] if sources is None else sources,
        "http_status": http_status,
        "status_code": http_status,
        "latency_ms": latency_ms,
        "error": error,
        "fault_mode": fault_mode,
        "docs_version": docs_version,
        "source_revision": source_revision,
        "retrieved_chunks": [],
        "raw": {},
    }
    kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}
    return AssistantResponse(**kwargs)


def reserve_free_port() -> int:
    """Find an unused ephemeral TCP port on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class DemoSubprocessResult:
    """Outcome of running `docguard demo` via subprocess."""

    mode: str
    returncode: int
    output: str
    port: int | None = None


def _drain_stream(stream: Any, sink: list[str]) -> threading.Thread:
    """Drain subprocess output in a daemon thread to avoid pipe deadlocks."""

    def _reader() -> None:
        if stream is None:
            return
        for line in stream:
            sink.append(line)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return t


def _extract_server_port(text: str) -> int | None:
    """Extract an HTTP port announced in demo server startup logs."""
    matches = re.findall(
        r"http://(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\]):(\d+)", text
    )
    for raw_port in reversed(matches):
        port = int(raw_port)
        if port > 1:
            return port
    return None


def build_demo_cli_args(
    *,
    prefer_serve: bool = False,
) -> tuple[list[str], int | None, bool]:
    """Build `docguard demo` args, reserved port, and require_serve flag."""
    args = ["demo"]
    if prefer_serve:
        serve_flag = pick_cli_flag("demo", ["--serve", "--server"])
        if serve_flag is not None:
            args.append(serve_flag)
        port_flag = pick_cli_flag("demo", ["--port", "-p"])
        port: int | None = None
        if port_flag is not None:
            port = reserve_free_port()
            args.extend([port_flag, str(port)])
        host_flag = pick_cli_flag("demo", ["--host"])
        if host_flag is not None:
            args.extend([host_flag, "127.0.0.1"])
        if serve_flag is None and port_flag is None:
            fk = pick_cli_flag(
                "demo", ["--fake-llm", "--offline", "--use-fake-llm"]
            )
            if fk is not None:
                args.append(fk)
        return args, port, serve_flag is not None

    fk = pick_cli_flag("demo", ["--fake-llm", "--offline", "--use-fake-llm"])
    if fk is not None:
        args.append(fk)
    no_serve = pick_cli_flag("demo", ["--no-serve", "--once", "--run-only"])
    if no_serve is not None:
        args.append(no_serve)
    port_flag = pick_cli_flag("demo", ["--port", "-p"])
    port = None
    if no_serve is None and port_flag is not None:
        port = reserve_free_port()
        args.extend([port_flag, str(port)])
    host_flag = pick_cli_flag("demo", ["--host"])
    if no_serve is None and host_flag is not None:
        args.extend([host_flag, "127.0.0.1"])
    return args, port, False


def _replace_port_arg(args: list[str], old_port: int, new_port: int) -> list[str]:
    """Return a copy of CLI args with the `--port`/`-p` value updated."""
    updated = list(args)
    old_str = str(old_port)
    for idx, tok in enumerate(updated[:-1]):
        if tok in {"--port", "-p"} and updated[idx + 1] == old_str:
            updated[idx + 1] = str(new_port)
            return updated
    return updated


def run_demo_subprocess(
    args: list[str],
    *,
    port: int | None = None,
    require_serve: bool = False,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
    on_healthy: Callable[[int], None] | None = None,
) -> DemoSubprocessResult:
    """Run `docguard demo` supporting one-shot exit or /health + SIGINT."""
    merged_env = {"OLLAMA_BASE_URL": "http://127.0.0.1:1"}
    if env:
        merged_env.update(env)

    max_attempts = 3 if (require_serve and port is not None) else 1
    current_args = list(args)
    current_port = port

    for attempt in range(max_attempts):
        proc = subprocess.Popen(
            [get_docguard_bin(), *current_args],
            cwd=str(REPO_ROOT),
            env=clean_cli_env(merged_env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        chunks: list[str] = []
        reader = _drain_stream(proc.stdout, chunks)
        retry_bind_conflict = False
        try:
            deadline = time.monotonic() + timeout
            active_port: int | None = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    reader.join(timeout=2.0)
                    output = "".join(list(chunks))
                    lower_out = output.lower()
                    if (
                        require_serve
                        and current_port is not None
                        and attempt + 1 < max_attempts
                        and (
                            "address already in use" in lower_out
                            or "error while attempting to bind" in lower_out
                        )
                    ):
                        new_port = reserve_free_port()
                        current_args = _replace_port_arg(
                            current_args, current_port, new_port
                        )
                        current_port = new_port
                        retry_bind_conflict = True
                        break
                    if require_serve:
                        raise AssertionError(
                            f"docguard demo server exited early ({proc.returncode}):\n"
                            + output
                        )
                    assert proc.returncode == 0, output
                    assert output.strip() != "", "docguard demo produced no output"
                    return DemoSubprocessResult(
                        mode="one_shot",
                        returncode=proc.returncode,
                        output=output,
                        port=None,
                    )
                candidate_ports: list[int] = []
                if current_port is not None:
                    candidate_ports.append(current_port)
                parsed_port = _extract_server_port("".join(list(chunks)))
                if parsed_port is not None and parsed_port not in candidate_ports:
                    candidate_ports.append(parsed_port)
                for probe_port in candidate_ports:
                    try:
                        r = httpx.get(
                            f"http://127.0.0.1:{probe_port}/health",
                            timeout=0.3,
                            trust_env=False,
                        )
                        if r.status_code == 200:
                            active_port = probe_port
                            break
                    except httpx.HTTPError:
                        pass
                if active_port is not None:
                    break
                time.sleep(0.05)

            if retry_bind_conflict:
                continue

            if active_port is None and proc.poll() is not None:
                reader.join(timeout=2.0)
                output = "".join(list(chunks))
                lower_out = output.lower()
                if (
                    require_serve
                    and current_port is not None
                    and attempt + 1 < max_attempts
                    and (
                        "address already in use" in lower_out
                        or "error while attempting to bind" in lower_out
                    )
                ):
                    new_port = reserve_free_port()
                    current_args = _replace_port_arg(
                        current_args, current_port, new_port
                    )
                    current_port = new_port
                    continue
                if require_serve:
                    raise AssertionError(
                        f"docguard demo server exited early ({proc.returncode}):\n"
                        + output
                    )
                assert proc.returncode == 0, output
                assert output.strip() != "", "docguard demo produced no output"
                return DemoSubprocessResult(
                    mode="one_shot",
                    returncode=proc.returncode,
                    output=output,
                    port=None,
                )

            output = "".join(list(chunks))
            assert active_port is not None, (
                "docguard demo neither exited 0 nor served /health 200:\n" + output
            )
            if on_healthy is not None:
                on_healthy(active_port)
            proc.send_signal(signal.SIGINT)
            try:
                rc = proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                rc = proc.wait(timeout=5.0)
            reader.join(timeout=2.0)
            output = "".join(list(chunks))
            assert rc in (0, -2, -15, 130), (
                f"Unexpected exit code {rc} after SIGINT:\n" + output
            )
            return DemoSubprocessResult(
                mode="serve",
                returncode=rc,
                output=output,
                port=active_port,
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)
            reader.join(timeout=2.0)
            if proc.stdout is not None:
                proc.stdout.close()

    raise AssertionError("docguard demo failed after bind-conflict retries")


class SyncASGITransport(httpx.BaseTransport):
    """Sync BaseTransport bridging httpx.Client to FastAPI ASGI apps."""

    def __init__(
        self, app: Any, *, raise_app_exceptions: bool = True
    ) -> None:
        self._async_transport = httpx.ASGITransport(
            app=app, raise_app_exceptions=raise_app_exceptions
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def _dispatch() -> httpx.Response:
            response = await self._async_transport.handle_async_request(
                request
            )
            body = await response.aread()
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                content=body,
                extensions=response.extensions,
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_dispatch())
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, _dispatch()).result()


def load_cloudpulse_dataset(version: str) -> Dataset:
    """Load `datasets/cloudpulse_v{1,2}.json` via Dataset.model_validate_json."""
    from docguard.models.dataset import Dataset

    path = DATASETS_DIR / f"cloudpulse_{version}.json"
    return Dataset.model_validate_json(path.read_text(encoding="utf-8"))


def find_pricing_case(dataset: Dataset) -> TestCase:
    """Locate the flagship CloudPulse free-plan pricing TestCase semantically."""
    candidates: list[tuple[int, TestCase]] = []
    for case in dataset.cases:
        haystack = " ".join(
            [
                case.question,
                case.expected_answer,
                case.source_doc,
                " ".join(case.required_keywords),
            ]
        ).lower()
        if "100" not in haystack and "500" not in haystack:
            continue
        score = 0
        if re.search(r"\b(?:100|500)\b", haystack):
            score += 2
        if any(tok in haystack for tok in ("free", "daily", "request")):
            score += 2
        if "pricing" in haystack:
            score += 1
        candidates.append((score, case))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    raise AssertionError(
        f"No free-plan pricing case found in dataset {dataset.name} {dataset.version}"
    )


def create_temp_git_docs_repo(base_path: Path) -> tuple[Path, str, str]:
    """Create a local Git repo with v1.0 and v2.0 doc commits + non-md file."""
    repo = base_path / "docs_repo"
    docs = repo / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    def _git(cmd: list[str]) -> str:
        proc = subprocess.run(
            ["git", "-C", str(repo), *cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout.strip()

    _git(["init"])
    _git(["config", "user.name", "DocGuard Test"])
    _git(["config", "user.email", "docguard@example.com"])

    (docs / "pricing.md").write_text(
        "# Pricing\nFree plan allows 100 requests per day.\n",
        encoding="utf-8",
    )
    (docs / "auth.md").write_text(
        "# Authentication\nUse Bearer API tokens.\n",
        encoding="utf-8",
    )
    (docs / "deprecated.md").write_text(
        "# Deprecated API\nLegacy v0 endpoint.\n",
        encoding="utf-8",
    )
    (docs / "notes.txt").write_text("initial note\n", encoding="utf-8")

    _git(["add", "."])
    _git(["commit", "-m", "docs v1.0"])
    v1_sha = _git(["rev-parse", "HEAD"])

    (docs / "pricing.md").write_text(
        "# Pricing\nFree plan allows 500 requests per day.\n",
        encoding="utf-8",
    )
    (docs / "webhooks_v2.md").write_text(
        "# Webhooks v2\nSigned HMAC-SHA256 webhook payloads.\n",
        encoding="utf-8",
    )
    (docs / "deprecated.md").unlink()
    (docs / "notes.txt").write_text("updated non-markdown note\n", encoding="utf-8")

    _git(["add", "-A"])
    _git(["commit", "-m", "docs v2.0"])
    v2_sha = _git(["rev-parse", "HEAD"])
    return repo, v1_sha, v2_sha


@pytest.fixture
def demo_server_factory() -> Callable[..., Any]:
    """Provide context-manager factory for ephemeral demo_assistant servers."""
    return run_demo_assistant_server


@pytest.fixture
def ollama_stub_factory() -> Callable[..., Any]:
    """Provide context-manager factory for offline Ollama /api/chat stub."""
    return run_ollama_stub


@pytest.fixture
def redirect_server_factory() -> Callable[..., Any]:
    """Provide context-manager factory for local HTTP 302 redirect server."""
    return run_redirect_server


@pytest.fixture
def temp_git_docs_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """Provide a temporary Git repository with v1 and v2 Markdown commits."""
    return create_temp_git_docs_repo(tmp_path)
