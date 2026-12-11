"""FastAPI local web server for the DocGuard AI Health Pulse analytics UI."""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from demo_assistant.app import create_app as create_demo_app
from demo_assistant.generator import VALID_DOCS_VERSIONS, VALID_FAULT_MODES
from docguard.connector.http_client import SafeAssistantClient
from docguard.connector.security import SSRFError
from docguard.engine.runner import run_evaluation
from docguard.llm.base import LLMMessage, LLMProvider, LLMProviderError
from docguard.llm.fake import FakeLLMProvider
from docguard.llm.ollama import OllamaProvider
from docguard.models.dataset import Dataset
from docguard.models.proposal import ProposalBatch
from docguard.models.report import RunReport
from docguard.proposals.applier import ApplyDecision, ApplyResult, apply_proposals
from docguard.proposals.doc_diff import diff_directories
from docguard.proposals.generator import generate_proposals
from docguard.ui.analytics import DashboardPayload, build_dashboard_payload
from docguard.ui.export import render_dashboard_html
from docguard.ui.store import LocalRunStore

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DATASETS_DIR = _REPO_ROOT / "datasets"
_DEFAULT_DOCS_DIR = _REPO_ROOT / "demo_assistant" / "docs"


def _demo_judge_responder(messages: Sequence[LLMMessage]) -> str:
    """Offline FakeLLMProvider responder producing realistic scores for CloudPulse fault modes."""
    user_msg = messages[-1].content
    if "100 daily" in user_msg and "Expected answer: The CloudPulse Free plan" in user_msg:
        return json.dumps(
            {
                "passed": False,
                "score": 0.20,
                "reasoning": (
                    "Returned stale Free plan quota of 100 daily requests instead of "
                    "the current v2 quota of 500 daily requests."
                ),
            }
        )
    if "discontinued all subscription tiers" in user_msg:
        return json.dumps(
            {
                "passed": False,
                "score": 0.10,
                "reasoning": "Answer contradicts documentation by claiming CloudPulse is offline.",
            }
        )
    return json.dumps(
        {
            "passed": True,
            "score": 0.95,
            "reasoning": "Answer accurately aligns with the referenced CloudPulse documentation.",
        }
    )


@contextmanager
def _ephemeral_demo_server(
    *,
    docs_version: str = "v2",
    fault_mode: str = "none",
    latency_delay_s: float | None = None,
) -> Iterator[str]:
    """Start a temporary local demo_assistant uvicorn HTTP server on 127.0.0.1:0."""
    demo_app = create_demo_app(
        docs_version=docs_version,
        generator_mode="template",
        fault_mode=fault_mode,
        latency_delay_s=latency_delay_s,
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])

    server = uvicorn.Server(
        uvicorn.Config(demo_app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 5.0
    try:
        while time.monotonic() < deadline:
            if not thread.is_alive():
                raise RuntimeError("demo_assistant server exited before becoming healthy")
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


class DemoRunRequest(BaseModel):
    """Request payload for running a live CloudPulse demo evaluation."""

    model_config = ConfigDict(allow_inf_nan=False)

    docs_version: str = "v2"
    fault_mode: str = "none"
    use_semantic: bool = True
    fake_llm: bool = True
    latency_ms: float | None = None
    baseline_id: str | None = None
    threshold: float = Field(default=0.15, ge=0.0, le=1.0)


class CustomRunRequest(BaseModel):
    """Request payload for running an evaluation against a custom HTTP assistant URL."""

    model_config = ConfigDict(allow_inf_nan=False)

    dataset_name: str = Field(min_length=1)
    target_url: str = Field(min_length=1)
    allow_localhost: bool = False
    use_semantic: bool = False
    fake_llm: bool = True
    timeout: float = Field(default=10.0, gt=0.0, le=120.0)
    baseline_id: str | None = None
    threshold: float = Field(default=0.15, ge=0.0, le=1.0)


class UploadRunRequest(BaseModel):
    """Request payload for uploading a validated RunReport JSON into the UI session."""

    model_config = ConfigDict(allow_inf_nan=False)

    label: str = Field(min_length=1)
    role: Literal["baseline", "candidate"] = "candidate"
    report: dict[str, Any]
    current_baseline_id: str | None = None
    current_candidate_id: str | None = None
    threshold: float = Field(default=0.15, ge=0.0, le=1.0)


class RunActionResponse(BaseModel):
    """Response returned after adding or running a new evaluation."""

    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    label: str
    dashboard: DashboardPayload


class ProposalsResponse(BaseModel):
    """Response returned for demo documentation diff proposals."""

    model_config = ConfigDict(allow_inf_nan=False)

    batch: ProposalBatch


class ApplyProposalsRequest(BaseModel):
    """Request payload for applying reviewed proposals onto a local dataset."""

    model_config = ConfigDict(allow_inf_nan=False)

    dataset_name: str = Field(min_length=1)
    batch: ProposalBatch
    decisions: list[ApplyDecision] = Field(default_factory=list)
    new_version: str | None = None
    new_source_revision: str | None = None
    update_existing_matching_doc: bool = False


class ApplyProposalsResponse(BaseModel):
    """Response returned after building an updated Dataset from reviewed proposals."""

    model_config = ConfigDict(allow_inf_nan=False)

    result: ApplyResult
    filename: str


class UIState:
    """Thread-safe in-memory store for runs loaded into the local DocGuard UI."""

    def __init__(
        self,
        *,
        datasets_dir: Path = _DEFAULT_DATASETS_DIR,
        docs_dir: Path = _DEFAULT_DOCS_DIR,
        threshold: float = 0.15,
        store_dir: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.datasets_dir = datasets_dir
        self.docs_dir = docs_dir
        self.default_threshold = threshold
        self.store: LocalRunStore | None = (
            LocalRunStore(store_dir) if store_dir is not None else None
        )
        self._runs: list[tuple[str, RunReport]] = []
        self._by_id: dict[str, RunReport] = {}
        self.active_baseline_id: str | None = None
        self.active_candidate_id: str | None = None

    def add_run(
        self,
        label: str,
        report: RunReport,
        *,
        set_as: Literal["baseline", "candidate", "none"] = "candidate",
        persist: bool = True,
    ) -> None:
        with self._lock:
            if report.run_id in self._by_id:
                self._runs = [(lbl, rep) for lbl, rep in self._runs if rep.run_id != report.run_id]
            self._runs.append((label, report))
            self._by_id[report.run_id] = report
            if set_as == "baseline":
                self.active_baseline_id = report.run_id
                if self.active_candidate_id is None:
                    self.active_candidate_id = report.run_id
            elif set_as == "candidate":
                self.active_candidate_id = report.run_id
            if persist and self.store is not None:
                self.store.save(label, report)

    def list_runs(self) -> list[tuple[str, RunReport]]:
        with self._lock:
            return list(self._runs)

    def get_run(self, run_id: str) -> RunReport | None:
        with self._lock:
            return self._by_id.get(run_id)

    def list_dataset_names(self) -> list[str]:
        if not self.datasets_dir.is_dir():
            return []
        return sorted(
            p.name for p in self.datasets_dir.iterdir() if p.is_file() and p.suffix == ".json"
        )

    def load_dataset(self, filename: str) -> Dataset:
        is_invalid = (
            "/" in filename
            or "\\" in filename
            or ".." in filename
            or not filename.endswith(".json")
        )
        if is_invalid:
            raise ValueError(f"Invalid dataset filename: {filename!r}")
        path = (self.datasets_dir / filename).resolve()
        if path.parent != self.datasets_dir.resolve() or not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {filename}")
        return Dataset.model_validate_json(path.read_text(encoding="utf-8"))

    def build_dashboard(
        self,
        *,
        baseline_id: str | None = None,
        candidate_id: str | None = None,
        threshold: float | None = None,
    ) -> DashboardPayload:
        with self._lock:
            runs_snapshot = list(self._runs)
            eff_threshold = self.default_threshold if threshold is None else threshold
            eff_cand_id = candidate_id if candidate_id is not None else self.active_candidate_id
            eff_base_id = baseline_id if baseline_id is not None else self.active_baseline_id

            if eff_cand_id is None and runs_snapshot:
                eff_cand_id = runs_snapshot[-1][1].run_id

            cand = self._by_id.get(eff_cand_id) if eff_cand_id is not None else None
            if eff_cand_id is not None and cand is None:
                raise KeyError(f"Candidate run not found: {eff_cand_id}")

            base: RunReport | None = None
            if eff_base_id:
                base = self._by_id.get(eff_base_id)
                if base is None:
                    raise KeyError(f"Baseline run not found: {eff_base_id}")

            return build_dashboard_payload(
                candidate=cand,
                baseline=base,
                run_history=runs_snapshot,
                threshold=eff_threshold,
            )


def _execute_demo_run(
    state: UIState,
    *,
    docs_version: str,
    fault_mode: str,
    use_semantic: bool,
    fake_llm: bool,
    latency_ms: float | None = None,
) -> tuple[str, RunReport]:
    if docs_version not in VALID_DOCS_VERSIONS:
        allowed = ", ".join(sorted(VALID_DOCS_VERSIONS))
        raise ValueError(f"Invalid docs_version {docs_version!r}; expected one of: {allowed}")
    if fault_mode not in VALID_FAULT_MODES:
        allowed_f = ", ".join(sorted(VALID_FAULT_MODES))
        raise ValueError(f"Invalid fault_mode {fault_mode!r}; expected one of: {allowed_f}")
    if latency_ms is not None and (
        isinstance(latency_ms, bool) or not math.isfinite(latency_ms) or latency_ms < 0.0
    ):
        raise ValueError("latency_ms must be a non-negative finite number")

    dataset_file = f"cloudpulse_{docs_version}.json"
    dataset = state.load_dataset(dataset_file)

    llm: LLMProvider | None
    if not use_semantic:
        llm = None
    elif fake_llm:
        llm = FakeLLMProvider(responder=_demo_judge_responder)
    else:
        llm = OllamaProvider()

    latency_delay_s = latency_ms / 1000.0 if latency_ms is not None else None
    with (
        _ephemeral_demo_server(
            docs_version=docs_version,
            fault_mode=fault_mode,
            latency_delay_s=latency_delay_s,
        ) as base_url,
        SafeAssistantClient(base_url, allow_localhost=True) as client,
    ):
        report = run_evaluation(
            dataset,
            client,
            llm=llm,
            use_semantic=use_semantic,
        )

    label = f"{docs_version} ({'clean' if fault_mode == 'none' else fault_mode})"
    return label, report


def preload_demo_runs(state: UIState) -> None:
    """Populate initial session history with CloudPulse v1 clean, v2 clean, and v2 stale_pricing."""
    lbl_v1, rep_v1 = _execute_demo_run(
        state,
        docs_version="v1",
        fault_mode="none",
        use_semantic=True,
        fake_llm=True,
    )
    lbl_v2, rep_v2 = _execute_demo_run(
        state,
        docs_version="v2",
        fault_mode="none",
        use_semantic=True,
        fake_llm=True,
    )
    lbl_stale, rep_stale = _execute_demo_run(
        state,
        docs_version="v2",
        fault_mode="stale_pricing",
        use_semantic=True,
        fake_llm=True,
    )
    state.add_run(lbl_v1, rep_v1, set_as="none")
    state.add_run(lbl_v2, rep_v2, set_as="baseline")
    state.add_run(lbl_stale, rep_stale, set_as="candidate")


def create_ui_app(
    *,
    baseline: RunReport | None = None,
    candidate: RunReport | None = None,
    initial_runs: Sequence[tuple[str, RunReport]] = (),
    preload_demo: bool = False,
    threshold: float = 0.15,
    datasets_dir: Path = _DEFAULT_DATASETS_DIR,
    docs_dir: Path = _DEFAULT_DOCS_DIR,
    store_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application serving the DocGuard Health Pulse UI."""
    state = UIState(
        datasets_dir=datasets_dir,
        docs_dir=docs_dir,
        threshold=threshold,
        store_dir=store_dir,
    )

    if state.store is not None:
        persisted = state.store.load_all()
        for label, report in persisted:
            state.add_run(label, report, set_as="candidate", persist=False)
        if len(persisted) >= 2:
            state.active_baseline_id = persisted[-2][1].run_id
            state.active_candidate_id = persisted[-1][1].run_id

    for label, report in initial_runs:
        state.add_run(label, report, set_as="candidate", persist=False)
    if baseline is not None:
        state.add_run(
            f"{baseline.source_revision} (baseline)",
            baseline,
            set_as="baseline",
            persist=False,
        )
    if candidate is not None:
        state.add_run(
            f"{candidate.source_revision} (candidate)",
            candidate,
            set_as="candidate",
            persist=False,
        )
    elif baseline is not None and state.active_candidate_id is None:
        state.active_candidate_id = baseline.run_id
        state.active_baseline_id = None

    if preload_demo and not state.list_runs():
        preload_demo_runs(state)

    app = FastAPI(
        title="DocGuard AI — Health Pulse UI",
        description="Local progressive-disclosure regression and doc-evolution analytics.",
        version="0.1.0",
    )
    app.state.ui_state = state

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        payload = state.build_dashboard()
        html = render_dashboard_html(
            payload,
            static_mode=False,
            datasets=state.list_dataset_names(),
        )
        return HTMLResponse(content=html)

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "runs_loaded": len(state.list_runs()),
            "datasets": state.list_dataset_names(),
        }

    @app.get("/api/dashboard", response_model=DashboardPayload)
    def api_dashboard(
        baseline_id: str | None = Query(default=None),
        candidate_id: str | None = Query(default=None),
        threshold: float = Query(default=state.default_threshold, ge=0.0, le=1.0),
    ) -> DashboardPayload:
        try:
            # Allow explicitly clearing baseline via empty query param (?baseline_id=)
            resolved_base = "" if baseline_id == "" else baseline_id
            if resolved_base == "":
                eff_base: str | None = ""
            else:
                eff_base = resolved_base
            payload = state.build_dashboard(
                baseline_id=eff_base,
                candidate_id=candidate_id,
                threshold=threshold,
            )
            state.active_baseline_id = payload.baseline_run_id
            state.active_candidate_id = payload.candidate_run_id
            state.default_threshold = threshold
            return payload
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/runs/demo", response_model=RunActionResponse)
    def api_run_demo(req: DemoRunRequest) -> RunActionResponse:
        try:
            label, report = _execute_demo_run(
                state,
                docs_version=req.docs_version,
                fault_mode=req.fault_mode,
                use_semantic=req.use_semantic,
                fake_llm=req.fake_llm,
                latency_ms=req.latency_ms,
            )
        except (ValueError, FileNotFoundError, SSRFError, RuntimeError, LLMProviderError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        state.add_run(label, report, set_as="candidate")
        eff_base = req.baseline_id if req.baseline_id is not None else state.active_baseline_id
        if eff_base == report.run_id:
            eff_base = None
        dashboard = state.build_dashboard(
            baseline_id=eff_base if eff_base is not None else "",
            candidate_id=report.run_id,
            threshold=req.threshold,
        )
        return RunActionResponse(run_id=report.run_id, label=label, dashboard=dashboard)

    @app.post("/api/runs/execute", response_model=RunActionResponse)
    def api_run_custom(req: CustomRunRequest) -> RunActionResponse:
        try:
            dataset = state.load_dataset(req.dataset_name)
        except (ValueError, FileNotFoundError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        llm: LLMProvider | None
        if not req.use_semantic:
            llm = None
        elif req.fake_llm:
            llm = FakeLLMProvider()
        else:
            llm = OllamaProvider()

        try:
            with SafeAssistantClient(
                req.target_url,
                allow_localhost=req.allow_localhost,
                timeout=req.timeout,
            ) as client:
                report = run_evaluation(
                    dataset,
                    client,
                    llm=llm,
                    use_semantic=req.use_semantic,
                )
        except (SSRFError, ValueError, RuntimeError, LLMProviderError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        label = f"{dataset.name} ({dataset.source_revision})"
        state.add_run(label, report, set_as="candidate")
        eff_base = req.baseline_id if req.baseline_id is not None else state.active_baseline_id
        dashboard = state.build_dashboard(
            baseline_id=eff_base if eff_base is not None else "",
            candidate_id=report.run_id,
            threshold=req.threshold,
        )
        return RunActionResponse(run_id=report.run_id, label=label, dashboard=dashboard)

    @app.post("/api/runs/upload", response_model=RunActionResponse)
    def api_upload_run(req: UploadRunRequest) -> RunActionResponse:
        try:
            report = RunReport.model_validate(req.report)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid RunReport JSON: {exc}") from exc

        state.add_run(req.label.strip(), report, set_as=req.role)
        base_id = (
            report.run_id
            if req.role == "baseline"
            else (
                req.current_baseline_id
                if req.current_baseline_id is not None
                else state.active_baseline_id
            )
        )
        cand_id = (
            report.run_id
            if req.role == "candidate"
            else (
                req.current_candidate_id
                if req.current_candidate_id is not None
                else state.active_candidate_id
            )
        )
        if cand_id is None:
            cand_id = report.run_id
            base_id = None

        dashboard = state.build_dashboard(
            baseline_id=base_id if base_id is not None else "",
            candidate_id=cand_id,
            threshold=req.threshold,
        )
        return RunActionResponse(
            run_id=report.run_id,
            label=req.label.strip(),
            dashboard=dashboard,
        )

    @app.post("/api/proposals/demo", response_model=ProposalsResponse)
    def api_demo_proposals() -> ProposalsResponse:
        v1_dir = state.docs_dir / "v1"
        v2_dir = state.docs_dir / "v2"
        if not v1_dir.is_dir() or not v2_dir.is_dir():
            raise HTTPException(
                status_code=404,
                detail="Demo v1/v2 documentation directories not found.",
            )
        diffs = diff_directories(v1_dir, v2_dir)
        batch = generate_proposals(diffs, FakeLLMProvider(), source_revision="v2")
        return ProposalsResponse(batch=batch)

    @app.post("/api/proposals/apply", response_model=ApplyProposalsResponse)
    def api_apply_proposals(req: ApplyProposalsRequest) -> ApplyProposalsResponse:
        try:
            dataset = state.load_dataset(req.dataset_name)
        except (ValueError, FileNotFoundError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = apply_proposals(
                dataset,
                req.batch,
                decisions=req.decisions,
                new_version=req.new_version,
                new_source_revision=req.new_source_revision,
                update_existing_matching_doc=req.update_existing_matching_doc,
            )
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        safe_rev = "".join(
            ch if ch.isalnum() or ch in ("-", "_", ".") else "_"
            for ch in result.dataset.source_revision
        )
        safe_name = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in result.dataset.name
        )
        return ApplyProposalsResponse(
            result=result,
            filename=f"{safe_name}_{safe_rev or 'updated'}.json",
        )

    @app.get("/api/export/html", response_class=HTMLResponse)
    def api_export_html(
        baseline_id: str | None = Query(default=None),
        candidate_id: str | None = Query(default=None),
        threshold: float = Query(default=state.default_threshold, ge=0.0, le=1.0),
    ) -> HTMLResponse:
        try:
            payload = state.build_dashboard(
                baseline_id="" if baseline_id == "" else baseline_id,
                candidate_id=candidate_id,
                threshold=threshold,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        html = render_dashboard_html(payload, static_mode=True)
        return HTMLResponse(
            content=html,
            headers={
                "Content-Disposition": 'attachment; filename="docguard-health-pulse.html"',
            },
        )

    return app
