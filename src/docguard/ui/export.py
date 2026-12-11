"""Self-contained single-file HTML renderer for the DocGuard AI Health Pulse UI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import resources

from docguard.models.report import DiffReport, RunReport
from docguard.ui.analytics import DashboardPayload, build_dashboard_payload

_BOOTSTRAP_PLACEHOLDER = "__DOCGUARD_BOOTSTRAP_JSON__"


def _safe_json_for_script(payload: dict[str, object]) -> str:
    """Serialize JSON safely for inline <script> embedding (prevents </script> breakouts)."""
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _load_template() -> str:
    return (
        resources.files("docguard.ui")
        .joinpath("templates/dashboard.html")
        .read_text(encoding="utf-8")
    )


def render_dashboard_html(
    payload: DashboardPayload,
    *,
    static_mode: bool = True,
    datasets: Sequence[str] = (),
) -> str:
    """Render the Health Pulse HTML page with embedded bootstrap payload."""
    template = _load_template()
    bootstrap: dict[str, object] = {
        "static_mode": static_mode,
        "payload": payload.model_dump(mode="json"),
        "datasets": list(datasets),
    }
    return template.replace(_BOOTSTRAP_PLACEHOLDER, _safe_json_for_script(bootstrap), 1)


def render_standalone_html(
    *,
    candidate: RunReport,
    baseline: RunReport | None = None,
    diff: DiffReport | None = None,
    run_history: Sequence[tuple[str, RunReport]] = (),
    threshold: float = 0.15,
) -> str:
    """Build and render a 100% offline single-file Health Pulse HTML report."""
    payload = build_dashboard_payload(
        candidate=candidate,
        baseline=baseline,
        diff=diff,
        run_history=run_history,
        threshold=threshold,
    )
    return render_dashboard_html(payload, static_mode=True)
