"""Health Pulse analytics UI (live local server + standalone HTML export)."""

from __future__ import annotations

from docguard.ui.analytics import (
    CaseDiagnosis,
    DashboardPayload,
    DocHealthSummary,
    FailureBucket,
    GateSummary,
    RunTrendPoint,
    build_dashboard_payload,
)
from docguard.ui.export import render_dashboard_html, render_standalone_html
from docguard.ui.server import create_ui_app, preload_demo_runs

__all__ = [
    "CaseDiagnosis",
    "DashboardPayload",
    "DocHealthSummary",
    "FailureBucket",
    "GateSummary",
    "RunTrendPoint",
    "build_dashboard_payload",
    "create_ui_app",
    "preload_demo_runs",
    "render_dashboard_html",
    "render_standalone_html",
]
