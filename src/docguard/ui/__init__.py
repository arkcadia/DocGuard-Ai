"""Health Pulse analytics UI (live local server + standalone HTML export)."""

from __future__ import annotations

from docguard.ui.analytics import (
    CaseDiagnosis,
    CaseOutcomePoint,
    DashboardPayload,
    DocHealthSummary,
    FailureBucket,
    GateSummary,
    RunTrendPoint,
    build_dashboard_payload,
)
from docguard.ui.export import render_dashboard_html, render_standalone_html
from docguard.ui.server import create_ui_app, preload_demo_runs
from docguard.ui.store import LocalRunStore, StoredRunEntry

__all__ = [
    "CaseDiagnosis",
    "CaseOutcomePoint",
    "DashboardPayload",
    "DocHealthSummary",
    "FailureBucket",
    "GateSummary",
    "LocalRunStore",
    "RunTrendPoint",
    "StoredRunEntry",
    "build_dashboard_payload",
    "create_ui_app",
    "preload_demo_runs",
    "render_dashboard_html",
    "render_standalone_html",
]
