"""Unit tests for the local file-backed RunReport store."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from docguard.models.report import (
    CaseResult,
    DeterministicResult,
    RunReport,
    TechnicalMetrics,
)
from docguard.ui.store import LocalRunStore


def _make_report(run_id: str, ts: datetime, *, score: float = 0.95) -> RunReport:
    return RunReport(
        run_id=run_id,
        timestamp=ts,
        dataset_name="cloudpulse",
        dataset_version="2.0",
        source_revision="v2",
        target_url="http://127.0.0.1:8000",
        llm_model="none",
        metrics=TechnicalMetrics(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            error_count=0,
            error_rate=0.0,
            latency_p50_ms=2.0,
            latency_p95_ms=2.0,
            total_estimated_tokens=0,
        ),
        pass_rate=1.0,
        overall_score=score,
        results=[
            CaseResult(
                case_id="cp-01",
                question="Free quota?",
                source_doc="pricing.md",
                source_revision="v2",
                answer="500 daily requests.",
                sources=["pricing.md"],
                http_status=200,
                latency_ms=2.0,
                deterministic=DeterministicResult(passed=True, score=1.0),
                passed=True,
                score=score,
            )
        ],
    )


def test_local_run_store_save_reload_chronological_and_skip_corrupt(tmp_path: Path) -> None:
    store = LocalRunStore(tmp_path / "runs")
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    r_later = _make_report("run-later", t0 + timedelta(minutes=10), score=0.98)
    r_early = _make_report("run-early", t0, score=0.90)
    r_plain = _make_report("run-plain", t0 + timedelta(minutes=5), score=0.94)

    store.save("v2 (later)", r_later)
    store.save("v2 (early)", r_early)
    # Also drop a plain RunReport JSON and a corrupted file directly in the folder
    (tmp_path / "runs" / "plain_report.json").write_text(
        r_plain.model_dump_json(indent=2), encoding="utf-8"
    )
    (tmp_path / "runs" / "corrupt.json").write_text("{not valid json", encoding="utf-8")

    loaded = store.load_all()
    assert [rep.run_id for _, rep in loaded] == ["run-early", "run-plain", "run-later"]
    assert loaded[0][0] == "v2 (early)"
    assert loaded[1][0] == "plain_report"
    assert loaded[2][0] == "v2 (later)"


def test_local_run_store_rejects_path_traversal_run_ids(tmp_path: Path) -> None:
    store = LocalRunStore(tmp_path / "runs")
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    for bad_id in ("../escape", "a/b", "a\\b", "..", ".hidden"):
        rep = _make_report(bad_id, t0)
        with pytest.raises(ValueError, match="Unsafe run_id"):
            store.save("bad", rep)
