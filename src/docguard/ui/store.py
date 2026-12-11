"""File-backed local run history store for DocGuard AI UI."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from docguard.models.report import RunReport

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class StoredRunEntry(BaseModel):
    """Wrapper persisting a display label alongside a validated RunReport."""

    model_config = ConfigDict(allow_inf_nan=False)

    label: str
    report: RunReport


def _sanitize_run_filename(run_id: str) -> str:
    cleaned = run_id.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or not _SAFE_ID_RE.match(cleaned)
    ):
        raise ValueError(f"Unsafe run_id for local store filename: {run_id!r}")
    return f"{cleaned}.json"


class LocalRunStore:
    """Zero-database file-backed RunReport persistence under a local directory."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir

    def save(self, label: str, report: RunReport) -> Path:
        """Atomically persist `(label, report)` as a validated JSON file."""
        filename = _sanitize_run_filename(report.run_id)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        resolved_dir = self.store_dir.resolve()
        target = (resolved_dir / filename).resolve()
        if target.parent != resolved_dir:
            raise ValueError(f"Resolved store path escaped store_dir: {filename!r}")

        entry = StoredRunEntry(label=label.strip() or report.run_id, report=report)
        payload = entry.model_dump_json(indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(dir=resolved_dir, prefix=".run-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return target

    def load_all(self) -> list[tuple[str, RunReport]]:
        """Load all valid RunReport files chronologically; skip corrupted files safely."""
        if not self.store_dir.exists() or not self.store_dir.is_dir():
            return []

        loaded: list[tuple[str, RunReport]] = []
        seen_ids: set[str] = set()
        for path in sorted(self.store_dir.glob("*.json")):
            if not path.is_file():
                continue
            try:
                raw = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            entry_label: str | None = None
            report: RunReport | None = None
            try:
                wrapper = StoredRunEntry.model_validate_json(raw)
                entry_label = wrapper.label
                report = wrapper.report
            except ValidationError:
                try:
                    report = RunReport.model_validate_json(raw)
                    entry_label = path.stem
                except ValidationError:
                    continue

            if report is not None and entry_label is not None and report.run_id not in seen_ids:
                seen_ids.add(report.run_id)
                loaded.append((entry_label, report))

        loaded.sort(key=lambda item: item[1].timestamp)
        return loaded
