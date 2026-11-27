"""Directory and Git-ref Markdown documentation diff parser."""

from __future__ import annotations

import difflib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

ChangeType = Literal["added", "modified", "deleted"]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_MAX_EXCERPT_LINES = 20
_MAX_EXCERPT_CHARS = 1200


@dataclass(frozen=True, slots=True)
class DocDiff:
    """Structured diff for a single changed Markdown documentation file."""

    source_file: str
    change_type: ChangeType
    section: str | None = None
    diff_text: str = ""
    diff_excerpt: str = ""
    base_content: str = ""
    head_content: str = ""


def _heading_per_line(lines: list[str]) -> list[str | None]:
    """Return the active Markdown heading at each line index, ignoring fenced code blocks."""
    headings: list[str | None] = []
    current_heading: str | None = None
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        if in_fence:
            headings.append(current_heading)
            stripped = line.lstrip(" ")
            if len(line) - len(stripped) <= 3:
                rest = stripped.rstrip(" \t")
                if len(rest) >= fence_len and set(rest) == {fence_char}:
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            fence_seq, info = fence_match.groups()
            if fence_seq[0] == "~" or "`" not in info:
                in_fence = True
                fence_char = fence_seq[0]
                fence_len = len(fence_seq)
                headings.append(current_heading)
                continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            current_heading = heading_match.group(2).strip()
        headings.append(current_heading)

    return headings


def _first_heading(lines: list[str]) -> str | None:
    """Return the first Markdown heading outside fenced code blocks, if any."""
    for heading in _heading_per_line(lines):
        if heading is not None:
            return heading
    return None


def _extract_section(
    base_content: str,
    head_content: str,
    change_type: ChangeType,
) -> str | None:
    """Identify the most relevant Markdown heading for a document change."""
    if change_type == "added":
        return _first_heading(head_content.splitlines())
    if change_type == "deleted":
        return _first_heading(base_content.splitlines())

    base_lines = base_content.splitlines()
    head_lines = head_content.splitlines()
    base_headings = _heading_per_line(base_lines)
    head_headings = _heading_per_line(head_lines)

    matcher = difflib.SequenceMatcher(a=base_lines, b=head_lines)
    for tag, i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            if 0 <= i1 < len(base_headings) and base_headings[i1] is not None:
                return base_headings[i1]
            if i1 > 0 and i1 - 1 < len(base_headings):
                return base_headings[i1 - 1]
            return _first_heading(base_lines)
        if 0 <= j1 < len(head_headings):
            if head_headings[j1] is not None:
                return head_headings[j1]
            for idx in range(j1, min(j2, len(head_headings))):
                if head_headings[idx] is not None:
                    return head_headings[idx]
        if 0 <= i1 < len(base_headings) and base_headings[i1] is not None:
            return base_headings[i1]
        return _first_heading(head_lines) or _first_heading(base_lines)

    return _first_heading(head_lines) or _first_heading(base_lines)


def _build_unified_diff(source_file: str, base_content: str, head_content: str) -> str:
    """Generate a unified diff string for a Markdown file."""
    base_lines = base_content.splitlines()
    head_lines = head_content.splitlines()
    diff_lines = difflib.unified_diff(
        base_lines,
        head_lines,
        fromfile=f"a/{source_file}",
        tofile=f"b/{source_file}",
        lineterm="",
    )
    return "\n".join(diff_lines)


def _build_diff_excerpt(diff_text: str) -> str:
    """Extract a compact excerpt of changed `+/-` lines from a unified diff."""
    changed_lines: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith(("--- ", "+++ ", "@@ ")):
            continue
        if line.startswith(("+", "-")):
            changed_lines.append(line)

    if not changed_lines:
        return ""

    truncated = False
    if len(changed_lines) > _MAX_EXCERPT_LINES:
        changed_lines = changed_lines[:_MAX_EXCERPT_LINES]
        truncated = True

    excerpt = "\n".join(changed_lines)
    if len(excerpt) > _MAX_EXCERPT_CHARS:
        excerpt = excerpt[: _MAX_EXCERPT_CHARS - 3].rstrip() + "..."
    elif truncated:
        excerpt = f"{excerpt}\n..."
    return excerpt


def _make_doc_diff(
    source_file: str,
    change_type: ChangeType,
    base_content: str,
    head_content: str,
) -> DocDiff:
    diff_text = _build_unified_diff(source_file, base_content, head_content)
    diff_excerpt = _build_diff_excerpt(diff_text)
    section = _extract_section(base_content, head_content, change_type)
    return DocDiff(
        source_file=source_file,
        change_type=change_type,
        section=section,
        diff_text=diff_text,
        diff_excerpt=diff_excerpt,
        base_content=base_content,
        head_content=head_content,
    )


def _collect_markdown_files(root: Path) -> dict[str, str]:
    """Recursively collect UTF-8 `.md` files under `root`, excluding `.git` directories."""
    files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name != ".git")
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            full_path = current_dir / filename
            if full_path.suffix.lower() != ".md" or not full_path.is_file():
                continue
            rel_posix = full_path.relative_to(root).as_posix()
            try:
                files[rel_posix] = full_path.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                continue
    return dict(sorted(files.items()))


def diff_directories(base_dir: Path, head_dir: Path) -> list[DocDiff]:
    """Compare Markdown files between two directories and return sorted `DocDiff` items."""
    base_path = Path(base_dir)
    head_path = Path(head_dir)

    for label, directory in (("base_dir", base_path), ("head_dir", head_path)):
        if not directory.exists():
            raise FileNotFoundError(f"{label} does not exist: {directory}")
        if not directory.is_dir():
            raise NotADirectoryError(f"{label} is not a directory: {directory}")

    base_files = _collect_markdown_files(base_path)
    head_files = _collect_markdown_files(head_path)

    diffs: list[DocDiff] = []
    for rel_path in sorted(set(base_files) | set(head_files)):
        in_base = rel_path in base_files
        in_head = rel_path in head_files
        if not in_base and in_head:
            diffs.append(_make_doc_diff(rel_path, "added", "", head_files[rel_path]))
        elif in_base and not in_head:
            diffs.append(_make_doc_diff(rel_path, "deleted", base_files[rel_path], ""))
        else:
            base_text = base_files[rel_path]
            head_text = head_files[rel_path]
            if base_text != head_text:
                diffs.append(_make_doc_diff(rel_path, "modified", base_text, head_text))

    return diffs


def _run_git(repo_path: Path, args: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Execute a git command inside `repo_path` returning raw byte output."""
    return subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        check=False,
    )


def _validate_git_ref(ref: str, label: str) -> str:
    stripped = ref.strip()
    if not stripped:
        raise ValueError(f"{label} must not be empty or whitespace-only")
    if stripped.startswith("-"):
        raise ValueError(f"{label} must not start with '-': {ref!r}")
    return stripped


def _resolve_git_tree(repo_path: Path, ref: str, label: str) -> str:
    """Resolve a Git ref to a commit/tree SHA, failing on invalid refs or empty repos."""
    commit_proc = _run_git(repo_path, ["rev-parse", "--verify", f"{ref}^{{commit}}"])
    if commit_proc.returncode == 0:
        tree_proc = _run_git(repo_path, ["rev-parse", "--verify", f"{ref}^{{tree}}"])
        if tree_proc.returncode == 0:
            return tree_proc.stdout.decode("utf-8", errors="replace").strip()
        return commit_proc.stdout.decode("utf-8", errors="replace").strip()

    tree_proc = _run_git(repo_path, ["rev-parse", "--verify", f"{ref}^{{tree}}"])
    if tree_proc.returncode == 0:
        return tree_proc.stdout.decode("utf-8", errors="replace").strip()

    stderr = (commit_proc.stderr or tree_proc.stderr).decode("utf-8", errors="replace").strip()
    raise ValueError(f"Invalid Git {label} {ref!r}: {stderr or 'revision not found'}")


def _read_git_blob_utf8(repo_path: Path, ref: str, rel_path: str) -> str | None:
    """Read a blob at `<ref>:<path>` as UTF-8 text, returning `None` for binary blobs."""
    proc = _run_git(repo_path, ["show", f"{ref}:{rel_path}"])
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to read Git blob {ref}:{rel_path}: {stderr}")
    try:
        return proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None


def diff_git_refs(repo_path: Path, base_ref: str, head_ref: str) -> list[DocDiff]:
    """Compare Markdown files between two Git refs in `repo_path` via subprocess."""
    repo = Path(repo_path)
    if not repo.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo}")
    if not repo.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {repo}")

    clean_base = _validate_git_ref(base_ref, "base_ref")
    clean_head = _validate_git_ref(head_ref, "head_ref")

    worktree_proc = _run_git(repo, ["rev-parse", "--is-inside-work-tree"])
    worktree_out = worktree_proc.stdout.decode("utf-8", errors="replace").strip().lower()
    if worktree_proc.returncode != 0 or worktree_out != "true":
        stderr = worktree_proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Path is not inside a Git work tree ({repo}): {stderr}")

    base_tree = _resolve_git_tree(repo, clean_base, "base_ref")
    head_tree = _resolve_git_tree(repo, clean_head, "head_ref")
    if base_tree == head_tree:
        return []

    diff_proc = _run_git(
        repo,
        ["diff", "--name-status", "-z", "--no-renames", clean_base, clean_head, "--"],
    )
    if diff_proc.returncode != 0:
        stderr = diff_proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff failed between {clean_base} and {clean_head}: {stderr}")

    tokens = diff_proc.stdout.split(b"\x00")
    if tokens and tokens[-1] == b"":
        tokens.pop()

    diffs: list[DocDiff] = []
    for idx in range(0, len(tokens) - 1, 2):
        status = tokens[idx].decode("utf-8", errors="replace")
        rel_path = tokens[idx + 1].decode("utf-8", errors="replace")
        if PurePosixPath(rel_path).suffix.lower() != ".md":
            continue

        if status.startswith("A"):
            head_text = _read_git_blob_utf8(repo, clean_head, rel_path)
            if head_text is None:
                continue
            diffs.append(_make_doc_diff(rel_path, "added", "", head_text))
        elif status.startswith("D"):
            base_text = _read_git_blob_utf8(repo, clean_base, rel_path)
            if base_text is None:
                continue
            diffs.append(_make_doc_diff(rel_path, "deleted", base_text, ""))
        elif status.startswith(("M", "T")):
            base_text = _read_git_blob_utf8(repo, clean_base, rel_path)
            head_text = _read_git_blob_utf8(repo, clean_head, rel_path)
            if base_text is None or head_text is None:
                continue
            if base_text != head_text:
                diffs.append(_make_doc_diff(rel_path, "modified", base_text, head_text))

    diffs.sort(key=lambda item: item.source_file)
    return diffs
