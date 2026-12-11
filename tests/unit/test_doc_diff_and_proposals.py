"""Offline unit tests for docguard.proposals (doc_diff and generator)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

import docguard.proposals as proposals_pkg
from docguard.llm.base import LLMProviderError
from docguard.llm.fake import FakeLLMProvider
from docguard.llm.ollama import OllamaProvider
from docguard.models.proposal import ProposalBatch, TestProposal
from docguard.proposals import DocDiff, diff_directories, diff_git_refs, generate_proposals

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DOCS_V1 = REPO_ROOT / "demo_assistant" / "docs" / "v1"
DEMO_DOCS_V2 = REPO_ROOT / "demo_assistant" / "docs" / "v2"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "DocGuard Test")
    _git(repo, "config", "user.email", "docguard@example.com")


# ---------------------------------------------------------------------------
# Package exports
# ---------------------------------------------------------------------------


def test_proposals_package_exports() -> None:
    """docguard.proposals exports expected public symbols in __all__."""
    expected = [
        "ApplyDecision",
        "ApplyResult",
        "DocDiff",
        "apply_proposals",
        "diff_directories",
        "diff_git_refs",
        "generate_proposals",
    ]
    assert proposals_pkg.__all__ == expected
    for name in expected:
        assert hasattr(proposals_pkg, name)


# ---------------------------------------------------------------------------
# diff_directories
# ---------------------------------------------------------------------------


def test_diff_directories_detects_added_modified_deleted_and_nested(tmp_path: Path) -> None:
    """diff_directories detects added/modified/deleted nested .md files deterministically."""
    base_dir = tmp_path / "v1"
    head_dir = tmp_path / "v2"
    (base_dir / "guides").mkdir(parents=True)
    (head_dir / "guides").mkdir(parents=True)

    (base_dir / "unchanged.md").write_text("# Same\nNo changes.\n", encoding="utf-8")
    (head_dir / "unchanged.md").write_text("# Same\nNo changes.\n", encoding="utf-8")

    (base_dir / "guides" / "limits.md").write_text(
        "# Limits\n\n## Free Tier\n100 requests/day.\n",
        encoding="utf-8",
    )
    (head_dir / "guides" / "limits.md").write_text(
        "# Limits\n\n## Free Tier\n500 requests/day.\n",
        encoding="utf-8",
    )

    (base_dir / "legacy.md").write_text("# Legacy API\nOld endpoint.\n", encoding="utf-8")
    (head_dir / "new_feature.md").write_text("# Webhooks\nAdded docs.\n", encoding="utf-8")

    diffs = diff_directories(base_dir, head_dir)
    assert [d.source_file for d in diffs] == [
        "guides/limits.md",
        "legacy.md",
        "new_feature.md",
    ]

    by_file = {d.source_file: d for d in diffs}
    assert by_file["guides/limits.md"].change_type == "modified"
    assert by_file["guides/limits.md"].section == "Free Tier"
    assert "-100 requests/day." in by_file["guides/limits.md"].diff_excerpt
    assert "+500 requests/day." in by_file["guides/limits.md"].diff_excerpt
    assert "guides/limits.md" in str(by_file["guides/limits.md"])
    assert "500 requests/day" in str(by_file["guides/limits.md"])

    assert by_file["legacy.md"].change_type == "deleted"
    assert by_file["legacy.md"].section == "Legacy API"
    assert by_file["legacy.md"].head_content == ""
    assert "Old endpoint." in by_file["legacy.md"].base_content

    assert by_file["new_feature.md"].change_type == "added"
    assert by_file["new_feature.md"].section == "Webhooks"
    assert by_file["new_feature.md"].base_content == ""
    assert "Added docs." in by_file["new_feature.md"].head_content


def test_diff_directories_ignores_non_markdown_and_git_dir(tmp_path: Path) -> None:
    """diff_directories skips .txt/.py/.json/.png and anything under .git/."""
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    (base_dir / ".git").mkdir(parents=True)
    (head_dir / ".git").mkdir(parents=True)

    for name in ("notes.txt", "script.py", "config.json", "logo.png"):
        (base_dir / name).write_bytes(b"v1-bytes")
        (head_dir / name).write_bytes(b"v2-bytes")

    (base_dir / ".git" / "ignored.md").write_text("# Old\n", encoding="utf-8")
    (head_dir / ".git" / "ignored.md").write_text("# New\n", encoding="utf-8")

    assert diff_directories(base_dir, head_dir) == []


def test_diff_directories_ignores_headings_inside_fenced_code_blocks(tmp_path: Path) -> None:
    """Section extraction ignores `#` lines inside ``` or ~~~ fenced code blocks."""
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    base_dir.mkdir()
    head_dir.mkdir()

    (base_dir / "code_example.md").write_text(
        "# Real Guide\n\n```python\n# Fake Comment Heading\nx = 1\n```\n\nValue: 10\n",
        encoding="utf-8",
    )
    (head_dir / "code_example.md").write_text(
        "# Real Guide\n\n```python\n# Fake Comment Heading\nx = 1\n```\n\nValue: 20\n",
        encoding="utf-8",
    )
    (head_dir / "only_code.md").write_text(
        "~~~\n## Not A Section\n~~~\nBody text.\n",
        encoding="utf-8",
    )

    diffs = diff_directories(base_dir, head_dir)
    by_file = {d.source_file: d for d in diffs}
    assert by_file["code_example.md"].section == "Real Guide"
    assert by_file["only_code.md"].section is None


def test_diff_directories_cloudpulse_v1_vs_v2() -> None:
    """CloudPulse v1 vs v2 detects pricing.md (500) and webhooks.md changes."""
    assert diff_directories(DEMO_DOCS_V1, DEMO_DOCS_V1) == []

    diffs = diff_directories(DEMO_DOCS_V1, DEMO_DOCS_V2)
    by_file = {d.source_file: d for d in diffs}
    assert set(by_file.keys()) == {"pricing.md", "webhooks.md"}
    assert by_file["pricing.md"].change_type == "modified"
    assert by_file["pricing.md"].section == "Free Plan"
    assert "500" in by_file["pricing.md"].diff_excerpt
    assert by_file["webhooks.md"].change_type == "modified"
    assert by_file["webhooks.md"].section == "Delivery Retry Policy"


def test_diff_directories_missing_or_file_path_raises(tmp_path: Path) -> None:
    """diff_directories raises FileNotFoundError / NotADirectoryError for invalid dirs."""
    valid = tmp_path / "valid"
    valid.mkdir()
    not_a_dir = tmp_path / "file.md"
    not_a_dir.write_text("# Hi\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        diff_directories(tmp_path / "missing", valid)
    with pytest.raises(FileNotFoundError):
        diff_directories(valid, tmp_path / "missing")
    with pytest.raises(NotADirectoryError):
        diff_directories(not_a_dir, valid)


# ---------------------------------------------------------------------------
# diff_git_refs
# ---------------------------------------------------------------------------


def test_diff_git_refs_handles_add_modify_delete_rename_spaces_and_non_md(
    tmp_path: Path,
) -> None:
    """diff_git_refs detects add/modify/delete/rename, spaces in paths, and skips non-.md."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    docs = repo / "docs"
    docs.mkdir()

    (docs / "pricing.md").write_text("# Pricing\n## Free\n100 requests.\n", encoding="utf-8")
    (docs / "old name.md").write_text("# Old Name\nLegacy doc.\n", encoding="utf-8")
    (docs / "delete me.md").write_text("# Delete\nSoon gone.\n", encoding="utf-8")
    (docs / "notes.txt").write_text("v1 note\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "v1")
    v1_sha = _git(repo, "rev-parse", "HEAD")

    (docs / "pricing.md").write_text("# Pricing\n## Free\n500 requests.\n", encoding="utf-8")
    _git(repo, "mv", "docs/old name.md", "docs/new name.md")
    (docs / "delete me.md").unlink()
    (docs / "added guide.md").write_text("# Added Guide\nHello!\n", encoding="utf-8")
    (docs / "notes.txt").write_text("v2 note\n", encoding="utf-8")
    (docs / "binary.md").write_bytes(b"\xff\xfe\x00\x01")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "v2")
    v2_sha = _git(repo, "rev-parse", "HEAD")

    assert diff_git_refs(repo, v1_sha, v1_sha) == []

    diffs = diff_git_refs(repo, v1_sha, v2_sha)
    by_file = {d.source_file: d for d in diffs}

    assert "docs/notes.txt" not in by_file
    assert "docs/binary.md" not in by_file
    assert set(by_file.keys()) == {
        "docs/added guide.md",
        "docs/delete me.md",
        "docs/new name.md",
        "docs/old name.md",
        "docs/pricing.md",
    }
    assert by_file["docs/pricing.md"].change_type == "modified"
    assert by_file["docs/pricing.md"].section == "Free"
    assert "+500 requests." in by_file["docs/pricing.md"].diff_excerpt
    assert by_file["docs/old name.md"].change_type == "deleted"
    assert by_file["docs/new name.md"].change_type == "added"
    assert by_file["docs/delete me.md"].change_type == "deleted"
    assert by_file["docs/added guide.md"].change_type == "added"


def test_diff_git_refs_validation_and_error_cases(tmp_path: Path) -> None:
    """diff_git_refs fails explicitly on non-git dirs, empty repos, and invalid refs."""
    with pytest.raises(FileNotFoundError):
        diff_git_refs(tmp_path / "missing_repo", "HEAD~1", "HEAD")

    plain_file = tmp_path / "plain.txt"
    plain_file.write_text("hi", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        diff_git_refs(plain_file, "HEAD~1", "HEAD")

    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    with pytest.raises(ValueError, match="not inside a Git work tree"):
        diff_git_refs(non_git, "HEAD~1", "HEAD")

    empty_repo = tmp_path / "empty_repo"
    _init_git_repo(empty_repo)
    with pytest.raises(ValueError, match="Invalid Git"):
        diff_git_refs(empty_repo, "HEAD~1", "HEAD")

    (empty_repo / "readme.md").write_text("# Hi\n", encoding="utf-8")
    _git(empty_repo, "add", ".")
    _git(empty_repo, "commit", "-m", "init")

    with pytest.raises(ValueError, match="must not be empty"):
        diff_git_refs(empty_repo, "   ", "HEAD")
    with pytest.raises(ValueError, match="must not start with '-'"):
        diff_git_refs(empty_repo, "--bad", "HEAD")
    with pytest.raises(ValueError, match="Invalid Git"):
        diff_git_refs(empty_repo, "HEAD", "nonexistent-branch-xyz")


# ---------------------------------------------------------------------------
# generate_proposals
# ---------------------------------------------------------------------------


def test_generate_proposals_empty_diffs_skips_llm() -> None:
    """Empty diffs list returns empty ProposalBatch with zero LLM calls."""
    llm = FakeLLMProvider()
    batch = generate_proposals([], llm, source_revision="v2")
    assert isinstance(batch, ProposalBatch)
    assert batch.source_revision == "v2"
    assert batch.changed_files == []
    assert batch.proposals == []
    assert len(llm.calls) == 0


def test_generate_proposals_invalid_source_revision_raises() -> None:
    """Blank source_revision raises ValueError before calling the LLM."""
    llm = FakeLLMProvider()
    with pytest.raises(ValueError, match="source_revision"):
        generate_proposals([], llm, source_revision="   ")
    assert len(llm.calls) == 0


def test_generate_proposals_single_batched_call_and_revision_override() -> None:
    """All diffs go in one batched call and external source_revision overrides fallback."""
    diffs = diff_directories(DEMO_DOCS_V1, DEMO_DOCS_V2)
    assert len(diffs) == 2

    # FakeLLMProvider fallback returns source_revision="head" on proposal prompts.
    llm = FakeLLMProvider()
    batch = generate_proposals(diffs, llm, source_revision="v2", model="qwen2.5:14b")

    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call.model == "qwen2.5:14b"
    assert call.temperature == 0.0
    assert call.json_mode is True
    combined_prompt = "\n".join(msg.content for msg in call.messages)
    assert "Markdown diff" in combined_prompt
    assert "pricing.md" in combined_prompt
    assert "webhooks.md" in combined_prompt

    assert batch.source_revision == "v2"
    assert batch.changed_files == ["pricing.md", "webhooks.md"]
    assert len(batch.proposals) == 1
    assert batch.proposals[0].source_revision == "v2"
    assert batch.proposals[0].proposal_id == "prop-fake-001"


def test_generate_proposals_parses_fenced_array_and_defaults_fields() -> None:
    """Parses fenced JSON and top-level arrays, auto-filling omitted defaults."""
    diffs = [
        DocDiff(
            source_file="pricing.md",
            change_type="modified",
            section="Free Plan",
            diff_text="- 100\n+ 500",
            diff_excerpt="- 100\n+ 500",
        ),
        DocDiff(
            source_file="legacy.md",
            change_type="deleted",
            section="Legacy",
            diff_text="- Old endpoint",
            diff_excerpt="- Old endpoint",
        ),
    ]

    fenced_response = (
        "Here are the candidate proposals:\n"
        "```json\n"
        + json.dumps(
            [
                {
                    "source_file": "pricing.md",
                    "question": "What is the Free plan daily limit?",
                    "expected_answer": "500 daily requests.",
                    "required_keywords": [500, "Free"],
                    "rationale": "Limit increased.",
                },
                {
                    "source_file": "legacy.md",
                    "change_type": "deleted",
                    "question": "Is legacy endpoint still supported?",
                    "expected_answer": "No, legacy endpoint was removed.",
                    "rationale": "Doc deleted.",
                },
                {
                    "source_file": "pricing.md",
                    "question": "   ",
                    "expected_answer": "Invalid empty question should be skipped.",
                    "rationale": "Invalid item.",
                },
            ]
        )
        + "\n```\nLet me know if you need more."
    )
    llm = FakeLLMProvider(responses=[fenced_response])
    batch = generate_proposals(diffs, llm, source_revision="rev-2026")

    assert len(batch.proposals) == 2
    p1, p2 = batch.proposals
    assert isinstance(p1, TestProposal)
    assert p1.proposal_id == "prop-001"
    assert p1.source_revision == "rev-2026"
    assert p1.change_type == "modified"
    assert p1.section == "Free Plan"
    assert p1.expected_sources == ["pricing.md"]
    assert p1.required_keywords == ["500", "Free"]
    assert p1.diff_excerpt == "- 100\n+ 500"

    assert p2.proposal_id == "prop-002"
    assert p2.change_type == "deleted"
    assert p2.expected_sources == []
    assert p2.source_revision == "rev-2026"


def test_generate_proposals_malformed_json_returns_empty_proposals() -> None:
    """Completely unparseable LLM output yields empty proposals without crashing."""
    diffs = diff_directories(DEMO_DOCS_V1, DEMO_DOCS_V2)
    llm = FakeLLMProvider(responses=["not-json-at-all {broken"])
    batch = generate_proposals(diffs, llm, source_revision="v2")
    assert batch.source_revision == "v2"
    assert batch.changed_files == ["pricing.md", "webhooks.md"]
    assert batch.proposals == []


def test_generate_proposals_propagates_llm_provider_error() -> None:
    """LLMProviderError from llm.generate() propagates cleanly."""
    diffs = diff_directories(DEMO_DOCS_V1, DEMO_DOCS_V2)
    llm = FakeLLMProvider(error=LLMProviderError("daemon unreachable"))
    with pytest.raises(LLMProviderError, match="daemon unreachable"):
        generate_proposals(diffs, llm, source_revision="v2")


def test_generate_proposals_with_ollama_mock_transport() -> None:
    """OllamaProvider(MockTransport) sends json_mode request and parses ProposalBatch."""
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).endswith("/api/chat")
        payload = json.loads(request.content.decode("utf-8"))
        captured.append(payload)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "proposals": [
                                {
                                    "proposal_id": "prop-ollama-001",
                                    "source_file": "pricing.md",
                                    "change_type": "modified",
                                    "source_revision": "head",
                                    "question": "How many daily API requests are in Free?",
                                    "expected_answer": "500 daily API requests.",
                                    "required_keywords": ["500"],
                                    "rationale": "Free tier quota increased.",
                                }
                            ]
                        }
                    ),
                },
                "done": True,
                "prompt_eval_count": 50,
                "eval_count": 30,
            },
        )

    diffs = diff_directories(DEMO_DOCS_V1, DEMO_DOCS_V2)
    provider = OllamaProvider(
        base_url="http://localhost:11434",
        transport=httpx.MockTransport(_handler),
    )
    batch = generate_proposals(diffs, provider, source_revision="v2", model="qwen2.5:7b")

    assert len(captured) == 1
    assert captured[0]["format"] == "json"
    assert captured[0]["stream"] is False
    assert captured[0]["model"] == "qwen2.5:7b"
    assert len(batch.proposals) == 1
    assert batch.proposals[0].source_revision == "v2"
    assert batch.proposals[0].expected_sources == ["pricing.md"]
