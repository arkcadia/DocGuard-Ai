"""Pytest configuration and shared M1 fixtures for DocGuard AI."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from docguard.models import (
    AssertionCheck,
    CaseResult,
    Dataset,
    DeterministicResult,
    RunReport,
    SemanticResult,
    TechnicalMetrics,
    TestCase,
    TestProposal,
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register CLI flags for optional live Ollama smoke tests."""
    parser.addoption(
        "--live-ollama",
        action="store_true",
        default=False,
        help="Run tests marked with @pytest.mark.live_ollama against a live Ollama daemon.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "live_ollama: live integration tests requiring a running Ollama daemon "
        "(skipped by default)",
    )


_MARKER_TOKEN_RE = re.compile(
    r"""
    \s+
    | '[^']*'
    | "[^"]*"
    | [()=,]
    | [^\s()=,"']+
    """,
    re.VERBOSE,
)


def _sanitize_marker_expr(markexpr: str) -> tuple[str, dict[str, str]]:
    """Replace marker tokens (including hyphenated/colon names) with valid Python identifiers."""
    tokens: list[str] = []
    pos = 0
    for match in _MARKER_TOKEN_RE.finditer(markexpr):
        if match.start() != pos:
            raise ValueError(f"Unexpected token in marker expression at index {pos}")
        pos = match.end()
        tok = match.group(0)
        if not tok.isspace():
            tokens.append(tok)
    if pos != len(markexpr):
        raise ValueError(f"Invalid syntax in marker expression at index {pos}")

    alias_to_marker: dict[str, str] = {}
    marker_to_alias: dict[str, str] = {}
    out_tokens: list[str] = []
    for i, tok in enumerate(tokens):
        if tok in {"(", ")", "=", ",", "and", "or", "not"} or tok[0] in {"'", '"'}:
            out_tokens.append(tok)
            continue
        prev_tok = tokens[i - 1] if i > 0 else None
        next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
        if prev_tok == "=" or next_tok == "=":
            out_tokens.append(tok)
            continue
        alias = marker_to_alias.get(tok)
        if alias is None:
            alias = f"__docguard_marker_{len(marker_to_alias)}"
            marker_to_alias[tok] = alias
            alias_to_marker[alias] = tok
        out_tokens.append(alias)
    return " ".join(out_tokens), alias_to_marker


def _has_positive_target_ref(
    node: ast.AST,
    target: str,
    *,
    negated: bool = False,
    alias_map: dict[str, str] | None = None,
) -> bool:
    """Return True if `target` appears under an even number of `not` operators."""
    if isinstance(node, ast.Expression):
        return _has_positive_target_ref(
            node.body, target, negated=negated, alias_map=alias_map
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _has_positive_target_ref(
            node.operand, target, negated=not negated, alias_map=alias_map
        )
    if isinstance(node, ast.BoolOp):
        return any(
            _has_positive_target_ref(val, target, negated=negated, alias_map=alias_map)
            for val in node.values
        )
    if isinstance(node, ast.Name):
        marker_name = alias_map.get(node.id, node.id) if alias_map else node.id
        return marker_name == target and not negated
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        marker_name = alias_map.get(node.func.id, node.func.id) if alias_map else node.func.id
        return marker_name == target and not negated
    raise ValueError(f"Unsupported AST node in marker expression: {type(node).__name__}")


def _eval_marker_ast(
    node: ast.AST,
    item_markers: set[str],
    *,
    alias_map: dict[str, str] | None = None,
) -> bool:
    """Evaluate a boolean marker AST against an item's marker names."""
    if isinstance(node, ast.Expression):
        return _eval_marker_ast(node.body, item_markers, alias_map=alias_map)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(
                _eval_marker_ast(val, item_markers, alias_map=alias_map) for val in node.values
            )
        if isinstance(node.op, ast.Or):
            return any(
                _eval_marker_ast(val, item_markers, alias_map=alias_map) for val in node.values
            )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_marker_ast(node.operand, item_markers, alias_map=alias_map)
    if isinstance(node, ast.Name):
        marker_name = alias_map.get(node.id, node.id) if alias_map else node.id
        return marker_name in item_markers
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        marker_name = alias_map.get(node.func.id, node.func.id) if alias_map else node.func.id
        return marker_name in item_markers
    raise ValueError(f"Unsupported AST node in marker expression: {type(node).__name__}")


def _marker_expr_selects(markexpr: str, target: str, item_markers: set[str]) -> bool:
    """Return True iff `markexpr` positively selects `target` for the given item."""
    stripped = markexpr.strip()
    if not stripped:
        return False
    try:
        sanitized, alias_map = _sanitize_marker_expr(stripped)
        tree = ast.parse(sanitized, mode="eval")
        return _has_positive_target_ref(
            tree, target, alias_map=alias_map
        ) and _eval_marker_ast(tree, item_markers, alias_map=alias_map)
    except (SyntaxError, ValueError):
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.live_ollama tests unless explicitly requested."""
    if config.getoption("--live-ollama"):
        return

    markexpr = str(config.getoption("-m") or "")
    skip_live = pytest.mark.skip(
        reason="Skipped by default (offline test policy); pass --live-ollama or -m live_ollama",
    )

    for item in items:
        item_markers = {marker.name for marker in item.iter_markers()}
        if "live_ollama" in item_markers and not _marker_expr_selects(
            markexpr, "live_ollama", item_markers
        ):
            item.add_marker(skip_live)


@pytest.fixture
def repo_root() -> Path:
    """Return the repository root path."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def make_test_case() -> Callable[..., TestCase]:
    """Factory fixture producing valid CloudPulse TestCase instances."""

    def _factory(**overrides: Any) -> TestCase:
        defaults: dict[str, Any] = {
            "id": "cp-001",
            "question": "How many daily requests are included in the CloudPulse Free plan?",
            "expected_answer": "The CloudPulse Free plan includes 100 daily requests.",
            "source_doc": "pricing.md",
            "source_revision": "v1",
            "required_keywords": ["100", "Free"],
            "forbidden_keywords": ["unlimited"],
            "regex_patterns": [r"\b100\b"],
            "expected_sources": ["pricing.md"],
            "min_semantic_score": 0.7,
            "max_latency_ms": 5000.0,
            "tags": ["pricing", "free-plan"],
            "metadata": {"category": "limits"},
        }
        defaults.update(overrides)
        return TestCase(**defaults)

    return _factory


@pytest.fixture
def sample_test_case(make_test_case: Callable[..., TestCase]) -> TestCase:
    """Return a default valid TestCase."""
    return make_test_case()


@pytest.fixture
def sample_dataset(make_test_case: Callable[..., TestCase]) -> Dataset:
    """Return a valid Dataset with two distinct test cases."""
    return Dataset(
        name="cloudpulse",
        version="1.0.0",
        source_revision="v1",
        description="Sample CloudPulse v1 dataset",
        cases=[
            make_test_case(id="cp-001"),
            make_test_case(
                id="cp-002",
                question="What authentication header does CloudPulse require?",
                expected_answer="Use the Authorization: Bearer <token> header.",
                source_doc="authentication.md",
                required_keywords=["Bearer"],
                forbidden_keywords=[],
                regex_patterns=[r"Authorization:\s*Bearer"],
                expected_sources=["authentication.md"],
                tags=["auth"],
            ),
        ],
    )


@pytest.fixture
def sample_deterministic_result() -> DeterministicResult:
    """Return a passing DeterministicResult."""
    return DeterministicResult(
        passed=True,
        score=1.0,
        checks=[
            AssertionCheck(name="required_keywords", passed=True, detail="All keywords present"),
            AssertionCheck(name="expected_sources", passed=True, detail="pricing.md matched"),
        ],
        failures=[],
    )


@pytest.fixture
def sample_semantic_result() -> SemanticResult:
    """Return a passing SemanticResult."""
    return SemanticResult(
        passed=True,
        score=0.95,
        reasoning="Answer accurately matches the expected v1 documentation.",
        judge_model="qwen2.5:7b",
        estimated_tokens=120,
        error=None,
    )


@pytest.fixture
def sample_case_result(
    sample_deterministic_result: DeterministicResult,
    sample_semantic_result: SemanticResult,
) -> CaseResult:
    """Return a passing CaseResult."""
    return CaseResult(
        case_id="cp-001",
        question="How many daily requests are included in the CloudPulse Free plan?",
        source_doc="pricing.md",
        source_revision="v1",
        answer="The CloudPulse Free plan includes 100 daily requests.",
        sources=["pricing.md"],
        http_status=200,
        latency_ms=42.5,
        error=None,
        deterministic=sample_deterministic_result,
        semantic=sample_semantic_result,
        passed=True,
        score=0.975,
    )


@pytest.fixture
def sample_technical_metrics() -> TechnicalMetrics:
    """Return sample TechnicalMetrics."""
    return TechnicalMetrics(
        total_cases=1,
        passed_cases=1,
        failed_cases=0,
        error_count=0,
        error_rate=0.0,
        latency_p50_ms=42.5,
        latency_p95_ms=42.5,
        total_estimated_tokens=120,
    )


@pytest.fixture
def sample_run_report(
    sample_technical_metrics: TechnicalMetrics,
    sample_case_result: CaseResult,
) -> RunReport:
    """Return a sample RunReport."""
    return RunReport(
        run_id="run-v1-001",
        timestamp=datetime(2026, 11, 25, 16, 0, 0, tzinfo=UTC),
        dataset_name="cloudpulse",
        dataset_version="1.0.0",
        source_revision="v1",
        target_url="http://127.0.0.1:8000",
        llm_model="qwen2.5:7b",
        metrics=sample_technical_metrics,
        pass_rate=1.0,
        overall_score=0.975,
        results=[sample_case_result],
    )


@pytest.fixture
def sample_test_proposal() -> TestProposal:
    """Return a sample TestProposal."""
    return TestProposal(
        proposal_id="prop-001",
        source_file="pricing.md",
        section="Free Plan Limits",
        change_type="modified",
        source_revision="v2",
        question="How many daily requests are included in the CloudPulse Free plan?",
        expected_answer="The CloudPulse Free plan now includes 500 daily requests.",
        required_keywords=["500", "Free"],
        expected_sources=["pricing.md"],
        rationale="Free plan daily request quota increased from 100 to 500 in v2.",
        diff_excerpt="- 100 requests/day\n+ 500 requests/day",
    )
