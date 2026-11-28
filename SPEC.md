# DocGuard AI — Prototype Technical Specification (`SPEC.md`)

## 1. Objective & Scope

Build a reliable, end-to-end **local CLI prototype** of **DocGuard AI**: a regression-testing engine for documentation-grounded (RAG) AI assistants.

The prototype must prove the core loop end-to-end without premature infrastructure:
1. A local **demo RAG assistant** serving HTTP answers from versioned Markdown documentation (`v1` and `v2`), with explicit fault-injection modes to simulate regressions.
2. A **versioned test dataset** (15 reference questions) grounded in the demo documentation, including the flagship pricing change scenario (`100` -> `500` daily free-plan requests).
3. A **Python evaluation runner (`docguard`)** that queries an assistant over HTTP, runs deterministic assertions and local LLM-as-a-Judge semantic checks (via **Ollama**, targeting `qwen` models), captures technical metrics (latency p50/p95, errors, token estimates), and outputs a traceable JSON report.
4. A **baseline comparison engine** that compares two runs while explicitly distinguishing **true regressions** (on unchanged docs) from **legitimate documentation evolution** (when `source_revision` changed).
5. A **Git-diff test proposal generator** that inspects Markdown diffs between two local Git commits/directories and uses Ollama to propose human-reviewable candidate test cases.

### Explicit Non-Goals (Out of Scope for Prototype)
Do **not** implement any of the following in this prototype:
- Frontend / React / Tailwind dashboard or any web UI.
- Login, authentication, user accounts, RBAC, or multi-tenancy.
- PostgreSQL, SQLAlchemy, Alembic, pgvector, Redis, or Celery.
- GitHub OAuth Apps, GitHub API webhook servers, or GitHub Actions YAML workflows.
- Docker Compose orchestration, Kubernetes, LangGraph, or MCP servers.

---

## 2. Tech Stack & Runtime Requirements

- **Language:** Python 3.11+
- **Packaging & Tooling:** `pyproject.toml` (PEP 621), installable via `pip install -e ".[dev]"`
- **Core Dependencies:**
  - `pydantic>=2.7` (strict data contracts & JSON serialization)
  - `httpx>=0.27` (HTTP client for assistant connector and Ollama API)
  - `fastapi>=0.111` + `uvicorn>=0.30` (local demo RAG assistant HTTP server only)
  - `typer>=0.12` + `rich>=13.7` (CLI entrypoint and readable terminal output)
- **Dev & Verification Dependencies:**
  - `pytest>=8.2`, `pytest-httpx>=0.30` (or `httpx.MockTransport`), `ruff>=0.5`, `mypy>=1.10`
- **Local LLM Runtime:** **Ollama** HTTP API (`POST {OLLAMA_BASE_URL}/api/chat`, default `http://localhost:11434`), defaulting to model `qwen2.5:7b` (configurable via `DOCGUARD_OLLAMA_MODEL` or `--model`).
- **Offline Test Policy:**
  - All default automated tests (`pytest`) MUST pass **100% offline** without requiring a running Ollama daemon, by injecting a `FakeLLMProvider` and testing `OllamaProvider` wire serialization via `httpx.MockTransport`.
  - Live Ollama smoke tests MUST be marked with `@pytest.mark.live_ollama` and skipped unless `--live-ollama` (or `-m live_ollama`) is explicitly passed.
  - Assistant HTTP integration tests MUST spin up the real local `demo_assistant` ASGI/HTTP server (or `httpx.ASGITransport` / ephemeral localhost port) — do not mock away the demo assistant in E2E tests.

---

## 3. Repository Layout & Module Boundaries

Module boundaries are kept explicit and decoupled by responsibility:

```text
docguard/
├── SPEC.md
├── README.md
├── pyproject.toml
├── src/
│   └── docguard/
│       ├── __init__.py
│       ├── models/               # Pydantic schemas (Dataset, TestCase, RunReport, DiffReport, TestProposal)
│       │   ├── __init__.py
│       │   ├── dataset.py
│       │   ├── report.py
│       │   └── proposal.py
│       ├── connector/            # Safe HTTP assistant client + SSRF URL validator
│       │   ├── __init__.py
│       │   ├── security.py
│       │   └── http_client.py
│       ├── llm/                  # Pluggable LLM interface + Ollama (Qwen) + Fake provider
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── ollama.py
│       │   └── fake.py
│       ├── evaluators/           # Deterministic assertions + semantic LLM judge + scoring
│       │   ├── __init__.py
│       │   ├── deterministic.py
│       │   ├── semantic.py
│       │   └── metrics.py
│       ├── engine/               # Runner orchestration + baseline comparator
│       │   ├── __init__.py
│       │   ├── runner.py
│       │   └── comparator.py
│       ├── proposals/            # Git/directory Markdown diff parser + test proposal generator
│       │   ├── __init__.py
│       │   ├── doc_diff.py
│       │   └── generator.py
│       └── cli/                  # Typer CLI commands (`run`, `compare`, `propose`, `demo`)
│           ├── __init__.py
│           └── main.py
├── demo_assistant/               # Self-contained demo RAG assistant + v1/v2 sample docs
│   ├── __init__.py
│   ├── app.py                    # FastAPI app (`POST /ask`, `GET /health`)
│   ├── retriever.py              # Lightweight deterministic lexical/BM25 chunk retriever
│   ├── generator.py              # Template (offline deterministic) & Ollama answer modes
│   └── docs/
│       ├── v1/                   # Initial product docs (e.g., 100 req/day free plan)
│       └── v2/                   # Updated product docs (e.g., 500 req/day free plan, etc.)
├── datasets/                     # Versioned JSON datasets for demo docs
│   ├── cloudpulse_v1.json        # 15 test cases aligned with docs/v1
│   └── cloudpulse_v2.json        # 15 test cases aligned with docs/v2 (updated revisions where changed)
├── scripts/
│   └── run_e2e_demo.py           # Reproducible end-to-end demo proving regression detection
└── tests/
    ├── conftest.py
    ├── unit/
    │   ├── test_models.py
    │   ├── test_security_ssrf.py
    │   ├── test_deterministic_eval.py
    │   ├── test_ollama_provider.py
    │   ├── test_semantic_eval.py
    │   ├── test_comparator.py
    │   └── test_doc_diff_and_proposals.py
    ├── integration/
    │   ├── test_demo_assistant.py
    │   ├── test_runner_e2e.py
    │   └── test_live_ollama.py   # Marked @pytest.mark.live_ollama
    └── e2e/                      # Multi-tier end-to-end verification suite
```
