# DocGuard AI — Technical Design & Specification

## 1. Problem & Motivation

Testing documentation-grounded (RAG) assistants in CI has a recurring failure mode: when product documentation changes (for example, increasing a free-tier API quota from 100 to 500 requests/day), naive regression tests treat expected answer updates as failures — while silent stale-retrieval or hallucination bugs go unnoticed when documentation has *not* changed.

**DocGuard AI** is a local Python CLI engine and eval comparison workbench designed to solve that complete loop end-to-end:

1. **Demo RAG Assistant (`demo_assistant/`)**: A self-contained FastAPI service (`GET /health`, `POST /ask`) serving versioned Markdown docs (`v1` and `v2`) via a deterministic Okapi BM25 retriever, with template or Ollama answer synthesis and explicit fault-injection modes (`stale_pricing`, `wrong_fact`, `missing_citation`, `empty_answer`, `high_latency`, `http_500`).
2. **Versioned Datasets (`datasets/`)**: Two 15-case JSON evaluation suites (`cloudpulse_v1.json` and `cloudpulse_v2.json`) aligned with the demo docs, including the `100 -> 500` Free-plan quota update and webhook retry changes.
3. **Evaluation Runner & Configurable Adapters (`src/docguard/`)**:
   - Queries assistants over `SafeAssistantClient` (SSRF-validated HTTP client with `docguard.toml` / `docguard.json` adapter presets: `docguard`, `openai_chat`, and `custom` dot-path extractors + env-var auth).
   - Executes deterministic assertions, split RAG grounding diagnostics (retrieval recall/precision vs. answer faithfulness & unsupported numeric claims), optional LLM-as-a-Judge semantic checks (`OllamaProvider`, `OpenAICompatibleProvider`, or offline `FakeLLMProvider`), bounded concurrent execution (`--concurrency`), and multi-trial flake detection (`--trials`).
   - Writes typed `RunReport` JSON, standalone offline HTML reports (`--html-out`), and GitHub-flavored Markdown summaries (`--markdown-out`).
4. **Revision-Aware Comparator (`engine/comparator.py`)**: Compares baseline vs. candidate `RunReport` files and distinguishes **true regressions** (`TRUE_REGRESSION`, exiting `1` in CI), **documentation evolution** (`DOC_EVOLUTION`, exiting `0`), and **flaky multi-trial variance** (`FLAKY`, non-blocking by default or exit `1` with `--fail-on-flaky`).
5. **Markdown-Diff Proposal & Apply Loop (`proposals/`)**: Diffs local directories or Git commits/refs into human-reviewable `ProposalBatch` items (`docguard propose`), and applies reviewed decisions into updated versioned `Dataset` JSON files (`docguard apply-proposals` or interactively inside `docguard ui`).
6. **Local Eval Comparison UI (`ui/`)**: Self-contained FastAPI dashboard (`docguard ui`) with **Plain View ↔ Expert Diagnostics** progressive disclosure, multi-run Compare Matrix, filtered CSV/JSON exports, deep-linkable URLs, optional file-backed run persistence (`LocalRunStore`), and XSS-safe standalone HTML exports.

---

## 2. Tech Stack & Testing Strategy

- **Language & Packaging:** Python 3.11+, PEP 621 `pyproject.toml`, installable with `pip install -e ".[dev]"`. Uses Python stdlib (`tomllib`, `concurrent.futures`, `statistics`, `csv`) to keep runtime dependencies minimal.
- **Core Libraries:**
  - `pydantic>=2.7` — strict typed schemas (`allow_inf_nan=False`) and JSON serialization
  - `httpx>=0.27` — HTTP client for assistant targets, Ollama `/api/chat`, and OpenAI-compatible `/chat/completions`
  - `fastapi>=0.111` + `uvicorn>=0.30` — self-contained demo RAG server and local eval UI server
  - `typer>=0.12` + `rich>=13.7` — CLI interface and terminal tables
- **Tooling & CI:** `pytest`, `ruff` (lint + format), `mypy` (`strict = true`), and GitHub Actions CI (`.github/workflows/ci.yml` across Python 3.11 & 3.12 + reusable `.github/actions/docguard-compare`).
- **Offline-First Testing:**
  - All default unit and integration tests run 100% offline using `FakeLLMProvider`, `httpx.MockTransport`, FastAPI `TestClient`, and ephemeral local `demo_assistant` servers.
  - Live Ollama smoke tests are marked `@pytest.mark.live_ollama` and skipped unless `--live-ollama` or `-m live_ollama` is explicitly passed.

---

## 3. Repository Layout

```text
docguard/
├── .github/
│   ├── workflows/ci.yml               # Python 3.11/3.12 lint, format, strict mypy, pytest, e2e smoke
│   └── actions/docguard-compare/      # Reusable composite GitHub Action for PR/CI gates
├── SPEC.md
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/assets/                       # README UI preview screenshots (Light & Dark)
├── src/
│   └── docguard/
│       ├── __init__.py
│       ├── config.py                  # docguard.toml / docguard.json adapter, judge & runner config
│       ├── models/                    # Pydantic schemas (Dataset, RunReport, DiffReport, RAGDiagnostics, TrialSummary, ProposalBatch)
│       ├── connector/                 # SSRF-validated HTTP assistant client + adapter presets
│       ├── llm/                       # Pluggable LLMProvider ABC + Ollama + OpenAI-compatible + Fake
│       ├── evaluators/                # Deterministic checks, split retrieval/faithfulness, semantic judge, metrics
│       ├── engine/                    # Concurrent/multi-trial runner + revision/flake-aware comparator
│       ├── proposals/                 # Directory/Git Markdown diff parser, proposal generator, dataset applier
│       ├── reporters/                 # GitHub-flavored Markdown CI/PR summary renderer
│       ├── ui/                        # Analytics diagnosis engine, FastAPI UI server, LocalRunStore, static HTML exporter, dashboard.html
│       └── cli/                       # Typer + Rich CLI (`run`, `compare`, `propose`, `apply-proposals`, `demo`, `ui`)
├── demo_assistant/                    # Self-contained demo RAG assistant + v1/v2 CloudPulse docs
├── datasets/                          # Versioned JSON evaluation datasets
├── scripts/
│   └── run_e2e_demo.py                # Self-contained offline end-to-end demonstration
└── tests/
    ├── unit/                          # Strict offline unit tests for every module
    └── integration/                   # Offline CLI, demo server, runner E2E, UI server + optional live_ollama
```

---

## 4. Design Tradeoffs & Security Invariants

To keep the project focused, reproducible, and safe to run locally or in CI with zero external infrastructure:

- **Plain JSON artifacts & optional local folder store** instead of a hosted database or multi-tenant auth service — reports (`RunReport`, `DiffReport`, `ProposalBatch`), datasets, and persisted UI runs (`.docguard/runs/`) are validated JSON files that fit directly into version control and CI pipelines.
- **Deterministic BM25 demo retriever** instead of an external vector database — guarantees reproducible retrieval rankings in tests and demos without cloud API keys.
- **SSRF validation by default** — blocks non-HTTP(S) schemes, embedded credentials, private/link-local/metadata IPs, and HTTP redirects across both `SafeAssistantClient` and `OpenAICompatibleProvider`, requiring explicit `allow_localhost=True` opt-in for local servers.
- **Zero plaintext secrets in config or artifacts** — adapter and judge configs reference environment variable names (`api_key_env`), reject secret headers in `static_headers`, and never serialize tokens into reports or HTML exports.
