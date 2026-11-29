# DocGuard AI — Technical Design & Specification

## 1. Problem & Motivation

Testing documentation-grounded (RAG) assistants in CI has a recurring failure mode: when product documentation changes (for example, increasing a free-tier API quota from 100 to 500 requests/day), naive regression tests treat expected answer updates as failures — while silent stale-retrieval bugs go unnoticed when documentation has *not* changed.

**DocGuard AI** is a local Python CLI engine designed to solve that core loop end-to-end:

1. **Demo RAG Assistant (`demo_assistant/`)**: A self-contained FastAPI service (`GET /health`, `POST /ask`) serving versioned Markdown docs (`v1` and `v2`) via a deterministic Okapi BM25 retriever, with template or Ollama answer synthesis and explicit fault-injection modes (`stale_pricing`, `wrong_fact`, `missing_citation`, `empty_answer`, `high_latency`, `http_500`).
2. **Versioned Datasets (`datasets/`)**: Two 15-case JSON evaluation suites (`cloudpulse_v1.json` and `cloudpulse_v2.json`) aligned with the demo docs, including the `100 -> 500` Free-plan quota update and webhook retry changes.
3. **Evaluation Runner (`src/docguard/`)**: Queries an assistant over an SSRF-validated HTTP client, runs deterministic assertions (keywords, forbidden terms, regex, citations, latency budget) plus optional local LLM-as-a-Judge semantic checks (Ollama `qwen2.5:7b` or offline `FakeLLMProvider`), collects latency (`p50`/`p95`), error rate, and token estimates, and writes a typed `RunReport` JSON.
4. **Revision-Aware Comparator (`engine/comparator.py`)**: Compares baseline vs. candidate `RunReport` files and distinguishes **true regressions** (failures or score drops on an unchanged `source_revision`, exiting `1` in CI) from **documentation evolution** (changes accompanied by a `source_revision` bump, exiting `0`).
5. **Markdown-Diff Proposal Generator (`proposals/`)**: Diffs two local directories or Git commits/refs to produce human-reviewable `ProposalBatch` candidate test cases.

---

## 2. Tech Stack & Testing Strategy

- **Language & Packaging:** Python 3.11+, PEP 621 `pyproject.toml`, installable with `pip install -e ".[dev]"`.
- **Core Libraries:**
  - `pydantic>=2.7` — strict typed schemas and JSON serialization
  - `httpx>=0.27` — HTTP client for assistant targets and Ollama `/api/chat`
  - `fastapi>=0.111` + `uvicorn>=0.30` — self-contained local demo RAG server
  - `typer>=0.12` + `rich>=13.7` — CLI interface and terminal tables
- **Tooling:** `pytest`, `ruff` (lint + format), and `mypy` (`strict = true`).
- **Local LLM Runtime:** Ollama HTTP API (`POST {OLLAMA_BASE_URL}/api/chat`, default `http://localhost:11434`, model `qwen2.5:7b`, overridable via `DOCGUARD_OLLAMA_MODEL` or `--model`).
- **Offline-First Testing:**
  - All default unit and integration tests run 100% offline using `FakeLLMProvider`, `httpx.MockTransport`, and ephemeral local `demo_assistant` servers.
  - Live Ollama smoke tests are marked `@pytest.mark.live_ollama` and skipped unless `--live-ollama` or `-m live_ollama` is explicitly passed.

---

## 3. Repository Layout

```text
docguard/
├── SPEC.md
├── README.md
├── LICENSE
├── pyproject.toml
├── src/
│   └── docguard/
│       ├── __init__.py
│       ├── models/               # Pydantic schemas (Dataset, TestCase, RunReport, DiffReport, TestProposal)
│       │   ├── __init__.py
│       │   ├── dataset.py
│       │   ├── report.py
│       │   └── proposal.py
│       ├── connector/            # SSRF-validated HTTP assistant client
│       │   ├── __init__.py
│       │   ├── security.py
│       │   └── http_client.py
│       ├── llm/                  # Pluggable LLMProvider ABC + Ollama + Fake provider
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── ollama.py
│       │   └── fake.py
│       ├── evaluators/           # Deterministic assertions, semantic LLM judge, technical metrics
│       │   ├── __init__.py
│       │   ├── deterministic.py
│       │   ├── semantic.py
│       │   └── metrics.py
│       ├── engine/               # Evaluation runner + baseline comparator
│       │   ├── __init__.py
│       │   ├── runner.py
│       │   └── comparator.py
│       ├── proposals/            # Directory/Git Markdown diff parser + test proposal generator
│       │   ├── __init__.py
│       │   ├── doc_diff.py
│       │   └── generator.py
│       └── cli/                  # Typer + Rich CLI (`run`, `compare`, `propose`, `demo`)
│           ├── __init__.py
│           └── main.py
├── demo_assistant/               # Self-contained demo RAG assistant + v1/v2 CloudPulse docs
│   ├── __init__.py
│   ├── app.py                    # FastAPI app (`POST /ask`, `GET /health`)
│   ├── retriever.py              # Deterministic Markdown chunker + Okapi BM25 retriever
│   ├── generator.py              # Template & Ollama synthesis + fault-injection modes
│   └── docs/
│       ├── v1/                   # Initial docs (100 req/day Free plan, 5s/3 webhook retries)
│       └── v2/                   # Updated docs (500 req/day Free plan, 10s/5 webhook retries)
├── datasets/                     # Versioned JSON evaluation datasets
│   ├── cloudpulse_v1.json
│   └── cloudpulse_v2.json
├── scripts/
│   └── run_e2e_demo.py           # Self-contained offline end-to-end demonstration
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
    └── integration/
        ├── test_cli.py
        ├── test_demo_assistant.py
        ├── test_runner_e2e.py
        └── test_live_ollama.py   # Marked @pytest.mark.live_ollama
```

---

## 4. Design Tradeoffs & Scope

To keep the project focused, reproducible, and easy to run locally with zero external infrastructure:

- **Local CLI & JSON artifacts** instead of a web dashboard, user auth layer, or hosted database — reports (`RunReport`, `DiffReport`, `ProposalBatch`) are plain JSON files that fit directly into version control and CI pipelines.
- **Deterministic BM25 demo retriever** instead of an external vector database — guarantees reproducible retrieval rankings in tests and demos without needing pgvector or cloud API keys.
- **SSRF validation by default** — blocks non-HTTP(S) schemes, embedded credentials, private/link-local/metadata IPs, and HTTP redirects, requiring explicit `--allow-localhost` opt-in for local development servers.
