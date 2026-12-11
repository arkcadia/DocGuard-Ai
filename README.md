# DocGuard AI

DocGuard AI is a local CLI regression-testing engine and evaluation workbench for documentation-grounded (RAG) AI assistants. It pairs a deterministic + LLM-as-a-Judge evaluation runner with a baseline comparator that distinguishes **true regressions** (failures on unchanged documentation) from **legitimate documentation evolution** (changes accompanied by a `source_revision` bump), a Markdown-diff test proposal generator, and a local eval comparison UI with standalone offline HTML exports.

![DocGuard AI — Eval Comparison UI (Plain View, Light)](docs/assets/ui-plain-light.png)

---

## Quick Start (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Verify the CLI and launch the interactive eval dashboard with preloaded offline CloudPulse runs (`v1 clean`, `v2 clean`, and `v2 stale_pricing`):

```bash
docguard --help
docguard ui --open
```

Or run the one-shot offline CLI showcase directly in the terminal:

```bash
docguard demo
```

---

## Architecture Overview

1. **Demo RAG Assistant (`demo_assistant/`)**: Local FastAPI service (`GET /health`, `POST /ask`) backed by a lexical/BM25 Markdown retriever over versioned CloudPulse docs (`v1` vs `v2`, including the flagship Free plan quota increase from `100` to `500` daily requests and webhook retry updates), template and Ollama answer synthesis, and explicit fault-injection modes.
2. **Versioned Datasets (`datasets/`)**: `cloudpulse_v1.json` and `cloudpulse_v2.json` (15 reference test cases each).
3. **Evaluation Engine (`src/docguard/`)**:
   - `connector/`: SSRF-hardened HTTP client (`SafeAssistantClient`, blocking private/link-local/metadata IPs and redirects, with explicit `--allow-localhost` opt-in).
   - `evaluators/`: Deterministic checks (keywords, forbidden phrases, regex, citations, HTTP status, empty answer, latency) + semantic LLM-as-a-Judge (`OllamaProvider` or offline `FakeLLMProvider`) + technical metrics (`p50`/`p95` latency, error rate, estimated tokens).
   - `engine/`: `run_evaluation` producing `RunReport` JSON and `compare_reports` producing `DiffReport` JSON (`TRUE_REGRESSION` vs `DOC_EVOLUTION`).
   - `proposals/`: Directory and Git commit-to-commit Markdown diff parsers producing human-reviewable `ProposalBatch` JSON.
   - `reporters/`: GitHub-flavored Markdown CI & PR summary renderers (`--markdown-out`).
   - `ui/`: Local FastAPI eval comparison UI (`analytics.py`, `server.py`, `store.py`, `export.py`, `templates/dashboard.html`) with **Plain View ↔ Expert Diagnostics** progressive disclosure, multi-run Compare Matrix, filtered CSV/JSON exports, and XSS-safe standalone single-file HTML exports (`--html-out`).
   - `cli/`: Typer + Rich CLI (`docguard run`, `compare`, `propose`, `apply-proposals`, `demo`, `ui`).

---

## Eval Comparison UI (`docguard ui`) & HTML Exports

`docguard ui` launches a self-contained local eval workbench (`http://127.0.0.1:8765` by default) designed for both quick triage and deep debugging:

- **Dual-audience progressive disclosure (`Plain View` ↔ `Expert Diagnostics`):**
  - **Plain View**: Plain-English root-cause diagnosis, question context, highlighted Baseline vs. Candidate answer diff, and recommended next step.
  - **Expert Diagnostics**: 6-cell telemetry grid (`Deterministic`, `Semantic`, `Combined`, `HTTP`, `Latency`, `Tokens`), failing-first assertion breakdown, LLM judge reasoning, retrieved source citations, copyable CLI reproduction command, and raw JSON (`case_diff` + `case_result`).
- **Top-level analytics & filtering**: Inline `Candidate vs. Baseline` selector and `±threshold` switcher, CI gate status (`Exit 0` / `Exit 1`), pass-rate ratio bar, 5-bin score distribution histogram, evaluator averages, latency & run-history sparkline, clickable per-document health filter (`Docs:`), failure-cause filters, and full-text search.
- **Built-in Live Workbench**: Trigger offline CloudPulse fault-injection runs, run evaluations against custom HTTP endpoints (enforcing `SafeAssistantClient` SSRF checks), upload existing `RunReport` JSON files, review/edit/apply `v1 → v2` doc proposals into a downloadable updated `Dataset` JSON, compare 2+ runs side-by-side in the **Matrix** view, and export filtered CSV/JSON or self-contained offline HTML reports.
- **Keyboard shortcuts & deep-link URL options**:
  - `j` / `k` or `↓` / `↑` — step through evaluation rows
  - `e` — toggle `Plain View` ↔ `Expert Diagnostics`
  - `Esc` — close modal or case inspector
  - Query params (synced automatically): `?theme=light|dark`, `?lens=expert`, `?view=matrix`, `?case=cp-01`

![DocGuard AI — Eval Comparison UI (Expert Diagnostics, Dark)](docs/assets/ui-expert-dark.png)

### Launching `docguard ui`

```bash
# Preload offline CloudPulse v1/v2 showcase runs and open browser
docguard ui --open

# Compare two specific RunReport JSON files
docguard ui --baseline reports/v2_clean.json --candidate reports/v2_stale.json

# Load a directory of historical RunReport JSON files into the run switcher & trend sparkline
docguard ui --reports-dir reports/ --port 8765

# Persist UI-executed and uploaded runs across restarts in .docguard/runs/
docguard ui --persist --open
```

Options: `--host` (default `127.0.0.1`), `--port` / `-p` (default `8765`), `--baseline` / `-b`, `--candidate` / `-c`, `--reports-dir`, `--store-dir`, `--persist/--no-persist`, `--threshold` (default `0.15`), `--demo/--no-demo`, `--open/--no-open`.

### Standalone Offline HTML & GitHub Markdown Reports (`--html-out`, `--markdown-out`)

Export any CLI run or comparison as a single, zero-server HTML file or a GitHub-flavored Markdown PR/CI summary:

```bash
docguard run -d datasets/cloudpulse_v2.json -t http://127.0.0.1:8000 --allow-localhost --fake-llm \
  --html-out reports/run.html --markdown-out reports/run.md
docguard compare -b reports/v2_clean.json -c reports/v2_stale.json \
  --html-out reports/diff.html --markdown-out reports/diff.md
```

For GitHub Actions CI pipelines, use the bundled composite action `.github/actions/docguard-compare` to compare reports, append the Markdown summary to `$GITHUB_STEP_SUMMARY`, and enforce exit code `1` on true regressions:

```yaml
- uses: ./.github/actions/docguard-compare
  with:
    baseline: reports/baseline.json
    candidate: reports/candidate.json
    threshold: "0.15"
    html-out: reports/docguard-report.html
    markdown-out: reports/docguard-summary.md
```

---

## Demo Assistant (`demo_assistant`) & Fault Modes

CloudPulse documentation ships in two versions under `demo_assistant/docs/`:
- `v1`: Free plan includes **100** daily API requests; webhooks retry after **5-second** delay up to **3 attempts**.
- `v2`: Free plan includes **500** daily API requests; webhooks retry after **10-second** delay up to **5 attempts** with `X-CloudPulse-Delivery-Attempt`.

Supported fault-injection modes (set via `docguard demo --serve --fault-mode <mode>`, `DEMO_ASSISTANT_FAULT_MODE`, JSON `fault_mode`, or `X-Fault-Mode` header):
- `none`: Normal grounded answers.
- `stale_pricing`: Returns the outdated `100` daily requests answer on Free-plan queries even when serving `v2` docs.
- `wrong_fact`: Returns fabricated erroneous claims.
- `missing_citation`: Returns an answer with empty `sources`.
- `empty_answer`: Returns `""` as the answer text.
- `high_latency`: Sleeps for the configured delay (`--latency-ms` / `DEMO_ASSISTANT_LATENCY_MS`) before answering.
- `http_500`: Returns HTTP `500` error.

---

## CLI Usage (`docguard`)

### 1. `docguard demo` — Serve the demo assistant or run an offline showcase

Run the one-shot offline showcase (default `--no-serve --fake-llm`, demonstrating both `DOC_EVOLUTION` and `TRUE_REGRESSION`):

```bash
docguard demo
```

Or serve the FastAPI `demo_assistant` HTTP server directly:

```bash
docguard demo --serve --docs-version v2 --fault-mode none --host 127.0.0.1 --port 8000
```

Options: `--serve/--no-serve`, `--docs-version`, `--fault-mode`, `--generator-mode`, `--host`, `--port` (`-p`), `--latency-ms`, `--fake-llm/--no-fake-llm`.

### 2. `docguard run` — Evaluate a dataset against an HTTP assistant

```bash
# Offline deterministic + FakeLLMProvider semantic run against local demo_assistant
docguard run \
  --dataset datasets/cloudpulse_v2.json \
  --target http://127.0.0.1:8000 \
  --allow-localhost \
  --fake-llm \
  --output reports/v2_clean.json \
  --html-out reports/v2_clean.html

# Deterministic-only run (skip semantic judge)
docguard run -d datasets/cloudpulse_v1.json -t http://127.0.0.1:8000 --allow-localhost --no-semantic -o reports/v1_det.json

# Live Ollama judge run (uses DOCGUARD_OLLAMA_MODEL or --model, default qwen2.5:7b)
docguard run -d datasets/cloudpulse_v2.json -t http://127.0.0.1:8000 --allow-localhost --model qwen2.5:7b -o reports/v2_live.json

# Concurrent run with 3 repeated trials per case for flake detection
docguard run -d datasets/cloudpulse_v2.json --config docguard.toml --concurrency 4 --trials 3 -o reports/v2_trials.json
```

Example `docguard.toml` (supports `"docguard"`, `"openai_chat"`, or `"custom"` dot-path response extraction and env-var auth — secrets are never written into config files or reports):

```toml
target_url = "https://assistant.example.com"

[adapter]
preset = "openai_chat"
extra_body = { model = "rag-prod" }
api_key_env = "ASSISTANT_API_KEY"

[judge]
provider = "openai_compat"          # ollama | openai_compat | fake
model = "gpt-4o-mini"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"

[runner]
concurrency = 4
timeout = 15.0
```

`docguard run` exits `0` when evaluation finishes (even if individual test cases fail) and writes `RunReport` JSON to `--output` (and optionally a standalone HTML report to `--html-out`). Invalid inputs, SSRF rejections, or configuration errors exit non-zero (`2`).

### 3. `docguard compare` — Compare baseline vs. candidate reports

```bash
docguard compare \
  --baseline reports/v1_clean.json \
  --candidate reports/v2_clean.json \
  --threshold 0.15 \
  --output reports/diff.json \
  --html-out reports/diff.html
```

Exit codes:
- `0` when `has_true_regression` is `False` (including when `DOC_EVOLUTION` or non-blocking `FLAKY` cases occur).
- `1` when `has_true_regression` is `True` (pass-to-fail or score drop exceeding `--threshold` on unchanged `source_revision`, or flaky multi-trial cases when `--fail-on-flaky` is enabled).
- `2` on invalid input files or threshold errors.

### 4. `docguard propose` — Generate candidate test proposals from Markdown diffs

Directory diff:

```bash
docguard propose \
  --base-dir demo_assistant/docs/v1 \
  --head-dir demo_assistant/docs/v2 \
  --source-revision v2 \
  --fake-llm \
  --output reports/proposals.json
```

Git commit-to-commit diff:

```bash
docguard propose \
  --repo . \
  --base-ref v1 \
  --head-ref v2 \
  --source-revision v2 \
  --output reports/git_proposals.json
```

### 5. `docguard apply-proposals` — Apply reviewed proposals to a dataset

Merge approved proposals from `docguard propose` into an updated versioned `Dataset` JSON (or review, edit, and download directly in the `Doc Proposals` modal of `docguard ui`):

```bash
docguard apply-proposals \
  --dataset datasets/cloudpulse_v1.json \
  --proposals reports/proposals.json \
  --version 2.1 \
  --output datasets/cloudpulse_v2_updated.json

# Or selectively approve/reject by proposal ID or update atomically in place:
docguard apply-proposals -d datasets/cloudpulse_v1.json -p reports/proposals.json --only prop-pricing-001 --in-place
```

### 6. `docguard ui` — Launch the local eval comparison UI

See [Eval Comparison UI (`docguard ui`) & HTML Exports](#eval-comparison-ui-docguard-ui--html-exports) above for full options, shortcuts, and standalone export commands.

---

## Reproducible End-to-End Demo (`scripts/run_e2e_demo.py`)

Run the self-contained offline end-to-end demonstration:

```bash
.venv/bin/python scripts/run_e2e_demo.py
```

The script boots ephemeral `demo_assistant` HTTP servers on `127.0.0.1`, exercises `SafeAssistantClient`, `run_evaluation`, `compare_reports`, `diff_directories`, and `generate_proposals` completely offline, and verifies:
1. Legitimate documentation evolution (`v1 -> v2`, `100 -> 500` daily Free requests, `has_true_regression=False`).
2. True regression detection (`v2` clean vs `v2` `stale_pricing`, `has_true_regression=True`).
3. Candidate test proposal generation from `v1 -> v2` Markdown diffs.

---

## Testing & Static Verification

### Offline Automated Test Suite (Default)

All default unit and integration tests run **100% offline** with no Ollama daemon required (live Ollama smoke tests are skipped automatically):

```bash
.venv/bin/pytest
```

### Live Ollama Smoke Tests (`--live-ollama`)

To run the `@pytest.mark.live_ollama` smoke tests in `tests/integration/test_live_ollama.py` against a local Ollama daemon:

```bash
ollama pull qwen2.5:7b
# Optional overrides:
# export OLLAMA_BASE_URL=http://localhost:11434
# export DOCGUARD_OLLAMA_MODEL=qwen2.5:7b

.venv/bin/pytest --live-ollama tests/integration/test_live_ollama.py
# Or select by marker:
.venv/bin/pytest -m live_ollama tests/integration/test_live_ollama.py
```

### Linting & Type Checking

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/mypy --strict scripts/run_e2e_demo.py
```

---

## Design Scope

DocGuard AI is intentionally designed as a lightweight, self-contained local tool with zero external infrastructure requirements:
- **No database or cloud lock-in**: Datasets, run reports, diff reports, and test proposals are plain Pydantic-validated JSON files that work directly in local workflows and CI pipelines.
- **Offline-first & local-model friendly**: Works completely offline using deterministic assertions + `FakeLLMProvider`, or with local models via Ollama (`qwen2.5:7b`).
- **Focused scope**: Runs entirely locally with no database, auth/multi-tenancy layer, or external vector store — pairing the core CLI engine with a self-contained local eval analytics UI (`docguard ui`) and standalone offline HTML exports (`--html-out`).

---

## License

MIT — see [LICENSE](LICENSE).
