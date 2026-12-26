# TraceLab v2.0

[![CI](https://github.com/dslthu/trace-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/dslthu/trace-lab/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Workbench-GitHub%20Pages-059669.svg)](https://dslthu.github.io/trace-lab/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-2563eb.svg)](backend/requirements.txt)
[![React 18 + TypeScript](https://img.shields.io/badge/frontend-React%2018%20%2B%20TypeScript-0f766e.svg)](frontend/package.json)
[![Pytest 64 Passed](https://img.shields.io/badge/pytest-64%20passed-16a34a.svg)](backend/tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-334155.svg)](LICENSE)

**TraceLab** is a full-stack **Agent Trajectory Observability, Paired Statistical Regression (`TRACE` AAAI 2027), KV-Prefix Cache Diagnostics & GRPO Post-Training Rollout Platform** built for the Agent Development Life Cycle (ADLC).

> **Interactive Serverless Demo:** Browse the preloaded SWE-bench paired cohort, KV prefix-break diagnostics, TRACE statistical comparison table, and `verl` GRPO rollout exports live at **[dslthu.github.io/trace-lab](https://dslthu.github.io/trace-lab/)**.

Binary pass/fail benchmarks rarely explain *why* a tool-using coding agent regressed—or *where* a passing scaffold burned 3× its uncached prefill compute by mutating prompt prefixes mid-loop. TraceLab normalizes heterogeneous agent event logs into a canonical `AgentTrace` schema, diagnoses causal working-set and KV-cache failure modes, runs exact nonparametric paired cohort inference grounded in **[TRACE (AAAI 2027)](https://github.com/dslthu/TRACE)**, and exports anti-reward-hacking **PBRS + GRPO `loss_mask`** datasets for post-training frameworks (`verl` / `OpenRLHF`).

![TraceLab Trajectory & Unified Diff Inspector](docs/assets/trajectory-inspector.png)

---

## What's New in v2.0

1. **`TRACE` (AAAI 2027) Paired Statistical Regression Engine (`paired_stats.py` + `POST /suites/compare` + CLI Gate)**:
   - Computes paired closed-loop contrast $\tau_{\text{loop}}$, static-to-loop transfer gap $G = \tau_{\text{loop}} - \tau_{\text{static}}$, exact **4-term composition-shift decomposition** ($|(G_{\text{marginal}} - G_{\text{fixed}}) - \Sigma_D| < 10^{-12}$ when runs crash or time out unevenly), **GCD-compressed exact DP sign-flip $p$-values**, **Holm-Bonferroni step-down** adjustment, and **95% paired task-bootstrap CIs**.
   - Ships with a 12-trajectory **SWE-bench Verified style paired cohort** comparing page-aligned anchor retention vs. sliding-window truncation across `astropy`, `django`, `scikit-learn`, `pytest`, `pydantic`, and `sympy`.
2. **Causal Working-Set, Period-$k$ Oscillation & Multi-Turn KV-Prefix Break Diagnostics (`evaluator.py`)**:
   - **Per-file causal read $\to$ edit provenance**: catches blind edits to unread target files even after reading unrelated files like `README.md`, and quantifies **Dead Context Waste Ratio** (`dead_context_ratio`).
   - **Generalized period-$k \in [1, 4]$ cycle detector**: catches multi-step `edit -> failing pytest (same error signature) -> edit` oscillation loops while avoiding false positives on progressive debugging.
   - **KV-Prefix Cache Telemetry**: tracks `prefix_cache_hit_rate`, `token_amplification_factor`, and pinpoints step-level `prefix_break_events` (`mid_history_truncation`, `dynamic_prompt_injection`, `tool_schema_mutation`, `kv_cache_eviction_or_miss`).
3. **Anti-Reward-Hacking PBRS + `verl` GRPO Masked Rollout Exporter (`rl_dataset.py`)**:
   - Replaces naive additive test rewards with **Potential-Based Reward Shaping (Ng et al., 1999)**: $r_t = \gamma \Phi(s_{t+1}) - \Phi(s_t) - c_{\text{step}}$ where $\Phi(s_t) = \max_{\tau \le t}\text{pass\_rate}(\tau)$, provably eliminating infinite `pytest` farming.
   - Exports **GRPO group-normalized advantages** ($\hat{A}_i = (R_i - \mu_G)/(\sigma_G + \epsilon)$, $\sum_{i \in G} \hat{A}_i = 0$) with multi-turn **`verl` segment `loss_mask`** (`1` on assistant reasoning/tool calls, `0` on system/user/environment observations).
4. **SQLite-WAL Hot-Index + Compressed Cold-Blob Store (`trace_store.py`)**:
   - Separates indexed `trace_summaries` columns from `zlib`-compressed `trace_blobs` under `PRAGMA journal_mode=WAL` with atomic `os.replace` writes, reducing `GET /runs` and `/analytics/summary` rollups to millisecond indexed SQL queries with automatic legacy JSON migration.

---

## Workbench Views

### Candidate vs. Baseline Regression Analysis
![Regression Comparison](docs/assets/regression-compare.png)

### RL Rollout Transition Builder & NDJSON Export
![RL Rollout Transition Builder](docs/assets/rl-rollout-export.png)

### Multi-Scaffold Trajectory Ingestion (OpenHands / OpenAI / Canonical)
![Import External Trajectory](docs/assets/trace-ingest-modal.png)

---

## Architecture

```text
  OpenHands JSONL ──┐
  OpenAI Tool Logs ─┼─► Ingestion / AgentAdapter ─► CoT Redaction & Canonical AgentTrace
  Sandbox / Suites ─┘                                             │
                       ┌──────────────────────────┬───────────────┴──────────────┬────────────────────────┐
                       ▼                          ▼                              ▼                        ▼
             Causal & KV Evaluator      SQLite-WAL Trace Store         TRACE Paired Suite Engine   PBRS & GRPO Builder
           (Per-File Working Set,     (Indexed trace_summaries +     (tau_loop, Transfer Gap G,   (Potential Phi(s),
            Period-k Cycles, Prefix    zlib Cold Blobs + SQL OLAP)    4-Term Shift, Exact DP p)    verl loss_mask=1/0)
               Break Root Cause)                  │                              │                        │
                       └──────────────────────────┴───────────────┬──────────────┴────────────────────────┘
                                                                  ▼
                                                   FastAPI REST Service & CLI Gate
                                                                  │
                                                                  ▼
                                        React 18 + TypeScript Workbench (Live + GitHub Pages)
```

For deep-dive specifications, see:
- [Architecture & Adapter Extension Guide](docs/architecture.md)
- [Telemetry Sanitization, CoT Redaction & Sandbox Isolation](docs/telemetry_and_redaction.md)

---

## Quick Start

### Option 1: Local Development (Python + Node.js)

**1. Run the 64-test verification suite & start FastAPI (`http://localhost:8000`)**

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m pytest backend/tests -v
.venv/bin/uvicorn backend.app.main:app --reload --port 8000
```

**2. Start the React + Vite workbench (`http://localhost:5173`)**

```bash
cd frontend
npm install
npm run dev
```

### Option 2: CLI Regression Gate & GRPO Dataset Export (CI / Post-Training)

```bash
# Run TRACE paired statistical comparison & emit GitHub PR Markdown report (exits 1 if regression gate fails)
PYTHONPATH=backend .venv/bin/python -m app.cli compare --markdown

# Export verl-compatible GRPO group-normalized rollouts with assistant/environment loss_mask
PYTHONPATH=backend .venv/bin/python -m app.cli export-grpo --dataset swebench_verified_paired --output grpo_rollouts.jsonl

# Build zero-backend static snapshot for GitHub Pages deployment
PYTHONPATH=backend .venv/bin/python -m app.cli export-static-demo --output frontend/public/demo-data.json
```

With no input selectors, `compare` uses the default paired cohort. To gate your own runs, pass both
`--candidate-path` and `--baseline-path`, or both `--candidate-model` and `--baseline-model` with an optional
`--dataset` filter. Incomplete or mixed selectors exit with code 2 before writing a report, even with `--no-gate`.

### Option 3: Docker Compose

```bash
docker compose up --build
```

---

## REST API Summary

| Method & Path | Description |
| --- | --- |
| `GET /health` | Service readiness probe |
| `GET /version` | Application (`2.0.0`) and `AgentTrace` schema version |
| `GET /scenarios` | List built-in sandboxed evaluation scenarios |
| `GET /adapters` | List supported trajectory adapters (`openhands`, `openai`, `canonical`) and sample fixtures |
| `POST /runs/mock?scenario=<id>` | Execute an isolated sandboxed scenario and evaluate trajectory |
| `POST /runs/ingest` | Normalize and evaluate an OpenHands, OpenAI (with `cached_tokens`), or Canonical trace |
| `GET /runs` | Millisecond SQLite-WAL indexed query over trajectory summaries (`?dataset=&model=&task_id=`) |
| `GET /analytics/summary` | SQL analytical rollup (solve rate, KV prefix hit rate, token amplification, failure distribution) |
| `GET /runs/{trace_id}` | Fetch full `AgentTrace` document from compressed blob store |
| `DELETE /runs/{trace_id}` | Atomically delete a stored trajectory |
| `POST /suites/compare` | Run `TRACE` paired cohort statistical comparison, 4-term shift audit, and CI regression gate |
| `GET /suites/compare/default` | Run `TRACE` paired comparison on the preloaded 6-task SWE-bench Verified cohort |
| `GET /runs/{trace_id}/rollout` | Build PBRS potential-shaped RL rollout dataset |
| `GET /runs/{trace_id}/rollout.jsonl` | Download PBRS transitions as NDJSON |
| `GET /rollouts/grpo` | Compute GRPO group-normalized advantages & `verl` multi-turn `loss_mask` segments |
| `GET /rollouts/grpo.jsonl` | Download `verl`-compatible GRPO masked rollout dataset as NDJSON |

---

## Project Layout

```text
trace-lab/
├── .github/workflows/
│   ├── ci.yml                    # Pytest (64 tests) + TRACE CLI gate + TypeScript & static demo build
│   └── pages.yml                 # Automated serverless GitHub Pages workbench deployment
├── backend/
│   ├── app/
│   │   ├── schemas.py            # Canonical AgentTrace, AgentStep, EvaluationMetrics & PrefixBreakEvent
│   │   ├── adapters.py           # OpenHands / OpenAI (cached_tokens) / Canonical normalizers + CoT redaction
│   │   ├── evaluator.py          # Per-file causal working-set, period-k cycle & KV prefix-break evaluator
│   │   ├── paired_stats.py       # AAAI 2027 TRACE paired estimands, 4-term shift, exact DP p-value & CI
│   │   ├── rl_dataset.py         # Anti-hacking PBRS potential shaping + GRPO verl loss_mask exporter
│   │   ├── trace_store.py        # SQLite-WAL hot summary index + zlib cold blob store + SQL analytics
│   │   ├── swebench_cohort.py    # Curated 6-task SWE-bench Verified paired multi-step benchmark cohort
│   │   ├── cli.py                # CLI regression gate (`compare`), `export-grpo` & `export-static-demo`
│   │   ├── mock_agent.py         # Isolated temp-sandbox runner & deterministic scenarios
│   │   └── main.py               # FastAPI application & REST endpoints
│   ├── requirements.txt
│   └── tests/                    # 64 pytest unit, algebraic-invariant, concurrency & API/CLI tests
├── frontend/
│   └── src/                      # React 18 + TypeScript workbench (Live API + VITE_STATIC_DEMO modes)
├── docker/                       # Backend & Frontend Dockerfiles
└── examples/
    ├── sample_imports/           # OpenHands JSONL & OpenAI tool-call JSON fixtures
    └── traces/                   # Preloaded SWE-bench paired cohort (demo_swe_*.json) & classic traces
```

---

## License

Released under the [MIT License](LICENSE).
