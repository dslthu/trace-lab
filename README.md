# TraceLab

[![CI](https://github.com/dslthu/trace-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/dslthu/trace-lab/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-2563eb.svg)](backend/requirements.txt)
[![React 18 + TypeScript](https://img.shields.io/badge/frontend-React%2018%20%2B%20TypeScript-0f766e.svg)](frontend/package.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-334155.svg)](LICENSE)

**TraceLab** is a full-stack **Agent Trajectory Observability, Failure-Mode Evaluation & Regression Platform** built for the Agent Development Life Cycle (ADLC).

Binary pass/fail benchmarks rarely explain *why* a tool-using coding agent regressed—or *where* a passing iteration burned 3× its token budget in redundant retrieval loops. TraceLab normalizes heterogeneous agent event logs into a canonical `AgentTrace` schema, diagnoses trajectory-level failure modes, compares candidate iterations against baselines, and exports shaped `(state, action, observation, reward, done)` transitions as JSONL for offline evaluation and post-training pipelines.

![TraceLab Trajectory & Unified Diff Inspector](docs/assets/trajectory-inspector.png)

---

## Key Capabilities

- **Canonical `AgentTrace` Schema & Multi-Scaffold Ingestion**: Decouples upstream agent runners from downstream observability and evaluation. Ships with adapters for **OpenHands** event streams (`.json` / `.jsonl`), **OpenAI-compatible** chat and `tool_calls` logs, and native `AgentTrace` payloads, complete with automatic format detection and `<think>` CoT redaction.
- **Categorized Failure-Mode Taxonomy**: Evaluates step-level execution structure across five ADLC gates (`retrieval`, `planning`, `edit`, `verification`, `runtime`) to flag `no_file_read_before_edit`, `excessive_file_reads`, `repeated_action_loop`, `ineffective_edit`, `tool_error`, `no_tests_run`, and `test_failure_unresolved`.
- **Interactive Replay & Unified Diff Workbench**: React 18 + TypeScript single-page console featuring latency breakdown bars by step type, filterable step timelines, line-highlighted unified code diffs, `pytest` terminal output inspectors, and structured action/observation JSON views.
- **Candidate vs. Baseline Regression Diffing**: Side-by-side comparison quantifying pass-rate shifts, token and latency percentage deltas, and **Resolved vs. Newly Introduced** failure tags across model, prompt, or scaffold revisions.
- **Zero-Dependency Sandboxed Evaluation Scenarios**: Ships with 5 deterministic repository-repair scenarios executed inside isolated ephemeral workspaces (`tempfile` sandboxes with host-path scrubbing) plus 5 preloaded multi-scaffold traces for instant offline exploration.
- **RL Rollout Transition Builder**: Transforms evaluated trajectories into reward-shaped `(S, A, O, R, done)` transitions with one-click NDJSON (`.jsonl`) export.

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
  OpenAI Tool Logs ─┼─► Ingestion / AgentAdapter ─► Redaction & Canonical AgentTrace
  Sandbox Runner  ──┘                                         │
                                      ┌───────────────────────┼───────────────────────┐
                                      ▼                       ▼                       ▼
                             Trajectory Evaluator     JSON Trace Store       RL Rollout Builder
                            (Metrics & 7 Failure     (Chronological &       (Reward Shaping &
                               Taxonomy Rules)        Path-Validated)         .jsonl Export)
                                      │                       │                       │
                                      └───────────────────────┼───────────────────────┘
                                                              ▼
                                                     FastAPI REST Service
                                                              │
                                                              ▼
                                            React 18 + TypeScript (Vite) UI
                                  (Timeline · Unified Diff · Regression Compare · Rollout)
```

For deep-dive specifications, see:
- [Architecture & Adapter Extension Guide](docs/architecture.md)
- [Telemetry Sanitization, CoT Redaction & Sandbox Isolation](docs/telemetry_and_redaction.md)

---

## Quick Start

### Option 1: Local Development (Python + Node.js)

**1. Start the FastAPI backend (`http://localhost:8000`)**

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m pytest backend/tests -v
.venv/bin/uvicorn backend.app.main:app --reload --port 8000
```

**2. Start the React + Vite frontend (`http://localhost:5173`)**

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Five curated trajectories (`code-agent-v2.1`, `code-agent-v1.4`, `code-agent-v1.0`, `openhands`, and `openai-tool-runner`) are preloaded out of the box.

### Option 2: Docker Compose

```bash
docker compose up --build
```

- Frontend UI: `http://localhost:5173`
- Backend API & OpenAPI Docs: `http://localhost:8000/docs`

---

## Built-in Evaluation Scenarios & Trajectory Ingestion

### Execute Sandboxed Scenarios via CLI / API

Each scenario copies `examples/repos/toy_repo` into an isolated temporary sandbox, runs real `pytest` subprocesses with timeout guards, scrubs host paths to `/workspace/toy_repo`, and persists the evaluated trace:

```bash
# Verified bug repair (0 failure tags, 5/5 tests pass)
curl -X POST "http://localhost:8000/runs/mock?scenario=passing_fix"

# Blind patch before context read (triggers no_file_read_before_edit, ineffective_edit, test_failure_unresolved)
curl -X POST "http://localhost:8000/runs/mock?scenario=edit_before_read"

# Redundant context thrashing (passes tests, flags excessive_file_reads + repeated_action_loop)
curl -X POST "http://localhost:8000/runs/mock?scenario=retrieval_loop"

# Subprocess runner timeout (flags tool_error + test_failure_unresolved)
curl -X POST "http://localhost:8000/runs/mock?scenario=tool_timeout"

# Unverified edit without running test gate (flags no_tests_run)
curl -X POST "http://localhost:8000/runs/mock?scenario=no_tests_run"
```

### Ingest OpenHands or OpenAI-Compatible Logs

Sample fixtures are provided under `examples/sample_imports/`:

```bash
# Auto-detect and ingest an OpenHands event-stream JSONL file
python3 -c '
import json, pathlib, urllib.request
payload = pathlib.Path("examples/sample_imports/openhands_url_parser_fix.jsonl").read_text()
req = urllib.request.Request(
    "http://localhost:8000/runs/ingest",
    data=json.dumps({"format": "auto", "payload": payload}).encode(),
    headers={"Content-Type": "application/json"},
)
print(urllib.request.urlopen(req).read().decode())
'

# Export shaped RL rollout transitions as NDJSON (.jsonl)
curl -s "http://localhost:8000/runs/demo_v21_verified_fix/rollout.jsonl"
```

---

## REST API Summary

| Method & Path | Description |
| --- | --- |
| `GET /health` | Service readiness probe |
| `GET /version` | Application and `AgentTrace` schema version |
| `GET /scenarios` | List built-in sandboxed evaluation scenarios |
| `GET /adapters` | List supported trajectory adapters and quick-load fixtures |
| `POST /runs/mock?scenario=<id>` | Run an isolated sandboxed scenario and evaluate trajectory |
| `POST /runs/ingest` | Normalize and evaluate an OpenHands, OpenAI, or Canonical trace |
| `GET /runs` | List stored trajectory summaries sorted chronologically |
| `GET /runs/{trace_id}` | Fetch full `AgentTrace` document |
| `DELETE /runs/{trace_id}` | Remove a stored trajectory |
| `GET /runs/{trace_id}/steps` | Fetch ordered `AgentStep` array |
| `GET /runs/{trace_id}/metrics` | Fetch `EvaluationMetrics` |
| `GET /failure-tags` | List full failure taxonomy definitions, categories, and severities |
| `GET /runs/{trace_id}/failure-tags` | Describe failure tags triggered by a specific run |
| `GET /runs/{trace_id}/rollout` | Build structured RL rollout dataset |
| `GET /runs/{trace_id}/rollout.jsonl` | Download reward-shaped rollout transitions as NDJSON |

---

## Project Layout

```text
trace-lab/
├── .github/workflows/ci.yml      # Automated pytest + TypeScript & Vite build CI
├── backend/
│   ├── app/
│   │   ├── schemas.py            # Canonical AgentTrace, AgentStep & EvaluationMetrics
│   │   ├── adapters.py           # AgentAdapter protocol + OpenHands / OpenAI / Canonical normalizers
│   │   ├── evaluator.py          # 7-rule trajectory failure-mode evaluator
│   │   ├── mock_agent.py         # Isolated temp-sandbox runner & 5 deterministic scenarios
│   │   ├── rl_dataset.py         # Reward-shaped RL rollout transition & JSONL builder
│   │   ├── trace_store.py        # Path-validated JSON trace store
│   │   └── main.py               # FastAPI application & REST endpoints
│   ├── requirements.txt
│   └── tests/                    # 36 pytest unit & API integration tests
├── frontend/
│   └── src/
│       ├── App.tsx               # Workbench state, filters, scenario runner & tabs
│       ├── api.ts                # Typed REST client
│       ├── types.ts              # TypeScript mirrors of AgentTrace & rollout models
│       └── components/           # RunSummary, MetricsPanel, StepTimeline, ArtifactViewer,
│                                 # StepDetail, RunComparison, RolloutPanel, IngestModal
├── docker/                       # Backend & Frontend Dockerfiles
├── docker-compose.yml
├── docs/                         # Architecture & telemetry redaction specs + UI screenshots
└── examples/
    ├── repos/toy_repo/           # Target Python fixture repository for sandboxed runs
    ├── sample_imports/           # OpenHands JSONL & OpenAI tool-call JSON fixtures
    └── traces/                   # Curated baseline demo_*.json trajectories
```

---

## License

Released under the [MIT License](LICENSE).
