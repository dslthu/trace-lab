# TraceLab Architecture & Adapter Specification

TraceLab decouples **agent execution scaffolds** from **downstream observability, failure-mode evaluation, regression diffing, and post-training data pipelines** across the Agent Development Life Cycle (ADLC).

## 1. Architectural Overview

```mermaid
flowchart LR
    subgraph Scaffolds["Upstream Agent Scaffolds"]
        S1["Sandboxed Evaluation Runner"]
        S2["OpenHands Event Stream (JSON / JSONL)"]
        S3["OpenAI-Compatible Tool Logs (JSON / JSONL)"]
        S4["Custom SDK / CLI Runners"]
    end

    subgraph AdapterLayer["Normalization & Redaction Layer"]
        A["AgentAdapter & TraceIngestionAdapter"]
        R["CoT Redaction & Path Sanitizer"]
    end

    subgraph Core["Canonical Storage & Evaluation"]
        C["Canonical AgentTrace (Pydantic v2)"]
        E["Trajectory Evaluator & Failure Taxonomy"]
        ST["JSON Trace Store"]
    end

    subgraph Consumers["Downstream Consumers"]
        API["FastAPI REST Service"]
        UI["React 18 + TypeScript Workbench"]
        CMP["Candidate vs. Baseline Regression Engine"]
        RL["RL Rollout Builder (NDJSON / JSONL)"]
    end

    S1 & S2 & S3 & S4 --> A --> R --> C
    C --> E --> ST --> API
    API --> UI & CMP & RL
```

## 2. Canonical `AgentTrace` Schema

Defined in `backend/app/schemas.py` (`schema_version = "0.1.0"`), every trajectory is normalized into a self-contained `AgentTrace` document:

| Component | Key Fields | Purpose |
| --- | --- | --- |
| `TaskMetadata` | `task_id`, `dataset`, `repo_name`, `prompt`, `expected_answer`, `metadata` | Captures benchmark context and task specification. |
| `RuntimeMetadata` | `run_id`, `model`, `scaffold`, `agent_version`, `container_image`, `git_commit`, `started_at`, `ended_at` | Locks reproducibility dimensions across model, prompt, and scaffold iterations. |
| `AgentStep` | `step_id`, `step_type`, `timestamp`, `status`, `reasoning_summary`, `action`, `observation`, `input_tokens`, `output_tokens`, `latency_ms`, `artifacts`, `error_message` | Represents an atomic step (`model_call`, `tool_call`, `file_read`, `file_edit`, `test_run`, `observation`, `final`). |
| `EvaluationMetrics` | `success`, `pass_rate`, `total_tokens`, `total_latency_ms`, `tool_call_count`, `file_read_count`, `file_edit_count`, `test_run_count`, `failure_tags` | Aggregated cost, latency, verification pass rate, and failure taxonomy tags. |

## 3. Multi-Scaffold Adapter Protocol

External agent frameworks emit incompatible event schemas (message arrays, action-observation pairs, or raw shell logs). `backend/app/adapters.py` provides two extension points:

1. **Active Execution (`AgentAdapter` Protocol)**: Wraps live agent runners (`run(task, repo_root) -> AgentTrace`).
2. **Offline / Streaming Log Ingestion (`INGESTION_ADAPTERS`)**:
   - `canonical`: Validates native `AgentTrace` JSON payloads and recomputes `EvaluationMetrics`.
   - `openhands`: Normalizes OpenHands action/observation JSON or JSONL streams (`read`/`FileReadAction`, `edit`/`FileEditAction`, `run`/`CmdRunAction`, `finish`/`AgentFinishAction`), pairing `cause` IDs and synthesizing unified diffs when `old_str`/`new_str` edits are recorded.
   - `openai`: Normalizes OpenAI-compatible chat and function-calling logs (`messages`, `tool_calls`, `role: "tool"` outputs, and `usage` token counters), classifying file reads, patch edits, test executions, and generic tool invocations.
   - `auto`: Inspects structural keys to dispatch automatically via `POST /runs/ingest`.

### Adding a Custom Scaffold Adapter

To onboard a new agent runner (e.g., an internal SWE-bench harness or MCP tool runner):

1. Implement a parser class with `.format_id`, `.description`, and `.parse(payload) -> AgentTrace`.
2. Pass all free-text thoughts through `sanitize_reasoning_summary()` to strip hidden `<think>` blocks.
3. Populate unified diffs under `step.artifacts["diff"]` for `file_edit` steps and `{"passed": bool, "returncode": int}` under `step.observation` for `test_run` steps.
4. Call `evaluate_trace(trace)` and register the adapter in `INGESTION_ADAPTERS`.

## 4. Trajectory Failure-Mode Taxonomy

Final pass/fail obscures *why* an agent failed—or *where* a passing agent wasted budget. `backend/app/evaluator.py` classifies trajectory anomalies across five operational categories:

| Failure Tag | Category | Severity | Detection Rule |
| --- | --- | --- | --- |
| `no_tests_run` | `verification` | `high` | Trajectory contains zero `test_run` steps; correctness is unverified. |
| `test_failure_unresolved` | `verification` | `high` | Final `test_run` step exited with `passed != True`. |
| `ineffective_edit` | `edit` | `high` | At least one `file_edit` occurred, yet final verification still failed. |
| `tool_error` | `runtime` | `high` | Any step terminated with `status` in `{error, timeout}`. |
| `no_file_read_before_edit` | `planning` | `medium` | A `file_edit` step occurred prior to any `file_read` context inspection. |
| `repeated_action_loop` | `planning` | `medium` | Consecutive identical actions (`file_read`, `file_edit`, or `tool_call`). |
| `excessive_file_reads` | `retrieval` | `low` | More than 5 `file_read` operations within a single task trajectory. |

## 5. RL Rollout Transition Pipeline

`backend/app/rl_dataset.py` maps evaluated trajectories into `(state_summary, action_type, action, observation, reward, done)` transitions for offline RL, reward-model calibration, and policy filtering:

- **Terminal outcome**: `+1.0` on verified task completion, `-1.0` otherwise.
- **Verification feedback**: `+0.3` per passing `test_run`, `-0.3` per failing `test_run`, `-0.5` on test runner timeout/error.
- **Edit parsimony**: `-0.05` step penalty per `file_edit` to discourage speculative patching loops.
- **Runtime faults**: `-0.5` penalty on tool/runtime errors or timeouts.

Transitions are exposed both as structured JSON (`GET /runs/{trace_id}/rollout`) and downloadable NDJSON (`GET /runs/{trace_id}/rollout.jsonl`).
