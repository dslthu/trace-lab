# Telemetry Sanitization, Redaction & Sandbox Isolation

Observability platforms for tool-using agents handle sensitive artifacts: model reasoning traces, filesystem paths, shell outputs, and user prompts. TraceLab enforces explicit sanitization boundaries across ingestion, execution, and storage.

## 1. Reasoning Summary Boundary (No Raw Hidden CoT)

- `AgentStep` intentionally omits raw chain-of-thought fields and stores only `reasoning_summary`.
- During ingestion (`backend/app/adapters.py`), `sanitize_reasoning_summary()` strips `<think>...</think>` scratchpad blocks, collapses whitespace, and caps length to 400 characters.
- The React inspector explicitly labels this field **Redacted Reasoning Summary** alongside structured `action` and `observation` JSON payloads.

## 2. Ephemeral Workspace Sandboxing & Path Redaction

- Built-in evaluation scenarios (`backend/app/mock_agent.py`) never mutate repository fixtures in place.
- Each run copies the target repository into an isolated `tempfile.TemporaryDirectory(prefix="tracelab_sandbox_")`, executes `pytest` with an explicit subprocess timeout (`timeout=10`), and tears down the temporary directory on exit.
- Captured `stdout` and `stderr` streams are scrubbed via `_sanitize_output()`, rewriting host temporary directory paths to canonical `/workspace/<repo_name>` paths so local usernames and host directory layouts never leak into persisted trace JSON files.

## 3. Storage & API Hygiene

- `backend/app/trace_store.py` validates every `trace_id` against `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$` before reading, writing, or deleting trace files, preventing directory traversal (`../`) via REST parameters.
- Runtime traces generated during local experimentation are git-ignored by default (`examples/traces/*.json`), while only path-audited baseline fixtures (`!examples/traces/demo_*.json`) are tracked in version control.
