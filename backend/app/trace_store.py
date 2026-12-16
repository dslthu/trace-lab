from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .schemas import AgentTrace

SAFE_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def validate_trace_id(trace_id: str) -> str:
    if not SAFE_TRACE_ID_RE.match(trace_id):
        raise ValueError(f"Invalid trace_id format: '{trace_id}'")
    return trace_id


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_trace_dir() -> Path:
    override = os.getenv("TRACE_LAB_TRACE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return get_project_root() / "examples" / "traces"


def save_trace(trace: AgentTrace) -> Path:
    validate_trace_id(trace.trace_id)
    trace_dir = get_trace_dir()
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"{trace.trace_id}.json"
    path.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_trace(trace_id: str) -> AgentTrace:
    validate_trace_id(trace_id)
    path = get_trace_dir() / f"{trace_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Trace not found: {trace_id}")
    return AgentTrace.model_validate_json(path.read_text(encoding="utf-8"))


def delete_trace(trace_id: str) -> None:
    validate_trace_id(trace_id)
    path = get_trace_dir() / f"{trace_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Trace not found: {trace_id}")
    path.unlink()


def _summary(trace: AgentTrace) -> dict[str, Any]:
    metrics = trace.metrics
    return {
        "trace_id": trace.trace_id,
        "task_id": trace.task.task_id,
        "dataset": trace.task.dataset,
        "repo_name": trace.task.repo_name,
        "prompt": trace.task.prompt,
        "model": trace.runtime.model,
        "scaffold": trace.runtime.scaffold,
        "git_commit": trace.runtime.git_commit,
        "success": metrics.success if metrics else None,
        "pass_rate": metrics.pass_rate if metrics else None,
        "failure_tags": metrics.failure_tags if metrics else [],
        "total_tokens": metrics.total_tokens if metrics else None,
        "total_latency_ms": metrics.total_latency_ms if metrics else None,
        "step_count": len(trace.steps),
        "started_at": trace.runtime.started_at,
        "ended_at": trace.runtime.ended_at,
    }


def list_traces() -> list[dict[str, Any]]:
    trace_dir = get_trace_dir()
    if not trace_dir.exists():
        return []

    summaries: list[dict[str, Any]] = []
    for path in trace_dir.glob("*.json"):
        try:
            summaries.append(_summary(AgentTrace.model_validate_json(path.read_text(encoding="utf-8"))))
        except Exception:
            continue

    summaries.sort(
        key=lambda item: (
            item["started_at"].timestamp() if item.get("started_at") else 0.0,
            str(item.get("trace_id", "")),
        ),
        reverse=True,
    )
    return summaries
