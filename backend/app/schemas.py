from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from .constants import TRACE_SCHEMA_VERSION


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class TaskMetadata(BaseModel):
    task_id: str
    dataset: str
    repo_name: str
    prompt: str
    expected_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuntimeMetadata(BaseModel):
    run_id: str
    model: str
    scaffold: str
    agent_version: str
    container_image: str | None = None
    git_commit: str | None = None
    started_at: datetime
    ended_at: datetime | None = None


class StepType(str, Enum):
    model_call = "model_call"
    tool_call = "tool_call"
    file_read = "file_read"
    file_edit = "file_edit"
    test_run = "test_run"
    observation = "observation"
    final = "final"


class StepStatus(str, Enum):
    ok = "ok"
    error = "error"
    timeout = "timeout"
    skipped = "skipped"


class PrefixBreakEvent(BaseModel):
    step_id: int
    cause: str
    previous_input_tokens: int
    current_input_tokens: int
    cached_input_tokens: int
    invalidated_tokens: int
    detail: str


class AgentStep(BaseModel):
    step_id: int
    step_type: StepType
    timestamp: datetime
    status: StepStatus
    reasoning_summary: str | None = Field(
        default=None,
        description=(
            "Redacted, user-visible high-level reasoning summary only. "
            "Do not store raw hidden chain-of-thought, credentials, or secrets here."
        ),
    )
    action: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    sandbox_idle_ms: int | None = None
    latency_ms: int | None = None
    artifacts: dict[str, Any] | None = None
    error_message: str | None = None


class EvaluationMetrics(BaseModel):
    success: bool
    pass_rate: float | None = None
    total_tokens: int
    total_latency_ms: int
    tool_call_count: int
    file_read_count: int
    file_edit_count: int
    test_run_count: int
    failure_tags: list[str] = Field(default_factory=list)
    ungrounded_edit_files: list[str] = Field(default_factory=list)
    dead_read_files: list[str] = Field(default_factory=list)
    dead_context_ratio: float = 0.0
    loop_period: int | None = None
    cached_input_tokens: int = 0
    uncached_prefill_tokens: int = 0
    prefix_cache_hit_rate: float | None = None
    token_amplification_factor: float = 1.0
    prefix_break_events: list[PrefixBreakEvent] = Field(default_factory=list)


class AgentTrace(BaseModel):
    schema_version: str = TRACE_SCHEMA_VERSION
    trace_id: str
    task: TaskMetadata
    runtime: RuntimeMetadata
    steps: list[AgentStep] = Field(default_factory=list)
    metrics: EvaluationMetrics | None = None
    final_output: str | None = None


def _sample_trace() -> AgentTrace:
    started_at = now_utc()
    return AgentTrace(
        trace_id=new_run_id("trace"),
        task=TaskMetadata(
            task_id="task_calculator_divide",
            dataset="adlc_local_suite",
            repo_name="toy_repo",
            prompt="Diagnose and repair the arithmetic regression in calculator.divide.",
            expected_answer="divide returns a / b and unit tests pass.",
            metadata={"suite": "quickstart"},
        ),
        runtime=RuntimeMetadata(
            run_id=new_run_id(),
            model="code-agent-v2.1",
            scaffold="openhands-react",
            agent_version="0.2.0",
            container_image="ghcr.io/dslthu/tracelab-runner:0.2",
            git_commit="a81f4c2",
            started_at=started_at,
            ended_at=None,
        ),
        steps=[
            AgentStep(
                step_id=1,
                step_type=StepType.model_call,
                timestamp=started_at,
                status=StepStatus.ok,
                reasoning_summary="Plan: inspect implementation and unit tests, run pytest, and apply a minimal fix.",
                input_tokens=180,
                output_tokens=48,
                cached_input_tokens=0,
                latency_ms=35,
            )
        ],
        final_output="Sample canonical trace.",
    )


if __name__ == "__main__":
    print(_sample_trace().model_dump_json(indent=2))
