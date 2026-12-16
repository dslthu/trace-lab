from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .schemas import AgentTrace, StepStatus, StepType


class RolloutTransition(BaseModel):
    trace_id: str
    step_id: int
    state_summary: str
    action_type: str
    action: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    reward: float
    done: bool
    metadata: dict[str, Any] = Field(default_factory=dict)


class RolloutDataset(BaseModel):
    trace_id: str
    task_id: str
    success: bool = False
    total_reward: float = 0.0
    transitions: list[RolloutTransition]


def _reward_for_step(trace: AgentTrace, step_index: int) -> float:
    step = trace.steps[step_index]
    if step.status in {StepStatus.error, StepStatus.timeout} and step.step_type != StepType.test_run:
        return -0.5
    if step.step_type == StepType.final:
        return 1.0 if trace.metrics and trace.metrics.success else -1.0
    if step.step_type == StepType.test_run:
        if step.status in {StepStatus.error, StepStatus.timeout}:
            return -0.5
        return 0.3 if step.observation and step.observation.get("passed") is True else -0.3
    if step.step_type == StepType.file_edit:
        return -0.05
    return 0.0


def build_rollout_dataset(trace: AgentTrace) -> RolloutDataset:
    transitions = [
        RolloutTransition(
            trace_id=trace.trace_id,
            step_id=step.step_id,
            state_summary=(
                f"Task {trace.task.task_id} ({trace.task.repo_name}), "
                f"before step {step.step_id}, completed_steps={index}"
            ),
            action_type=step.step_type.value,
            action=step.action,
            observation=step.observation,
            reward=_reward_for_step(trace, index),
            done=index == len(trace.steps) - 1,
            metadata={
                "status": step.status.value,
                "model": trace.runtime.model,
                "scaffold": trace.runtime.scaffold,
                "latency_ms": step.latency_ms,
                "reasoning_summary": step.reasoning_summary,
            },
        )
        for index, step in enumerate(trace.steps)
    ]
    total_reward = round(sum(t.reward for t in transitions), 4)
    success = bool(trace.metrics and trace.metrics.success)
    return RolloutDataset(
        trace_id=trace.trace_id,
        task_id=trace.task.task_id,
        success=success,
        total_reward=total_reward,
        transitions=transitions,
    )


def rollout_to_jsonl(dataset: RolloutDataset) -> str:
    return "\n".join(transition.model_dump_json() for transition in dataset.transitions) + (
        "\n" if dataset.transitions else ""
    )
