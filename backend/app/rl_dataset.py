from __future__ import annotations

from collections import defaultdict
import json
import math
from typing import Any, Sequence

from pydantic import BaseModel, Field

from .evaluator import evaluate_trace
from .schemas import AgentStep, AgentTrace, StepStatus, StepType

DEFAULT_GAMMA = 1.0
DEFAULT_STEP_COST = 0.01
DEFAULT_RUNTIME_ERROR_PENALTY = 0.25


class RolloutTransition(BaseModel):
    trace_id: str
    step_id: int
    state_summary: str
    action_type: str
    action: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    reward: float
    done: bool
    potential_before: float = 0.0
    potential_after: float = 0.0
    loss_mask: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)


class RolloutDataset(BaseModel):
    trace_id: str
    task_id: str
    success: bool = False
    total_reward: float = 0.0
    shaping_method: str = "pbrs_max_pass_rate_v2"
    gamma: float = DEFAULT_GAMMA
    step_cost: float = DEFAULT_STEP_COST
    transitions: list[RolloutTransition]


class VerlSegment(BaseModel):
    role: str
    step_id: int | None = None
    content: str
    loss_mask: int
    step_reward: float = 0.0


class GRPORolloutRecord(BaseModel):
    group_id: str
    task_id: str
    trace_id: str
    repo_name: str
    model: str
    scaffold: str
    group_size: int
    success: bool
    episode_return: float
    group_mean_return: float
    group_std_return: float
    grpo_advantage: float
    assistant_segments: int
    masked_env_segments: int
    segment_loss_masks: list[int]
    segments: list[VerlSegment]


def _step_test_pass_rate(step: AgentStep) -> float | None:
    if step.step_type != StepType.test_run:
        return None
    if step.status in {StepStatus.error, StepStatus.timeout}:
        return None
    obs = step.observation or {}
    passed_tests = obs.get("passed_tests")
    total_tests = obs.get("total_tests")
    if isinstance(passed_tests, (int, float)) and isinstance(total_tests, (int, float)) and total_tests > 0:
        return max(0.0, min(1.0, float(passed_tests) / float(total_tests)))
    if obs.get("passed") is True:
        return 1.0
    if obs.get("passed") is False:
        return 0.0
    return None


def compute_potential_trajectory(trace: AgentTrace) -> list[float]:
    """Compute monotone state potential Phi(s_t) = max_{tau < t} pass_rate(tau) for t=0..T.

    By Ng et al. (ICML 1999), F(s_t, s_{t+1}) = gamma * Phi(s_{t+1}) - Phi(s_t)
    preserves the optimal policy and prevents infinite test-execution reward farming:
    repeatedly re-running a passing pytest suite yields gamma*1.0 - 1.0 <= 0 before step_cost.
    """
    potentials: list[float] = [0.0]
    best_so_far = 0.0
    for step in trace.steps:
        pr = _step_test_pass_rate(step)
        if pr is not None and pr > best_so_far:
            best_so_far = pr
        potentials.append(round(best_so_far, 6))
    return potentials


def build_rollout_dataset(
    trace: AgentTrace,
    gamma: float = DEFAULT_GAMMA,
    step_cost: float = DEFAULT_STEP_COST,
    error_penalty: float = DEFAULT_RUNTIME_ERROR_PENALTY,
) -> RolloutDataset:
    metrics = trace.metrics or evaluate_trace(trace)
    success = bool(metrics.success)
    potentials = compute_potential_trajectory(trace)
    n_steps = len(trace.steps)

    transitions: list[RolloutTransition] = []
    for index, step in enumerate(trace.steps):
        phi_before = potentials[index]
        phi_after = potentials[index + 1]
        shaping_delta = gamma * phi_after - phi_before

        runtime_penalty = (
            error_penalty
            if step.status in {StepStatus.error, StepStatus.timeout}
            else 0.0
        )
        is_done = index == n_steps - 1
        terminal_outcome = (1.0 if success else -1.0) if is_done else 0.0

        step_reward = round(terminal_outcome + shaping_delta - step_cost - runtime_penalty, 6)
        is_assistant_action = step.step_type != StepType.observation

        transitions.append(
            RolloutTransition(
                trace_id=trace.trace_id,
                step_id=step.step_id,
                state_summary=(
                    f"Task {trace.task.task_id} ({trace.task.repo_name}), "
                    f"step={step.step_id}/{n_steps}, phi={phi_before:.2f}->{phi_after:.2f}"
                ),
                action_type=step.step_type.value,
                action=step.action,
                observation=step.observation,
                reward=step_reward,
                done=is_done,
                potential_before=round(phi_before, 4),
                potential_after=round(phi_after, 4),
                loss_mask=1 if is_assistant_action else 0,
                metadata={
                    "status": step.status.value,
                    "model": trace.runtime.model,
                    "scaffold": trace.runtime.scaffold,
                    "latency_ms": step.latency_ms,
                    "reasoning_summary": step.reasoning_summary,
                    "shaping_delta": round(shaping_delta, 6),
                    "step_cost": step_cost,
                    "terminal_outcome": terminal_outcome,
                    "cached_input_tokens": step.cached_input_tokens,
                },
            )
        )

    total_reward = round(math.fsum(t.reward for t in transitions), 4)
    return RolloutDataset(
        trace_id=trace.trace_id,
        task_id=trace.task.task_id,
        success=success,
        total_reward=total_reward,
        gamma=gamma,
        step_cost=step_cost,
        transitions=transitions,
    )


def rollout_to_jsonl(dataset: RolloutDataset) -> str:
    return "\n".join(transition.model_dump_json() for transition in dataset.transitions) + (
        "\n" if dataset.transitions else ""
    )


def _build_verl_segments(trace: AgentTrace, rollout: RolloutDataset) -> list[VerlSegment]:
    """Construct verl/OpenRLHF multi-turn chat segments with strict environment loss masking.

    loss_mask == 1 strictly on assistant policy emissions (reasoning + tool invocations);
    loss_mask == 0 on system instructions, user task prompt, and sandbox/tool observations.
    """
    segments: list[VerlSegment] = [
        VerlSegment(
            role="system",
            step_id=None,
            content=f"Repository: {trace.task.repo_name}. Scaffold: {trace.runtime.scaffold}.",
            loss_mask=0,
            step_reward=0.0,
        ),
        VerlSegment(
            role="user",
            step_id=None,
            content=trace.task.prompt,
            loss_mask=0,
            step_reward=0.0,
        ),
    ]

    for step, tr in zip(trace.steps, rollout.transitions):
        if step.step_type == StepType.observation:
            obs_payload = json.dumps(step.observation or {}, ensure_ascii=False, sort_keys=True)
            segments.append(
                VerlSegment(
                    role="tool",
                    step_id=step.step_id,
                    content=obs_payload,
                    loss_mask=0,
                    step_reward=0.0,
                )
            )
            continue

        assistant_parts: list[str] = []
        if step.reasoning_summary:
            assistant_parts.append(step.reasoning_summary)
        if step.action:
            assistant_parts.append(json.dumps(step.action, ensure_ascii=False, sort_keys=True))
        elif step.step_type == StepType.final and trace.final_output:
            assistant_parts.append(trace.final_output)

        segments.append(
            VerlSegment(
                role="assistant",
                step_id=step.step_id,
                content="\n".join(assistant_parts) or step.step_type.value,
                loss_mask=1,
                step_reward=tr.reward,
            )
        )

        # Append masked environment feedback whenever tool/test observation exists
        if step.step_type != StepType.final and (step.observation is not None or step.artifacts is not None):
            env_view: dict[str, Any] = {}
            if step.observation:
                env_view["observation"] = step.observation
            if step.artifacts:
                for key in ("diff", "stdout", "stderr", "content_preview", "raw_output"):
                    if key in step.artifacts and step.artifacts[key]:
                        env_view[key] = str(step.artifacts[key])[:1200]
            if step.error_message:
                env_view["error"] = step.error_message
            segments.append(
                VerlSegment(
                    role="tool",
                    step_id=step.step_id,
                    content=json.dumps(env_view, ensure_ascii=False, sort_keys=True),
                    loss_mask=0,
                    step_reward=0.0,
                )
            )

    return segments


def export_grpo_dataset(
    traces: Sequence[AgentTrace],
    gamma: float = DEFAULT_GAMMA,
    step_cost: float = DEFAULT_STEP_COST,
    eps: float = 1e-8,
) -> list[GRPORolloutRecord]:
    """Group rollouts by task_id, compute zero-mean GRPO advantages, and emit verl loss masks."""
    grouped: dict[str, list[tuple[AgentTrace, RolloutDataset]]] = defaultdict(list)
    for trace in traces:
        rollout = build_rollout_dataset(trace, gamma=gamma, step_cost=step_cost)
        grouped[trace.task.task_id].append((trace, rollout))

    records: list[GRPORolloutRecord] = []
    for task_id in sorted(grouped.keys()):
        items = grouped[task_id]
        returns = [r.total_reward for _, r in items]
        k = len(returns)
        mean_ret = math.fsum(returns) / k
        variance = math.fsum((ret - mean_ret) ** 2 for ret in returns) / k
        std_ret = math.sqrt(variance)

        for trace, rollout in items:
            if k <= 1 or std_ret < eps:
                advantage = 0.0
            else:
                advantage = (rollout.total_reward - mean_ret) / (std_ret + eps)

            segments = _build_verl_segments(trace, rollout)
            masks = [seg.loss_mask for seg in segments]
            records.append(
                GRPORolloutRecord(
                    group_id=f"grpo_{task_id}",
                    task_id=task_id,
                    trace_id=trace.trace_id,
                    repo_name=trace.task.repo_name,
                    model=trace.runtime.model,
                    scaffold=trace.runtime.scaffold,
                    group_size=k,
                    success=rollout.success,
                    episode_return=round(rollout.total_reward, 6),
                    group_mean_return=round(mean_ret, 6),
                    group_std_return=round(std_ret, 6),
                    grpo_advantage=round(advantage, 6),
                    assistant_segments=sum(1 for m in masks if m == 1),
                    masked_env_segments=sum(1 for m in masks if m == 0),
                    segment_loss_masks=masks,
                    segments=segments,
                )
            )
    return records


def grpo_records_to_jsonl(records: Sequence[GRPORolloutRecord]) -> str:
    return "\n".join(rec.model_dump_json() for rec in records) + ("\n" if records else "")
