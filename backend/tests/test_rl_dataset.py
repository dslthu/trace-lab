import json
import math

from backend.app.evaluator import evaluate_trace
from backend.app.mock_agent import run_mock_agent
from backend.app.rl_dataset import (
    build_rollout_dataset,
    compute_potential_trajectory,
    export_grpo_dataset,
    grpo_records_to_jsonl,
    rollout_to_jsonl,
)
from backend.app.schemas import AgentStep, StepStatus, StepType, now_utc

from conftest import make_step, make_trace


def test_build_rollout_dataset_and_jsonl_from_mock_trace(buggy_toy_repo):
    trace = run_mock_agent(buggy_toy_repo)

    dataset = build_rollout_dataset(trace)

    assert dataset.trace_id == trace.trace_id
    assert dataset.success is True
    assert len(dataset.transitions) == len(trace.steps)
    assert dataset.transitions[-1].done is True
    assert dataset.transitions[-1].reward > 0
    assert dataset.total_reward > 0

    jsonl = rollout_to_jsonl(dataset)
    lines = [json.loads(line) for line in jsonl.strip().splitlines()]
    assert len(lines) == len(trace.steps)
    assert lines[-1]["done"] is True


def test_pbrs_prevents_repeated_pytest_reward_hacking():
    """Farming 20 extra passing pytest steps must strictly reduce shaped episodic return."""
    clean_steps = [
        make_step(1, StepType.file_read),
        make_step(2, StepType.file_edit),
        make_step(3, StepType.test_run, observation={"passed": True, "passed_tests": 5, "total_tests": 5}),
        make_step(4, StepType.final),
    ]
    clean_trace = make_trace(clean_steps)
    clean_trace.metrics = evaluate_trace(clean_trace)

    farmed_steps = [
        make_step(1, StepType.file_read),
        make_step(2, StepType.file_edit),
        *[
            make_step(3 + i, StepType.test_run, observation={"passed": True, "passed_tests": 5, "total_tests": 5})
            for i in range(20)
        ],
        make_step(23, StepType.final),
    ]
    farmed_trace = make_trace(farmed_steps)
    farmed_trace.metrics = evaluate_trace(farmed_trace)

    clean_rollout = build_rollout_dataset(clean_trace, gamma=1.0, step_cost=0.01)
    farmed_rollout = build_rollout_dataset(farmed_trace, gamma=1.0, step_cost=0.01)

    assert farmed_rollout.total_reward < clean_rollout.total_reward
    # Redundant passing test runs after reaching Phi=1.0 must receive negative step rewards (-step_cost)
    for tr in farmed_rollout.transitions[3:22]:
        assert tr.potential_before == 1.0
        assert tr.potential_after == 1.0
        assert tr.reward < 0.0


def test_pbrs_telescoping_potential_sum_invariant():
    steps = [
        make_step(1, StepType.file_read),
        make_step(2, StepType.test_run, observation={"passed": False, "passed_tests": 2, "total_tests": 5}),
        make_step(3, StepType.file_edit),
        make_step(4, StepType.test_run, observation={"passed": False, "passed_tests": 1, "total_tests": 5}),
        make_step(5, StepType.file_edit),
        make_step(6, StepType.test_run, observation={"passed": True, "passed_tests": 5, "total_tests": 5}),
        make_step(7, StepType.final),
    ]
    trace = make_trace(steps)
    trace.metrics = evaluate_trace(trace)

    potentials = compute_potential_trajectory(trace)
    # Potential Phi(s_t) = max_{tau < t} pass_rate(tau) must be non-decreasing even when step 4 regresses to 1/5
    assert potentials == [0.0, 0.0, 0.4, 0.4, 0.4, 0.4, 1.0, 1.0]

    rollout = build_rollout_dataset(trace, gamma=1.0, step_cost=0.01)
    shaping_sum = sum(tr.metadata["shaping_delta"] for tr in rollout.transitions)
    assert math.isclose(shaping_sum, potentials[-1] - potentials[0], abs_tol=1e-9)


def test_grpo_group_advantage_zero_mean_and_verl_loss_masks():
    ts = now_utc()
    group_traces = []
    outcomes = [
        (True, 5, 5, 2),
        (True, 5, 5, 6),
        (False, 3, 5, 4),
        (False, 0, 5, 5),
    ]
    for idx, (passed, p_cnt, t_cnt, extra_reads) in enumerate(outcomes):
        steps = [
            AgentStep(
                step_id=r + 1,
                step_type=StepType.file_read,
                timestamp=ts,
                status=StepStatus.ok,
                reasoning_summary="Read source file.",
                action={"operation": "read_file", "file_path": "core.py"},
                observation={"file_path": "core.py", "chars": 200},
            )
            for r in range(extra_reads)
        ]
        steps.append(
            AgentStep(
                step_id=len(steps) + 1,
                step_type=StepType.test_run,
                timestamp=ts,
                status=StepStatus.ok,
                reasoning_summary="Run pytest verification.",
                action={"command": "pytest -q"},
                observation={"passed": passed, "passed_tests": p_cnt, "total_tests": t_cnt},
                artifacts={"stdout": "pytest output"},
            )
        )
        steps.append(
            AgentStep(
                step_id=len(steps) + 1,
                step_type=StepType.final,
                timestamp=ts,
                status=StepStatus.ok,
                reasoning_summary="Done.",
            )
        )
        tr = make_trace(steps)
        tr.trace_id = f"trace_grpo_{idx}"
        tr.task.task_id = "shared_grpo_task_01"
        tr.metrics = evaluate_trace(tr)
        group_traces.append(tr)

    records = export_grpo_dataset(group_traces)
    assert len(records) == 4
    assert all(r.group_size == 4 for r in records)

    # Zero-mean group advantage invariant
    adv_sum = sum(r.grpo_advantage for r in records)
    assert abs(adv_sum) < 1e-4
    assert records[0].grpo_advantage > records[1].grpo_advantage > records[2].grpo_advantage > records[3].grpo_advantage

    # Strict verl loss_mask invariant: assistant=1, system/user/tool=0
    for rec in records:
        assert rec.assistant_segments >= 2
        assert rec.masked_env_segments >= 3
        assert rec.segment_loss_masks == [seg.loss_mask for seg in rec.segments]
        for seg in rec.segments:
            if seg.role == "assistant":
                assert seg.loss_mask == 1
            else:
                assert seg.role in {"system", "user", "tool"}
                assert seg.loss_mask == 0
                assert seg.step_reward == 0.0

    jsonl = grpo_records_to_jsonl(records)
    parsed_lines = [json.loads(line) for line in jsonl.strip().splitlines()]
    assert len(parsed_lines) == 4


def test_grpo_single_rollout_group_assigns_zero_advantage():
    tr = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])
    tr.metrics = evaluate_trace(tr)
    records = export_grpo_dataset([tr])
    assert len(records) == 1
    assert records[0].group_size == 1
    assert records[0].grpo_advantage == 0.0
