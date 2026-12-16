import json

from backend.app.mock_agent import run_mock_agent
from backend.app.rl_dataset import build_rollout_dataset, rollout_to_jsonl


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
