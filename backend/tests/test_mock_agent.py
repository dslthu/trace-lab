import pytest

from backend.app.mock_agent import BUGGY_DIVIDE, SCENARIO_SPECS, run_mock_agent
from backend.app.schemas import AgentTrace, StepType


def test_run_mock_agent_returns_successful_trace_without_mutating_repo(buggy_toy_repo):
    calc_path = buggy_toy_repo / "calculator.py"
    before_disk = calc_path.read_text(encoding="utf-8")

    trace = run_mock_agent(buggy_toy_repo)

    assert isinstance(trace, AgentTrace)
    assert any(step.step_type == StepType.file_read for step in trace.steps)
    assert any(step.step_type == StepType.test_run for step in trace.steps)
    assert any(step.step_type == StepType.file_edit for step in trace.steps)
    assert trace.metrics is not None
    assert trace.metrics.success is True
    assert trace.final_output
    # Verify host repo was not mutated in place
    assert calc_path.read_text(encoding="utf-8") == before_disk
    assert BUGGY_DIVIDE in calc_path.read_text(encoding="utf-8")

    # Verify sandbox path sanitization in test stdout
    test_steps = [step for step in trace.steps if step.step_type == StepType.test_run]
    for step in test_steps:
        stdout = (step.artifacts or {}).get("stdout", "")
        assert str(buggy_toy_repo) not in stdout


@pytest.mark.parametrize("scenario_id,spec", list(SCENARIO_SPECS.items()))
def test_all_builtin_scenarios_match_expected_outcomes(buggy_toy_repo, scenario_id, spec):
    trace = run_mock_agent(buggy_toy_repo, scenario=scenario_id)

    assert trace.metrics is not None
    assert trace.metrics.success is spec["expected_success"]
    for expected_tag in spec["expected_tags"]:
        assert expected_tag in trace.metrics.failure_tags


def test_unknown_scenario_raises_value_error(buggy_toy_repo):
    with pytest.raises(ValueError):
        run_mock_agent(buggy_toy_repo, scenario="non_existent_scenario")
