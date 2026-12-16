from backend.app.evaluator import describe_failure_tags, evaluate_trace
from backend.app.schemas import AgentStep, StepStatus, StepType, now_utc

from conftest import make_step, make_trace


def test_success_trace_gets_success_true():
    trace = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])

    metrics = evaluate_trace(trace)

    assert metrics.success is True
    assert metrics.pass_rate == 1.0
    assert metrics.failure_tags == []


def test_fractional_pass_rate_computed_from_test_counts():
    trace = make_trace(
        [
            make_step(
                1,
                StepType.test_run,
                observation={"passed": False, "passed_tests": 4, "total_tests": 5},
            )
        ]
    )

    metrics = evaluate_trace(trace)

    assert metrics.success is False
    assert metrics.pass_rate == 0.8


def test_no_tests_run_gets_failure_tag():
    trace = make_trace([make_step(1, StepType.file_read)])

    metrics = evaluate_trace(trace)

    assert metrics.success is False
    assert "no_tests_run" in metrics.failure_tags


def test_edit_before_read_gets_failure_tag():
    trace = make_trace(
        [
            make_step(1, StepType.file_edit),
            make_step(2, StepType.file_read),
            make_step(3, StepType.test_run, observation={"passed": True}),
        ]
    )

    metrics = evaluate_trace(trace)

    assert "no_file_read_before_edit" in metrics.failure_tags


def test_excessive_reads_and_repeated_loop_tags():
    steps = [
        AgentStep(
            step_id=i + 1,
            step_type=StepType.file_read,
            timestamp=now_utc(),
            status=StepStatus.ok,
            action={"operation": "read_file", "file_path": "calculator.py"},
            latency_ms=5,
        )
        for i in range(6)
    ]
    steps.append(make_step(7, StepType.test_run, observation={"passed": True}))
    trace = make_trace(steps)

    metrics = evaluate_trace(trace)

    assert metrics.success is True
    assert "excessive_file_reads" in metrics.failure_tags
    assert "repeated_action_loop" in metrics.failure_tags


def test_ineffective_edit_when_final_test_fails():
    trace = make_trace(
        [
            make_step(1, StepType.file_read),
            make_step(2, StepType.file_edit),
            make_step(3, StepType.test_run, observation={"passed": False}),
        ]
    )

    metrics = evaluate_trace(trace)

    assert metrics.success is False
    assert "ineffective_edit" in metrics.failure_tags
    assert "test_failure_unresolved" in metrics.failure_tags


def test_timeout_or_error_gets_tool_error():
    trace = make_trace(
        [
            make_step(1, StepType.tool_call, StepStatus.timeout),
            make_step(2, StepType.test_run, observation={"passed": True}),
        ]
    )

    metrics = evaluate_trace(trace)

    assert "tool_error" in metrics.failure_tags


def test_describe_failure_tags_returns_metadata():
    descriptions = describe_failure_tags(["no_tests_run"])

    assert descriptions[0]["tag"] == "no_tests_run"
    assert descriptions[0]["category"] == "verification"
    assert descriptions[0]["severity"] == "high"
    assert "never executed tests" in descriptions[0]["description"]
