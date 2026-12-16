from __future__ import annotations

from typing import Any

from .schemas import AgentTrace, EvaluationMetrics, StepStatus, StepType


FAILURE_TAG_DESCRIPTIONS: dict[str, str] = {
    "no_tests_run": "The agent never executed tests, leaving final correctness unverified.",
    "test_failure_unresolved": "The final test execution failed without resolving the regression.",
    "no_file_read_before_edit": "The agent edited source files before reading any file context.",
    "excessive_file_reads": "The agent performed more than 5 file reads, indicating inefficient context retrieval.",
    "repeated_action_loop": "The agent issued identical consecutive actions, indicating a stuck retrieval or tool loop.",
    "tool_error": "At least one tool or runtime execution step ended in an error or timeout.",
    "ineffective_edit": "The agent modified files but failed to bring the test suite to a passing state.",
}

FAILURE_TAG_CATEGORIES: dict[str, str] = {
    "no_tests_run": "verification",
    "test_failure_unresolved": "verification",
    "no_file_read_before_edit": "planning",
    "excessive_file_reads": "retrieval",
    "repeated_action_loop": "planning",
    "tool_error": "runtime",
    "ineffective_edit": "edit",
}

FAILURE_TAG_SEVERITIES: dict[str, str] = {
    "no_tests_run": "high",
    "test_failure_unresolved": "high",
    "no_file_read_before_edit": "medium",
    "excessive_file_reads": "low",
    "repeated_action_loop": "medium",
    "tool_error": "high",
    "ineffective_edit": "high",
}


def _test_passed(step_observation: dict[str, Any] | None) -> bool:
    return bool(step_observation and step_observation.get("passed") is True)


def _compute_pass_rate(step_observation: dict[str, Any] | None, success: bool) -> float:
    if step_observation:
        passed_tests = step_observation.get("passed_tests")
        total_tests = step_observation.get("total_tests")
        if isinstance(passed_tests, (int, float)) and isinstance(total_tests, (int, float)) and total_tests > 0:
            return round(float(passed_tests) / float(total_tests), 4)
    return 1.0 if success else 0.0


def _has_repeated_action_loop(trace: AgentTrace) -> bool:
    tracked_types = {StepType.file_read, StepType.file_edit, StepType.tool_call}
    for index in range(1, len(trace.steps)):
        prev_step = trace.steps[index - 1]
        curr_step = trace.steps[index]
        if (
            curr_step.step_type in tracked_types
            and prev_step.step_type == curr_step.step_type
            and curr_step.action
            and prev_step.action == curr_step.action
        ):
            return True
    return False


def describe_failure_tags(tags: list[str]) -> list[dict[str, str]]:
    return [
        {
            "tag": tag,
            "category": FAILURE_TAG_CATEGORIES.get(tag, "general"),
            "severity": FAILURE_TAG_SEVERITIES.get(tag, "medium"),
            "description": FAILURE_TAG_DESCRIPTIONS.get(tag, "Unknown failure tag."),
        }
        for tag in tags
    ]


def evaluate_trace(trace: AgentTrace) -> EvaluationMetrics:
    total_tokens = sum((step.input_tokens or 0) + (step.output_tokens or 0) for step in trace.steps)
    total_latency_ms = sum(step.latency_ms or 0 for step in trace.steps)
    tool_call_count = sum(step.step_type == StepType.tool_call for step in trace.steps)
    file_read_count = sum(step.step_type == StepType.file_read for step in trace.steps)
    file_edit_count = sum(step.step_type == StepType.file_edit for step in trace.steps)
    test_run_count = sum(step.step_type == StepType.test_run for step in trace.steps)

    test_runs = [step for step in trace.steps if step.step_type == StepType.test_run]
    last_test_run = test_runs[-1] if test_runs else None
    success = _test_passed(last_test_run.observation) if last_test_run else False
    pass_rate = _compute_pass_rate(last_test_run.observation if last_test_run else None, success)

    failure_tags: list[str] = []
    if not test_runs:
        failure_tags.append("no_tests_run")
    elif not success:
        failure_tags.append("test_failure_unresolved")

    has_read_before_edit = False
    for step in trace.steps:
        if step.step_type == StepType.file_read:
            has_read_before_edit = True
        if step.step_type == StepType.file_edit and not has_read_before_edit:
            failure_tags.append("no_file_read_before_edit")
            break

    if file_read_count > 5:
        failure_tags.append("excessive_file_reads")

    if _has_repeated_action_loop(trace):
        failure_tags.append("repeated_action_loop")

    if any(step.status in {StepStatus.error, StepStatus.timeout} for step in trace.steps):
        failure_tags.append("tool_error")

    if file_edit_count > 0 and not success:
        failure_tags.append("ineffective_edit")

    return EvaluationMetrics(
        success=success,
        pass_rate=pass_rate,
        total_tokens=total_tokens,
        total_latency_ms=total_latency_ms,
        tool_call_count=tool_call_count,
        file_read_count=file_read_count,
        file_edit_count=file_edit_count,
        test_run_count=test_run_count,
        failure_tags=failure_tags,
    )
