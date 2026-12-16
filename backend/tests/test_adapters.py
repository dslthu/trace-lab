from pathlib import Path

import pytest

from backend.app.adapters import (
    MockAgentAdapter,
    detect_trace_format,
    ingest_trace,
    sanitize_reasoning_summary,
)
from backend.app.schemas import AgentTrace, StepStatus, StepType, TaskMetadata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IMPORTS_DIR = PROJECT_ROOT / "examples" / "sample_imports"


def test_mock_agent_adapter_returns_trace(buggy_toy_repo):
    task = TaskMetadata(
        task_id="task_adapter",
        dataset="adlc_adapter_test",
        repo_name="toy_repo",
        prompt="Adapter protocol test.",
        expected_answer=None,
        metadata={},
    )
    trace = MockAgentAdapter().run(task, buggy_toy_repo)

    assert isinstance(trace, AgentTrace)
    assert trace.task.task_id == "task_adapter"
    assert trace.metrics and trace.metrics.success is True


def test_openhands_adapter_ingests_jsonl():
    payload = (SAMPLE_IMPORTS_DIR / "openhands_url_parser_fix.jsonl").read_text(encoding="utf-8")
    assert detect_trace_format(payload) == "openhands"

    trace = ingest_trace(payload, adapter_format="auto")
    assert trace.runtime.scaffold == "openhands"
    assert trace.metrics is not None
    assert trace.metrics.success is True
    assert trace.metrics.failure_tags == []

    edit_steps = [s for s in trace.steps if s.step_type == StepType.file_edit]
    assert len(edit_steps) == 1
    assert "+    netloc =" in (edit_steps[0].artifacts or {}).get("diff", "")


def test_openai_adapter_ingests_timeout_trajectory():
    payload = (SAMPLE_IMPORTS_DIR / "openai_token_cache_timeout.json").read_text(encoding="utf-8")
    assert detect_trace_format(payload) == "openai"

    trace = ingest_trace(payload, adapter_format="auto")
    assert trace.task.task_id == "task_fix_token_ttl_eviction"
    assert trace.metrics is not None
    assert trace.metrics.success is False
    assert "tool_error" in trace.metrics.failure_tags
    assert "ineffective_edit" in trace.metrics.failure_tags

    test_steps = [s for s in trace.steps if s.step_type == StepType.test_run]
    assert len(test_steps) == 1
    assert test_steps[0].status == StepStatus.timeout


def test_sanitize_reasoning_summary_strips_hidden_think_blocks():
    raw = "<think>internal hidden scratchpad tokens</think>  Inspect router module and run pytest. "
    cleaned = sanitize_reasoning_summary(raw)
    assert cleaned == "Inspect router module and run pytest."
    assert sanitize_reasoning_summary("<think>only hidden</think>") is None


def test_ingest_invalid_payload_raises_value_error():
    with pytest.raises(ValueError):
        ingest_trace("not valid json", adapter_format="auto")
