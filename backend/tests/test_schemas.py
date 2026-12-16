import pytest
from pydantic import ValidationError

from backend.app.schemas import AgentTrace, StepStatus, StepType

from conftest import make_step, make_trace


def test_can_instantiate_agent_trace():
    trace = make_trace([make_step(1, StepType.model_call)])

    assert trace.trace_id.startswith("trace_")
    assert trace.schema_version == "0.1.0"
    assert trace.steps[0].reasoning_summary is None


def test_invalid_step_type_raises_validation_error():
    with pytest.raises(ValidationError):
        make_step(1, "not_a_real_step_type", StepStatus.ok)


def test_json_serialization_round_trips():
    trace = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])
    payload = trace.model_dump_json()

    parsed = AgentTrace.model_validate_json(payload)
    assert parsed.trace_id == trace.trace_id
    assert parsed.steps[0].step_type == StepType.test_run
