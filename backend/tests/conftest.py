from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.mock_agent import BUGGY_DIVIDE, FIXED_DIVIDE
from backend.app.schemas import (
    AgentStep,
    AgentTrace,
    RuntimeMetadata,
    StepStatus,
    StepType,
    TaskMetadata,
    new_run_id,
    now_utc,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOY_REPO_ROOT = PROJECT_ROOT / "examples" / "repos" / "toy_repo"
CALCULATOR_PATH = TOY_REPO_ROOT / "calculator.py"


def reset_toy_repo_to_buggy() -> None:
    content = CALCULATOR_PATH.read_text(encoding="utf-8")
    if FIXED_DIVIDE in content:
        content = content.replace(FIXED_DIVIDE, BUGGY_DIVIDE)
    CALCULATOR_PATH.write_text(content, encoding="utf-8")


@pytest.fixture
def buggy_toy_repo():
    reset_toy_repo_to_buggy()
    yield TOY_REPO_ROOT
    reset_toy_repo_to_buggy()


def make_step(
    step_id: int,
    step_type: StepType | str,
    status: StepStatus | str = StepStatus.ok,
    observation: dict | None = None,
) -> AgentStep:
    return AgentStep(
        step_id=step_id,
        step_type=step_type,
        timestamp=now_utc(),
        status=status,
        observation=observation,
        latency_ms=10,
    )


def make_trace(steps: list[AgentStep] | None = None) -> AgentTrace:
    return AgentTrace(
        trace_id=new_run_id("trace"),
        task=TaskMetadata(
            task_id="task_test",
            dataset="synthetic_unit",
            repo_name="toy_repo",
            prompt="Synthetic unit test task.",
            expected_answer=None,
            metadata={},
        ),
        runtime=RuntimeMetadata(
            run_id=new_run_id("run"),
            model="mock-code-model",
            scaffold="mock-agent-scaffold",
            agent_version="0.1.0",
            started_at=now_utc(),
        ),
        steps=steps or [],
        final_output="Synthetic final output.",
    )

