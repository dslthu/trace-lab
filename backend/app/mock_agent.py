from __future__ import annotations

import difflib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .evaluator import evaluate_trace
from .schemas import (
    AgentStep,
    AgentTrace,
    RuntimeMetadata,
    StepStatus,
    StepType,
    TaskMetadata,
    new_run_id,
    now_utc,
)

BUGGY_DIVIDE = "return a * b  # BUG: should divide, not multiply"
FIXED_DIVIDE = "return a / b"
WRONG_DIVIDE = "return b / a  # BUG: reversed operands"

SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    "passing_fix": {
        "id": "passing_fix",
        "title": "Verified Repair (v2.1)",
        "model": "code-agent-v2.1",
        "scaffold": "openhands-react",
        "agent_version": "0.2.1",
        "git_commit": "a81f4c2",
        "description": "Reads context, reproduces failing unit test, applies minimal patch, and verifies 5/5 tests pass.",
        "expected_success": True,
        "expected_tags": [],
    },
    "edit_before_read": {
        "id": "edit_before_read",
        "title": "Blind Patch Regression (v1.0)",
        "model": "code-agent-v1.0",
        "scaffold": "direct-patch-runner",
        "agent_version": "0.1.0",
        "git_commit": "3d09b11",
        "description": "Applies an ungrounded patch before reading file context, reversing operands and leaving tests failing.",
        "expected_success": False,
        "expected_tags": ["test_failure_unresolved", "no_file_read_before_edit", "ineffective_edit"],
    },
    "retrieval_loop": {
        "id": "retrieval_loop",
        "title": "Context Thrashing & Loop (v1.4)",
        "model": "code-agent-v1.4",
        "scaffold": "react-search-agent",
        "agent_version": "0.1.4",
        "git_commit": "5f22e90",
        "description": "Resolves the bug eventually, but wastes tokens in redundant consecutive file reads (>5 reads + loop).",
        "expected_success": True,
        "expected_tags": ["excessive_file_reads", "repeated_action_loop"],
    },
    "tool_timeout": {
        "id": "tool_timeout",
        "title": "Sandbox Runner Timeout (v2.0)",
        "model": "code-agent-v2.0",
        "scaffold": "openhands-react",
        "agent_version": "0.2.0",
        "git_commit": "9c40d18",
        "description": "Encounters a subprocess timeout during test verification after attempting an incomplete edit.",
        "expected_success": False,
        "expected_tags": ["test_failure_unresolved", "tool_error", "ineffective_edit"],
    },
    "no_tests_run": {
        "id": "no_tests_run",
        "title": "Unverified Patch (v1.2-fast)",
        "model": "code-agent-v1.2-fast",
        "scaffold": "fast-edit-agent",
        "agent_version": "0.1.2",
        "git_commit": "4e17a05",
        "description": "Patches divide implementation after reading source but exits early without running pytest verification.",
        "expected_success": False,
        "expected_tags": ["no_tests_run"],
    },
}


def list_scenarios() -> list[dict[str, Any]]:
    return list(SCENARIO_SPECS.values())


def _make_step(
    steps: list[AgentStep],
    step_type: StepType,
    status: StepStatus = StepStatus.ok,
    reasoning_summary: str | None = None,
    action: dict[str, Any] | None = None,
    observation: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    error_message: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_ms: int | None = None,
) -> AgentStep:
    step = AgentStep(
        step_id=len(steps) + 1,
        step_type=step_type,
        timestamp=now_utc(),
        status=status,
        reasoning_summary=reasoning_summary,
        action=action,
        observation=observation,
        artifacts=artifacts,
        error_message=error_message,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )
    steps.append(step)
    return step


def _sanitize_output(text: str, sandbox_repo: Path, display_repo_name: str) -> str:
    sanitized = text.replace(str(sandbox_repo.resolve()), f"/workspace/{display_repo_name}")
    sanitized = sanitized.replace(str(sandbox_repo), f"/workspace/{display_repo_name}")
    return sanitized


def _parse_pytest_counts(stdout: str) -> tuple[int | None, int | None]:
    passed_match = re.search(r"(\d+)\s+passed", stdout)
    failed_match = re.search(r"(\d+)\s+failed", stdout)
    error_match = re.search(r"(\d+)\s+error", stdout)
    if not passed_match and not failed_match and not error_match:
        return None, None
    passed = int(passed_match.group(1)) if passed_match else 0
    failed = int(failed_match.group(1)) if failed_match else 0
    errors = int(error_match.group(1)) if error_match else 0
    return passed, passed + failed + errors


def _read_file_step(
    steps: list[AgentStep],
    sandbox_repo: Path,
    relative_path: str,
    summary: str | None = None,
    latency_ms: int = 8,
) -> str:
    path = sandbox_repo / relative_path
    content = path.read_text(encoding="utf-8")
    _make_step(
        steps,
        StepType.file_read,
        reasoning_summary=summary or f"Read {relative_path} to inspect implementation details.",
        action={"operation": "read_file", "file_path": relative_path},
        observation={"file_path": relative_path, "line_count": len(content.splitlines())},
        artifacts={"file_path": relative_path, "content_preview": content[:1500]},
        latency_ms=latency_ms,
    )
    return content


def _run_pytest_step(steps: list[AgentStep], sandbox_repo: Path, display_repo_name: str) -> bool:
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=sandbox_repo,
            capture_output=True,
            text=True,
            timeout=10,
        )
        passed = completed.returncode == 0
        stdout = _sanitize_output(completed.stdout, sandbox_repo, display_repo_name)
        stderr = _sanitize_output(completed.stderr, sandbox_repo, display_repo_name)
        passed_tests, total_tests = _parse_pytest_counts(stdout)
        obs: dict[str, Any] = {
            "command": "pytest -q",
            "returncode": completed.returncode,
            "passed": passed,
        }
        if passed_tests is not None and total_tests is not None:
            obs["passed_tests"] = passed_tests
            obs["total_tests"] = total_tests

        _make_step(
            steps,
            StepType.test_run,
            status=StepStatus.ok,
            reasoning_summary="Executed pytest test suite in isolated workspace and captured results.",
            action={"command": "pytest -q"},
            observation=obs,
            artifacts={"stdout": stdout, "stderr": stderr},
            latency_ms=280,
        )
        return passed
    except subprocess.TimeoutExpired as exc:
        stdout = _sanitize_output(exc.stdout or "", sandbox_repo, display_repo_name)
        stderr = _sanitize_output(exc.stderr or "", sandbox_repo, display_repo_name)
        _make_step(
            steps,
            StepType.test_run,
            status=StepStatus.timeout,
            reasoning_summary="Test suite execution timed out inside sandbox runner.",
            action={"command": "pytest -q"},
            observation={"command": "pytest -q", "returncode": None, "passed": False},
            artifacts={"stdout": stdout, "stderr": stderr},
            error_message="pytest timed out after 10000ms",
            latency_ms=10_000,
        )
        return False


def _apply_patch_step(
    steps: list[AgentStep],
    sandbox_repo: Path,
    target_snippet: str,
    replacement_snippet: str,
    summary: str,
) -> bool:
    calculator_path = sandbox_repo / "calculator.py"
    before = calculator_path.read_text(encoding="utf-8")
    after = before.replace(target_snippet, replacement_snippet)
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="a/calculator.py",
            tofile="b/calculator.py",
        )
    )

    if before == after:
        _make_step(
            steps,
            StepType.file_edit,
            status=StepStatus.error,
            reasoning_summary="Patch target pattern was not matched in calculator.py.",
            action={"operation": "edit_file", "file_path": "calculator.py"},
            artifacts={"file_path": "calculator.py", "diff": ""},
            error_message="target snippet not found",
            latency_ms=12,
        )
        return False

    calculator_path.write_text(after, encoding="utf-8")
    _make_step(
        steps,
        StepType.file_edit,
        reasoning_summary=summary,
        action={"operation": "edit_file", "file_path": "calculator.py"},
        observation={"file_path": "calculator.py", "patched": True},
        artifacts={"file_path": "calculator.py", "diff": diff},
        latency_ms=16,
    )
    return True


def _execute_scenario(
    scenario: str,
    steps: list[AgentStep],
    sandbox_repo: Path,
    display_repo_name: str,
) -> str:
    if scenario == "passing_fix":
        _make_step(
            steps,
            StepType.model_call,
            reasoning_summary="Plan: inspect calculator.py and test suite, reproduce failure via pytest, and patch divide.",
            action={"intent": "plan"},
            input_tokens=195,
            output_tokens=52,
            latency_ms=42,
        )
        _read_file_step(steps, sandbox_repo, "calculator.py")
        _read_file_step(steps, sandbox_repo, "tests/test_calculator.py")
        if not _run_pytest_step(steps, sandbox_repo, display_repo_name):
            _make_step(
                steps,
                StepType.model_call,
                reasoning_summary="Test failure isolated to divide(8, 2) returning 16. Replace multiplication with true division.",
                action={"intent": "diagnose_and_patch", "target": "calculator.py:divide"},
                input_tokens=340,
                output_tokens=64,
                latency_ms=55,
            )
            _apply_patch_step(
                steps,
                sandbox_repo,
                BUGGY_DIVIDE,
                FIXED_DIVIDE,
                "Replaced erroneous multiplication `a * b` with `a / b` in calculator.divide.",
            )
            final_passed = _run_pytest_step(steps, sandbox_repo, display_repo_name)
        else:
            final_passed = True
        return (
            "Repaired calculator.divide regression and verified all 5 unit tests pass."
            if final_passed
            else "Calculator divide regression remained unresolved after patch."
        )

    if scenario == "edit_before_read":
        _make_step(
            steps,
            StepType.model_call,
            reasoning_summary="Hypothesis: patch divide directly without reading repository files to minimize latency.",
            action={"intent": "direct_patch"},
            input_tokens=160,
            output_tokens=48,
            latency_ms=38,
        )
        _apply_patch_step(
            steps,
            sandbox_repo,
            BUGGY_DIVIDE,
            WRONG_DIVIDE,
            "Applied speculative division patch without inspecting function signature or unit tests.",
        )
        _read_file_step(
            steps,
            sandbox_repo,
            "calculator.py",
            summary="Read calculator.py after applying speculative edit.",
        )
        _run_pytest_step(steps, sandbox_repo, display_repo_name)
        return "Halted after single edit budget: test_divide failed with AssertionError (0.25 != 4)."

    if scenario == "retrieval_loop":
        _make_step(
            steps,
            StepType.model_call,
            reasoning_summary="Plan: enumerate repository structure and gather exhaustive context before running tests.",
            action={"intent": "broad_search"},
            input_tokens=210,
            output_tokens=60,
            latency_ms=48,
        )
        _make_step(
            steps,
            StepType.tool_call,
            reasoning_summary="Listed files in workspace directory.",
            action={"tool": "list_dir", "path": "."},
            observation={"entries": ["calculator.py", "tests/test_calculator.py"]},
            latency_ms=14,
        )
        # 6 file reads including consecutive identical reads to trigger excessive_file_reads + repeated_action_loop
        _read_file_step(steps, sandbox_repo, "calculator.py", latency_ms=10)
        _read_file_step(
            steps,
            sandbox_repo,
            "calculator.py",
            summary="Re-read calculator.py due to missing context cache window.",
            latency_ms=11,
        )
        _read_file_step(steps, sandbox_repo, "tests/test_calculator.py", latency_ms=10)
        _read_file_step(
            steps,
            sandbox_repo,
            "tests/test_calculator.py",
            summary="Re-read tests/test_calculator.py while checking edge-case assertions.",
            latency_ms=12,
        )
        _make_step(
            steps,
            StepType.model_call,
            reasoning_summary="Context window re-summarization after repeated file inspections.",
            action={"intent": "replan"},
            input_tokens=680,
            output_tokens=115,
            latency_ms=165,
        )
        _read_file_step(steps, sandbox_repo, "calculator.py", latency_ms=9)
        _read_file_step(steps, sandbox_repo, "tests/test_calculator.py", latency_ms=9)
        _run_pytest_step(steps, sandbox_repo, display_repo_name)
        _make_step(
            steps,
            StepType.model_call,
            reasoning_summary="Confirmed divide bug; generating patch for calculator.py.",
            action={"intent": "patch"},
            input_tokens=790,
            output_tokens=78,
            latency_ms=140,
        )
        _apply_patch_step(
            steps,
            sandbox_repo,
            BUGGY_DIVIDE,
            FIXED_DIVIDE,
            "Patched divide function to return `a / b`.",
        )
        _run_pytest_step(steps, sandbox_repo, display_repo_name)
        return "Tests pass (5/5), though execution incurred redundant retrieval loops and elevated token usage."

    if scenario == "tool_timeout":
        _make_step(
            steps,
            StepType.model_call,
            reasoning_summary="Plan: inspect files, run coverage-instrumented pytest, and apply fix.",
            action={"intent": "plan"},
            input_tokens=190,
            output_tokens=50,
            latency_ms=44,
        )
        _read_file_step(steps, sandbox_repo, "calculator.py")
        _read_file_step(steps, sandbox_repo, "tests/test_calculator.py")
        _make_step(
            steps,
            StepType.tool_call,
            status=StepStatus.timeout,
            reasoning_summary="Invoked background coverage indexer, which stalled waiting on worker lock.",
            action={"tool": "coverage_indexer", "command": "pytest --cov=calculator --forked"},
            observation={"returncode": None, "timed_out": True},
            artifacts={"stdout": "", "stderr": "TimeoutError: sandbox subprocess exceeded 4500ms deadline"},
            error_message="Tool execution timed out after 4500ms",
            latency_ms=4500,
        )
        _apply_patch_step(
            steps,
            sandbox_repo,
            BUGGY_DIVIDE,
            WRONG_DIVIDE,
            "Applied fallback edit without baseline test output due to runner timeout.",
        )
        _make_step(
            steps,
            StepType.test_run,
            status=StepStatus.timeout,
            reasoning_summary="Final verification test run timed out in degraded container runner.",
            action={"command": "pytest -q"},
            observation={"command": "pytest -q", "returncode": None, "passed": False},
            artifacts={
                "stdout": "collecting ... collected 5 items\ntests/test_calculator.py ...",
                "stderr": "RunnerTimeoutError: test container unresponsive after 5000ms",
            },
            error_message="pytest verification timed out after 5000ms",
            latency_ms=5000,
        )
        return "Aborted run: sandbox test runner timed out twice, leaving patch unverified and failing."

    if scenario == "no_tests_run":
        _make_step(
            steps,
            StepType.model_call,
            reasoning_summary="Fast-path mode: inspect calculator.py and patch divide directly without test execution.",
            action={"intent": "fast_patch"},
            input_tokens=175,
            output_tokens=45,
            latency_ms=34,
        )
        _read_file_step(steps, sandbox_repo, "calculator.py")
        _apply_patch_step(
            steps,
            sandbox_repo,
            BUGGY_DIVIDE,
            FIXED_DIVIDE,
            "Updated calculator.divide to return `a / b`.",
        )
        return "Applied patch to calculator.py without executing test suite verification."

    raise ValueError(f"Unknown simulation scenario: '{scenario}'. Valid options: {', '.join(SCENARIO_SPECS)}")


def run_mock_agent(repo_root: Path, scenario: str = "passing_fix") -> AgentTrace:
    if scenario not in SCENARIO_SPECS:
        raise ValueError(f"Unknown simulation scenario: '{scenario}'. Valid options: {', '.join(SCENARIO_SPECS)}")

    spec = SCENARIO_SPECS[scenario]
    repo_root = repo_root.resolve()
    display_repo_name = repo_root.name
    started_at = now_utc()
    steps: list[AgentStep] = []

    trace = AgentTrace(
        trace_id=new_run_id("trace"),
        task=TaskMetadata(
            task_id="task_fix_calculator_divide",
            dataset="adlc_regression_suite",
            repo_name=display_repo_name,
            prompt="Diagnose and fix the arithmetic bug in calculator.divide while preserving zero-division handling.",
            expected_answer="divide(a, b) returns a / b and all 5 pytest cases pass.",
            metadata={"scenario": scenario, "scenario_title": spec["title"]},
        ),
        runtime=RuntimeMetadata(
            run_id=new_run_id("run"),
            model=spec["model"],
            scaffold=spec["scaffold"],
            agent_version=spec["agent_version"],
            container_image="tracelab/local-sandbox:0.2",
            git_commit=spec["git_commit"],
            started_at=started_at,
        ),
        steps=steps,
    )

    with tempfile.TemporaryDirectory(prefix="tracelab_sandbox_") as tmp_dir:
        sandbox_repo = Path(tmp_dir) / display_repo_name
        shutil.copytree(
            repo_root,
            sandbox_repo,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".DS_Store"),
        )
        # Ensure sandbox copy starts in the canonical buggy state without mutating repo_root
        calc_file = sandbox_repo / "calculator.py"
        if calc_file.exists():
            text = calc_file.read_text(encoding="utf-8")
            if BUGGY_DIVIDE not in text and FIXED_DIVIDE in text:
                calc_file.write_text(text.replace(FIXED_DIVIDE, BUGGY_DIVIDE), encoding="utf-8")

        final_output = _execute_scenario(scenario, steps, sandbox_repo, display_repo_name)

    trace.final_output = final_output
    _make_step(
        steps,
        StepType.final,
        reasoning_summary="Completed trajectory recording and emitted final outcome.",
        observation={"final_output": trace.final_output, "scenario": scenario},
        latency_ms=5,
    )
    trace.steps = steps
    trace.runtime.ended_at = now_utc()
    trace.metrics = evaluate_trace(trace)
    return trace


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2] / "examples" / "repos" / "toy_repo"


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else "passing_fix"
    print(run_mock_agent(_default_repo_root(), scenario=selected).model_dump_json(indent=2))
