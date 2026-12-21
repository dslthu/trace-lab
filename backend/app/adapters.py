from __future__ import annotations

import difflib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .evaluator import evaluate_trace
from .mock_agent import run_mock_agent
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

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|unittest|npm\s+test|pnpm\s+test|cargo\s+test|go\s+test)\b")


def sanitize_reasoning_summary(text: str | None, max_chars: int = 400) -> str | None:
    """Strip raw <think> blocks and bound reasoning summaries to concise, non-CoT text."""
    if not text:
        return None
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def _parse_timestamp(value: Any, fallback: datetime) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, str) and value.strip():
        normalized = value.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return fallback
    return fallback


def _parse_json_or_jsonl(payload: str | dict[str, Any] | list[Any]) -> dict[str, Any] | list[Any]:
    if isinstance(payload, (dict, list)):
        return payload
    text = payload.strip()
    if not text:
        raise ValueError("Empty trace payload.")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    records: list[Any] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON/JSONL at line {line_no}: {exc.msg}") from exc
    if not records:
        raise ValueError("No valid JSON records found in payload.")
    return records


def _build_unified_diff(path: str, old_str: str, new_str: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_str.splitlines(keepends=True),
            new_str.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


class AgentAdapter(Protocol):
    name: str
    version: str

    def run(self, task: TaskMetadata, repo_root: Path) -> AgentTrace:
        ...


class MockAgentAdapter:
    name = "openhands-react"
    version = "0.2.0"

    def __init__(self, scenario: str = "passing_fix") -> None:
        self.scenario = scenario

    def run(self, task: TaskMetadata, repo_root: Path) -> AgentTrace:
        """Execute a deterministic sandboxed run and normalize events into AgentTrace."""
        trace = run_mock_agent(repo_root, scenario=self.scenario)
        trace.task = task
        trace.runtime.scaffold = self.name
        trace.runtime.agent_version = self.version
        return trace


class CanonicalTraceAdapter:
    format_id = "canonical"
    description = "Native TraceLab AgentTrace JSON document (validates schema and recomputes evaluation metrics)."

    def parse(self, payload: str | dict[str, Any] | list[Any]) -> AgentTrace:
        data = _parse_json_or_jsonl(payload)
        if not isinstance(data, dict):
            raise ValueError("Canonical trace payload must be a JSON object.")
        if not data.get("trace_id"):
            data = {**data, "trace_id": new_run_id("trace")}
        trace = AgentTrace.model_validate(data)
        for step in trace.steps:
            step.reasoning_summary = sanitize_reasoning_summary(step.reasoning_summary)
        trace.metrics = evaluate_trace(trace)
        return trace


class OpenHandsAdapter:
    format_id = "openhands"
    description = "OpenHands event-stream JSON or JSONL (FileReadAction, FileEditAction, CmdRunAction, observations)."

    def parse(self, payload: str | dict[str, Any] | list[Any]) -> AgentTrace:
        raw = _parse_json_or_jsonl(payload)
        metadata: dict[str, Any] = {}
        if isinstance(raw, dict):
            events = raw.get("events") or raw.get("history")
            if not isinstance(events, list):
                raise ValueError("OpenHands JSON object must contain an 'events' or 'history' list.")
            metadata = {k: v for k, v in raw.items() if k not in {"events", "history"}}
        elif isinstance(raw, list):
            events = raw
        else:
            raise ValueError("Unsupported OpenHands payload structure.")

        if not events:
            raise ValueError("OpenHands event stream cannot be empty.")

        # Pair observations by cause (action event id) when available
        observations_by_cause: dict[Any, dict[str, Any]] = {}
        for ev in events:
            if isinstance(ev, dict) and "observation" in ev and ev.get("cause") is not None:
                observations_by_cause[ev["cause"]] = ev

        started_at = _parse_timestamp(events[0].get("timestamp") if isinstance(events[0], dict) else None, now_utc())
        ended_at = _parse_timestamp(events[-1].get("timestamp") if isinstance(events[-1], dict) else None, started_at)

        task_prompt = metadata.get("prompt") or "Imported OpenHands trajectory"
        for ev in events:
            if isinstance(ev, dict) and ev.get("source") == "user" and ev.get("action") == "message":
                content = (ev.get("args") or {}).get("content") or ev.get("message")
                if isinstance(content, str) and content.strip():
                    task_prompt = content.strip()
                    break

        steps: list[AgentStep] = []
        final_output: str | None = metadata.get("final_output")

        for idx, ev in enumerate(events):
            if not isinstance(ev, dict):
                continue
            action_name = ev.get("action")
            if not action_name:
                continue
            if ev.get("source") == "user" and action_name == "message":
                continue

            args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            obs_ev = observations_by_cause.get(ev.get("id"))
            if obs_ev is None and idx + 1 < len(events) and isinstance(events[idx + 1], dict):
                next_ev = events[idx + 1]
                if "observation" in next_ev and next_ev.get("cause") in {None, ev.get("id")}:
                    obs_ev = next_ev

            ts = _parse_timestamp(ev.get("timestamp"), started_at)
            thought = sanitize_reasoning_summary(args.get("thought") or ev.get("thought") or ev.get("message"))
            llm_metrics = ev.get("llm_metrics") if isinstance(ev.get("llm_metrics"), dict) else {}
            in_tokens = llm_metrics.get("input_tokens") or ev.get("input_tokens")
            out_tokens = llm_metrics.get("output_tokens") or ev.get("output_tokens")
            cached_tokens = (
                llm_metrics.get("cached_input_tokens")
                if llm_metrics.get("cached_input_tokens") is not None
                else llm_metrics.get("cache_read_tokens", ev.get("cached_input_tokens"))
            )
            latency_ms = llm_metrics.get("latency_ms") or ev.get("latency_ms") or 25

            obs_type = obs_ev.get("observation") if obs_ev else None
            obs_extras = (obs_ev.get("extras") or {}) if obs_ev and isinstance(obs_ev.get("extras"), dict) else {}
            obs_content = str(obs_ev.get("content", "")) if obs_ev else ""

            status = StepStatus.ok
            error_msg: str | None = None
            if obs_type == "error" or ev.get("error"):
                lowered = (obs_content or str(ev.get("error", ""))).lower()
                status = StepStatus.timeout if "timeout" in lowered or "timed out" in lowered else StepStatus.error
                error_msg = (obs_content or str(ev.get("error")))[:300]

            if action_name in {"read", "FileReadAction"}:
                file_path = str(args.get("path") or args.get("file_path") or "unknown")
                steps.append(
                    AgentStep(
                        step_id=len(steps) + 1,
                        step_type=StepType.file_read,
                        timestamp=ts,
                        status=status,
                        reasoning_summary=thought or f"Read file {file_path}.",
                        action={"operation": "read_file", "file_path": file_path},
                        observation={"file_path": file_path, "chars": len(obs_content)},
                        artifacts={"file_path": file_path, "content_preview": obs_content[:1500]},
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        cached_input_tokens=cached_tokens,
                        latency_ms=latency_ms,
                        error_message=error_msg,
                    )
                )
            elif action_name in {"edit", "write", "FileEditAction", "FileWriteAction"}:
                file_path = str(args.get("path") or args.get("file_path") or "unknown")
                diff = str(obs_extras.get("diff") or args.get("diff") or "")
                if not diff and ("old_str" in args or "new_str" in args):
                    diff = _build_unified_diff(file_path, str(args.get("old_str", "")), str(args.get("new_str", "")))
                steps.append(
                    AgentStep(
                        step_id=len(steps) + 1,
                        step_type=StepType.file_edit,
                        timestamp=ts,
                        status=status,
                        reasoning_summary=thought or f"Edited {file_path}.",
                        action={"operation": "edit_file", "file_path": file_path},
                        observation={"file_path": file_path, "status": obs_type or "edited"},
                        artifacts={"file_path": file_path, "diff": diff or obs_content[:1500]},
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        cached_input_tokens=cached_tokens,
                        latency_ms=latency_ms,
                        error_message=error_msg,
                    )
                )
            elif action_name in {"run", "CmdRunAction"}:
                command = str(args.get("command") or "")
                exit_code = obs_extras.get("exit_code", obs_ev.get("exit_code") if obs_ev else 0)
                if exit_code == -1 or (isinstance(obs_content, str) and "timed out" in obs_content.lower()):
                    status = StepStatus.timeout
                    error_msg = error_msg or "Command execution timed out."

                if _TEST_CMD_RE.search(command):
                    passed = status == StepStatus.ok and exit_code == 0
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.test_run,
                            timestamp=ts,
                            status=status,
                            reasoning_summary=thought or f"Executed test command `{command}`.",
                            action={"command": command},
                            observation={"command": command, "returncode": exit_code, "passed": passed},
                            artifacts={"stdout": obs_content, "stderr": str(obs_extras.get("stderr", ""))},
                            input_tokens=in_tokens,
                            output_tokens=out_tokens,
                            cached_input_tokens=cached_tokens,
                            latency_ms=latency_ms,
                            error_message=error_msg,
                        )
                    )
                else:
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.tool_call,
                            timestamp=ts,
                            status=status,
                            reasoning_summary=thought or f"Ran shell command `{command}`.",
                            action={"tool": "bash", "command": command},
                            observation={"command": command, "returncode": exit_code},
                            artifacts={"stdout": obs_content},
                            input_tokens=in_tokens,
                            output_tokens=out_tokens,
                            cached_input_tokens=cached_tokens,
                            latency_ms=latency_ms,
                            error_message=error_msg,
                        )
                    )
            elif action_name in {"finish", "AgentFinishAction"}:
                final_output = str(args.get("final_thought") or args.get("outputs") or ev.get("message") or "Finished.")
                steps.append(
                    AgentStep(
                        step_id=len(steps) + 1,
                        step_type=StepType.final,
                        timestamp=ts,
                        status=status,
                        reasoning_summary=thought or "Completed OpenHands task execution.",
                        action={"action": "finish"},
                        observation={"final_output": final_output},
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        cached_input_tokens=cached_tokens,
                        latency_ms=latency_ms,
                    )
                )
            else:
                steps.append(
                    AgentStep(
                        step_id=len(steps) + 1,
                        step_type=StepType.model_call,
                        timestamp=ts,
                        status=status,
                        reasoning_summary=thought or sanitize_reasoning_summary(str(args.get("content", ""))) or action_name,
                        action={"action": str(action_name)},
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        cached_input_tokens=cached_tokens,
                        latency_ms=latency_ms,
                        error_message=error_msg,
                    )
                )

        if not steps:
            raise ValueError("No actionable agent steps found in OpenHands event stream.")

        trace = AgentTrace(
            trace_id=str(metadata.get("trace_id") or new_run_id("trace")),
            task=TaskMetadata(
                task_id=str(metadata.get("task_id") or "openhands_imported_task"),
                dataset=str(metadata.get("dataset") or "openhands_import"),
                repo_name=str(metadata.get("repo_name") or "workspace_repo"),
                prompt=str(task_prompt),
                expected_answer=metadata.get("expected_answer"),
                metadata={"source_adapter": "openhands"},
            ),
            runtime=RuntimeMetadata(
                run_id=str(metadata.get("run_id") or new_run_id("run")),
                model=str(metadata.get("model") or "openhands-agent-model"),
                scaffold=str(metadata.get("scaffold") or "openhands"),
                agent_version=str(metadata.get("agent_version") or "0.28.0"),
                container_image=metadata.get("container_image"),
                git_commit=metadata.get("git_commit"),
                started_at=started_at,
                ended_at=ended_at,
            ),
            steps=steps,
            final_output=final_output or "Imported OpenHands trajectory.",
        )
        trace.metrics = evaluate_trace(trace)
        return trace


class OpenAICompatibleAdapter:
    format_id = "openai"
    description = "OpenAI-compatible chat & tool_calls JSON/JSONL logs (messages, tool_calls, tool outputs, token usage)."

    def parse(self, payload: str | dict[str, Any] | list[Any]) -> AgentTrace:
        raw = _parse_json_or_jsonl(payload)
        meta: dict[str, Any] = {}
        if isinstance(raw, dict):
            messages = raw.get("messages")
            if not isinstance(messages, list):
                raise ValueError("OpenAI trajectory JSON object must contain a 'messages' array.")
            meta = {k: v for k, v in raw.items() if k != "messages"}
        elif isinstance(raw, list):
            messages = raw
        else:
            raise ValueError("Unsupported OpenAI trajectory structure.")

        if not messages:
            raise ValueError("OpenAI messages list cannot be empty.")

        tool_outputs: dict[str, dict[str, Any]] = {}
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "tool" and msg.get("tool_call_id"):
                tool_outputs[str(msg["tool_call_id"])] = msg

        started_at = _parse_timestamp(meta.get("started_at"), now_utc())
        prompt_text = str(meta.get("prompt") or "")
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user" and not prompt_text:
                prompt_text = str(msg.get("content") or "").strip()
                break

        steps: list[AgentStep] = []
        final_output: str | None = None

        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue

            ts = _parse_timestamp(msg.get("timestamp"), started_at)
            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            in_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
            out_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
            prompt_details = (
                usage.get("prompt_tokens_details")
                if isinstance(usage.get("prompt_tokens_details"), dict)
                else {}
            )
            cached_tokens = (
                prompt_details.get("cached_tokens")
                if prompt_details.get("cached_tokens") is not None
                else usage.get("cached_tokens", usage.get("cached_input_tokens"))
            )
            turn_latency = int(msg.get("latency_ms") or 45)
            content_summary = sanitize_reasoning_summary(
                msg.get("content") if isinstance(msg.get("content"), str) else None
            )
            tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []

            if not tool_calls:
                is_last_assistant = msg is next(
                    (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "assistant"),
                    None,
                )
                if is_last_assistant:
                    final_output = str(msg.get("content") or "Completed.").strip()
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.final,
                            timestamp=ts,
                            status=StepStatus.ok,
                            reasoning_summary=content_summary or "Emitted final assistant response.",
                            observation={"final_output": final_output[:500]},
                            input_tokens=in_tokens,
                            output_tokens=out_tokens,
                            cached_input_tokens=cached_tokens,
                            latency_ms=turn_latency,
                        )
                    )
                else:
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.model_call,
                            timestamp=ts,
                            status=StepStatus.ok,
                            reasoning_summary=content_summary or "Assistant reasoning step.",
                            action={"intent": "reason"},
                            input_tokens=in_tokens,
                            output_tokens=out_tokens,
                            cached_input_tokens=cached_tokens,
                            latency_ms=turn_latency,
                        )
                    )
                continue

            # Record assistant planning tokens on the first tool call of the turn
            for tc_idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fn_name = str(fn.get("name") or tc.get("name") or "tool")
                raw_args = fn.get("arguments", tc.get("arguments", {}))
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args = {"raw_arguments": raw_args}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}

                tc_id = str(tc.get("id") or "")
                tool_resp = tool_outputs.get(tc_id, {})
                raw_tool_content = tool_resp.get("content", "")
                tool_text = (
                    raw_tool_content
                    if isinstance(raw_tool_content, str)
                    else json.dumps(raw_tool_content, ensure_ascii=False)
                )
                tool_latency = int(tool_resp.get("latency_ms") or (turn_latency if tc_idx == 0 else 20))
                step_in_tokens = in_tokens if tc_idx == 0 else None
                step_out_tokens = out_tokens if tc_idx == 0 else None
                step_cached_tokens = cached_tokens if tc_idx == 0 else None

                status = StepStatus.ok
                error_msg: str | None = None
                if tool_resp.get("status") == "timeout" or "timed out" in tool_text.lower() or "timeouterror" in tool_text.lower():
                    status = StepStatus.timeout
                    error_msg = tool_resp.get("error") or tool_text[:240]
                elif tool_resp.get("status") == "error" or tool_resp.get("is_error") is True:
                    status = StepStatus.error
                    error_msg = tool_resp.get("error") or tool_text[:240]

                lowered_fn = fn_name.lower()
                command_arg = str(args.get("command") or args.get("cmd") or "")

                if lowered_fn in {"read_file", "view_file", "open_file", "cat"}:
                    file_path = str(args.get("file_path") or args.get("path") or "unknown")
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.file_read,
                            timestamp=ts,
                            status=status,
                            reasoning_summary=content_summary or f"Called {fn_name} on {file_path}.",
                            action={"tool": fn_name, "file_path": file_path},
                            observation={"file_path": file_path, "chars": len(tool_text)},
                            artifacts={"file_path": file_path, "content_preview": tool_text[:1500]},
                            input_tokens=step_in_tokens,
                            output_tokens=step_out_tokens,
                            cached_input_tokens=step_cached_tokens,
                            latency_ms=tool_latency,
                            error_message=error_msg,
                        )
                    )
                elif lowered_fn in {"edit_file", "apply_patch", "str_replace_editor", "write_file", "patch_file"}:
                    file_path = str(args.get("file_path") or args.get("path") or "unknown")
                    diff = str(args.get("diff") or args.get("patch") or "")
                    if not diff and ("old_str" in args or "new_str" in args):
                        diff = _build_unified_diff(file_path, str(args.get("old_str", "")), str(args.get("new_str", "")))
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.file_edit,
                            timestamp=ts,
                            status=status,
                            reasoning_summary=content_summary or f"Applied edit to {file_path} via {fn_name}.",
                            action={"tool": fn_name, "file_path": file_path},
                            observation={"file_path": file_path, "result": tool_text[:200]},
                            artifacts={"file_path": file_path, "diff": diff or tool_text[:1500]},
                            input_tokens=step_in_tokens,
                            output_tokens=step_out_tokens,
                            cached_input_tokens=step_cached_tokens,
                            latency_ms=tool_latency,
                            error_message=error_msg,
                        )
                    )
                elif lowered_fn in {"run_tests", "pytest"} or (
                    lowered_fn in {"bash", "run_command", "shell"} and _TEST_CMD_RE.search(command_arg)
                ):
                    cmd = command_arg or fn_name
                    returncode = tool_resp.get("returncode")
                    if returncode is None:
                        returncode = 0 if (status == StepStatus.ok and "failed" not in tool_text.lower() and "error" not in tool_text.lower()) else 1
                    passed = status == StepStatus.ok and returncode == 0
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.test_run,
                            timestamp=ts,
                            status=status,
                            reasoning_summary=content_summary or f"Executed test command `{cmd}`.",
                            action={"tool": fn_name, "command": cmd},
                            observation={"command": cmd, "returncode": returncode, "passed": passed},
                            artifacts={"stdout": tool_text, "stderr": str(tool_resp.get("stderr", ""))},
                            input_tokens=step_in_tokens,
                            output_tokens=step_out_tokens,
                            cached_input_tokens=step_cached_tokens,
                            latency_ms=tool_latency,
                            error_message=error_msg,
                        )
                    )
                else:
                    steps.append(
                        AgentStep(
                            step_id=len(steps) + 1,
                            step_type=StepType.tool_call,
                            timestamp=ts,
                            status=status,
                            reasoning_summary=content_summary or f"Invoked tool `{fn_name}`.",
                            action={"tool": fn_name, "arguments": args},
                            observation={"output": tool_text[:500]},
                            artifacts={"raw_output": tool_text[:1500]} if tool_text else None,
                            input_tokens=step_in_tokens,
                            output_tokens=step_out_tokens,
                            cached_input_tokens=step_cached_tokens,
                            latency_ms=tool_latency,
                            error_message=error_msg,
                        )
                    )

        if not steps:
            raise ValueError("No assistant turns or tool calls found in OpenAI trajectory.")

        trace = AgentTrace(
            trace_id=str(meta.get("trace_id") or new_run_id("trace")),
            task=TaskMetadata(
                task_id=str(meta.get("task_id") or "openai_imported_task"),
                dataset=str(meta.get("dataset") or "openai_tool_logs"),
                repo_name=str(meta.get("repo_name") or "service_repo"),
                prompt=prompt_text or "Imported OpenAI tool-calling trajectory",
                expected_answer=meta.get("expected_answer"),
                metadata={"source_adapter": "openai"},
            ),
            runtime=RuntimeMetadata(
                run_id=str(meta.get("run_id") or new_run_id("run")),
                model=str(meta.get("model") or "gpt-4.1-mini"),
                scaffold=str(meta.get("scaffold") or "openai-tool-runner"),
                agent_version=str(meta.get("agent_version") or "1.0.0"),
                container_image=meta.get("container_image"),
                git_commit=meta.get("git_commit"),
                started_at=started_at,
                ended_at=now_utc(),
            ),
            steps=steps,
            final_output=final_output or "Completed OpenAI tool-calling session.",
        )
        trace.metrics = evaluate_trace(trace)
        return trace


INGESTION_ADAPTERS: dict[str, CanonicalTraceAdapter | OpenHandsAdapter | OpenAICompatibleAdapter] = {
    "canonical": CanonicalTraceAdapter(),
    "openhands": OpenHandsAdapter(),
    "openai": OpenAICompatibleAdapter(),
}


def detect_trace_format(payload: str | dict[str, Any] | list[Any]) -> str:
    parsed = _parse_json_or_jsonl(payload)
    if isinstance(parsed, dict):
        if "steps" in parsed and ("task" in parsed or "schema_version" in parsed):
            return "canonical"
        if "events" in parsed or "history" in parsed:
            return "openhands"
        if "messages" in parsed:
            return "openai"
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        first = parsed[0]
        if "action" in first or "observation" in first:
            return "openhands"
        if "role" in first:
            return "openai"
    raise ValueError("Unable to auto-detect trajectory format. Specify 'canonical', 'openhands', or 'openai'.")


def ingest_trace(payload: str | dict[str, Any] | list[Any], adapter_format: str = "auto") -> AgentTrace:
    fmt = detect_trace_format(payload) if adapter_format == "auto" else adapter_format
    adapter = INGESTION_ADAPTERS.get(fmt)
    if adapter is None:
        raise ValueError(f"Unsupported adapter format: '{adapter_format}'. Choose auto, canonical, openhands, or openai.")
    return adapter.parse(payload)


def list_supported_adapters() -> list[dict[str, str]]:
    return [
        {
            "id": "auto",
            "description": "Auto-detect trajectory format from JSON or JSONL structure.",
        },
        *[
            {"id": key, "description": adapter.description}
            for key, adapter in INGESTION_ADAPTERS.items()
        ],
    ]
