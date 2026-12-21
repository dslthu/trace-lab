from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .schemas import AgentStep, AgentTrace, EvaluationMetrics, PrefixBreakEvent, StepStatus, StepType


FAILURE_TAG_DESCRIPTIONS: dict[str, str] = {
    "no_tests_run": "The agent never executed tests, leaving final correctness unverified.",
    "test_failure_unresolved": "The final test execution failed without resolving the regression.",
    "no_file_read_before_edit": "The agent edited one or more target files outside its causal read working set.",
    "excessive_file_reads": "The agent exhibited excessive file reads or high dead-context retrieval waste.",
    "repeated_action_loop": "The agent entered a period-k (k in 1..4) action-observation or edit-test oscillation loop.",
    "tool_error": "At least one tool or runtime execution step ended in an error or timeout.",
    "ineffective_edit": "The agent modified files but failed to bring the test suite to a passing state.",
    "prefix_cache_invalidation": "Mid-trajectory prompt mutation, truncation, schema drift, or KV eviction invalidated cached prefix tokens.",
}

FAILURE_TAG_CATEGORIES: dict[str, str] = {
    "no_tests_run": "verification",
    "test_failure_unresolved": "verification",
    "no_file_read_before_edit": "edit",
    "excessive_file_reads": "retrieval",
    "repeated_action_loop": "planning",
    "tool_error": "runtime",
    "ineffective_edit": "edit",
    "prefix_cache_invalidation": "runtime",
}

FAILURE_TAG_SEVERITIES: dict[str, str] = {
    "no_tests_run": "high",
    "test_failure_unresolved": "high",
    "no_file_read_before_edit": "medium",
    "excessive_file_reads": "low",
    "repeated_action_loop": "medium",
    "tool_error": "high",
    "ineffective_edit": "high",
    "prefix_cache_invalidation": "medium",
}

_WORKSPACE_PREFIX_RE = re.compile(r"^/+workspace/[^/]+/+")
_FAILED_LINE_RE = re.compile(r"(FAILED\s+\S+|AssertionError[^\n]*|[A-Za-z]+Error:[^\n]*)")


def _normalize_repo_path(raw_path: Any) -> str | None:
    if not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned or cleaned == "unknown":
        return None
    cleaned = _WORKSPACE_PREFIX_RE.sub("", cleaned)
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if cleaned.startswith(("a/", "b/")) and len(cleaned) > 2:
        cleaned = cleaned[2:]
    norm = str(PurePosixPath(cleaned))
    return None if norm in {".", ""} else norm


def _extract_file_path(step: AgentStep) -> str | None:
    for container in (step.action, step.observation, step.artifacts):
        if not isinstance(container, dict):
            continue
        for key in ("file_path", "path", "target_file"):
            norm = _normalize_repo_path(container.get(key))
            if norm:
                return norm
        args = container.get("arguments")
        if isinstance(args, dict):
            for key in ("file_path", "path", "target_file"):
                norm = _normalize_repo_path(args.get(key))
                if norm:
                    return norm
    return None


def _is_test_file(path: str) -> bool:
    lowered = path.lower()
    name = Path(lowered).name
    return (
        "/tests/" in f"/{lowered}"
        or "/test/" in f"/{lowered}"
        or name.startswith("test_")
        or name.endswith(("_test.py", ".spec.ts", ".test.ts", ".spec.tsx", ".test.tsx"))
    )


def _test_passed(step_observation: dict[str, Any] | None) -> bool:
    return bool(step_observation and step_observation.get("passed") is True)


def _compute_pass_rate(step_observation: dict[str, Any] | None, success: bool) -> float:
    if step_observation:
        passed_tests = step_observation.get("passed_tests")
        total_tests = step_observation.get("total_tests")
        if isinstance(passed_tests, (int, float)) and isinstance(total_tests, (int, float)) and total_tests > 0:
            return round(float(passed_tests) / float(total_tests), 4)
    return 1.0 if success else 0.0


def _extract_test_error_signature(step: AgentStep) -> str:
    obs = step.observation or {}
    art = step.artifacts or {}
    passed_tests = obs.get("passed_tests")
    total_tests = obs.get("total_tests")
    rc = obs.get("returncode")
    stdout = str(art.get("stdout") or obs.get("output") or "")
    stderr = str(art.get("stderr") or step.error_message or "")
    match = _FAILED_LINE_RE.search(stdout) or _FAILED_LINE_RE.search(stderr)
    err_token = match.group(1).strip()[:120] if match else f"rc={rc}"
    return f"{passed_tests}/{total_tests}:{err_token}"


def _canonical_action_str(action: dict[str, Any] | None) -> str:
    if not action:
        return ""
    return json.dumps(action, sort_keys=True, default=str)


def _detect_action_loop_period(trace: AgentTrace) -> int | None:
    """Detect generalized period-k (k in 1..4) action-observation & edit-test oscillation cycles."""
    period1_types = {StepType.file_read, StepType.file_edit, StepType.tool_call}
    for idx in range(1, len(trace.steps)):
        prev_step = trace.steps[idx - 1]
        curr_step = trace.steps[idx]
        if (
            curr_step.step_type in period1_types
            and prev_step.step_type == curr_step.step_type
            and curr_step.action
            and prev_step.action == curr_step.action
        ):
            return 1

    tracked_types = {StepType.file_read, StepType.file_edit, StepType.tool_call, StepType.test_run}
    op_steps = [s for s in trace.steps if s.step_type in tracked_types]
    if len(op_steps) < 4:
        return None

    exact_sigs: list[tuple[Any, ...]] = []
    stagnation_sigs: list[tuple[Any, ...]] = []

    for step in op_steps:
        act_str = _canonical_action_str(step.action)
        path = _extract_file_path(step)
        if step.step_type == StepType.test_run:
            passed = _test_passed(step.observation)
            err_sig = "PASS" if passed else _extract_test_error_signature(step)
            exact_sigs.append((step.step_type.value, act_str or "pytest", step.status.value, err_sig))
            if passed:
                stagnation_sigs.append(("test_pass", step.step_id))
            else:
                stagnation_sigs.append(("test_fail", err_sig))
        elif step.step_type == StepType.file_edit:
            diff_text = str((step.artifacts or {}).get("diff") or "")
            exact_sigs.append((step.step_type.value, act_str or f"anon_{step.step_id}", diff_text, step.status.value))
            stagnation_sigs.append(("file_edit", path or f"anon_{step.step_id}"))
        elif step.step_type == StepType.file_read:
            exact_sigs.append((step.step_type.value, act_str or f"anon_{step.step_id}", step.status.value))
            stagnation_sigs.append(("file_read", path or f"anon_{step.step_id}"))
        else:
            exact_sigs.append((step.step_type.value, act_str or f"anon_{step.step_id}", step.status.value))
            stagnation_sigs.append(("tool_call", act_str or f"anon_{step.step_id}"))

    n = len(op_steps)
    for k in (2, 3, 4):
        if 2 * k > n:
            continue
        for i in range(n - 2 * k + 1):
            if exact_sigs[i : i + k] == exact_sigs[i + k : i + 2 * k]:
                return k
            win1 = stagnation_sigs[i : i + k]
            win2 = stagnation_sigs[i + k : i + 2 * k]
            if win1 == win2 and any(sig[0] == "test_fail" for sig in win1):
                return k

    return None


def _analyze_causal_working_set(
    trace: AgentTrace,
) -> tuple[bool, list[str], float, list[str]]:
    """Track per-file causal read->edit provenance and dead-context retrieval waste."""
    read_files: set[str] = set()
    has_any_read = False
    has_ungrounded_edit = False
    ungrounded_edit_files: list[str] = []

    for step in trace.steps:
        if step.step_type == StepType.file_read:
            has_any_read = True
            path = _extract_file_path(step)
            if path:
                read_files.add(path)
        elif step.step_type == StepType.file_edit:
            target = _extract_file_path(step)
            if target is not None:
                if target not in read_files:
                    has_ungrounded_edit = True
                    if target not in ungrounded_edit_files:
                        ungrounded_edit_files.append(target)
            else:
                if not has_any_read:
                    has_ungrounded_edit = True

    read_indices = [idx for idx, s in enumerate(trace.steps) if s.step_type == StepType.file_read]
    if not read_indices:
        return has_ungrounded_edit, ungrounded_edit_files, 0.0, []

    has_any_test_run = any(s.step_type == StepType.test_run for s in trace.steps)

    # Precompute downstream causal text and edited paths after each step index
    clean_unread_cache: set[str] = set()
    dead_read_steps = 0
    productive_files: set[str] = set()
    observed_read_files_order: list[str] = []

    for idx, step in enumerate(trace.steps):
        if step.step_type == StepType.file_edit:
            edited_path = _extract_file_path(step)
            if edited_path:
                clean_unread_cache.discard(edited_path)
            continue

        if step.step_type != StepType.file_read:
            continue

        path = _extract_file_path(step)
        if path and path not in observed_read_files_order:
            observed_read_files_order.append(path)

        later_steps = trace.steps[idx + 1 :]
        if path is None:
            later_has_edit = any(s.step_type == StepType.file_edit for s in later_steps)
            if not later_has_edit:
                dead_read_steps += 1
            continue

        is_redundant_reread = path in clean_unread_cache
        clean_unread_cache.add(path)

        later_edited_same = any(
            s.step_type == StepType.file_edit and _extract_file_path(s) == path
            for s in later_steps
        )
        used_for_verification = _is_test_file(path) and has_any_test_run

        stem = Path(path).stem
        referenced_downstream = False
        if len(stem) >= 3 and not is_redundant_reread:
            for s in later_steps:
                if s.step_type == StepType.file_edit:
                    diff_blob = str((s.artifacts or {}).get("diff") or "")
                    if path in diff_blob or stem in diff_blob:
                        referenced_downstream = True
                        break
                elif s.step_type == StepType.test_run:
                    cmd_blob = str((s.action or {}).get("command") or "")
                    out_blob = str((s.artifacts or {}).get("stdout") or "")
                    if path in cmd_blob or path in out_blob:
                        referenced_downstream = True
                        break

        is_productive = (not is_redundant_reread) and (
            later_edited_same or used_for_verification or referenced_downstream
        )
        if is_productive:
            productive_files.add(path)
        else:
            dead_read_steps += 1

    dead_read_files = [p for p in observed_read_files_order if p not in productive_files]
    dead_context_ratio = round(dead_read_steps / len(read_indices), 4)
    return has_ungrounded_edit, ungrounded_edit_files, dead_context_ratio, dead_read_files


def _analyze_kv_prefix_cache(
    trace: AgentTrace,
) -> tuple[int, int, float | None, float, list[PrefixBreakEvent]]:
    """Compute multi-turn KV prefix cache hit rate, token amplification, and prefix-break events."""
    token_steps = [s for s in trace.steps if (s.input_tokens or 0) > 0]
    if not token_steps:
        return 0, 0, None, 1.0, []

    total_input = sum(int(s.input_tokens or 0) for s in token_steps)
    peak_input = max(int(s.input_tokens or 0) for s in token_steps)
    amplification = round(total_input / max(peak_input, 1), 4)

    has_cache_telemetry = any(s.cached_input_tokens is not None for s in token_steps)
    cached_total = sum(
        min(max(int(s.cached_input_tokens or 0), 0), int(s.input_tokens or 0))
        for s in token_steps
    )
    uncached_prefill = max(0, total_input - cached_total) if has_cache_telemetry else total_input
    hit_rate = round(cached_total / total_input, 4) if (has_cache_telemetry and total_input > 0) else None

    break_events: list[PrefixBreakEvent] = []
    prev_tool_schema_hash: str | None = None

    for idx, step in enumerate(token_steps):
        act = step.action or {}
        obs = step.observation or {}
        curr_schema_hash = str(act.get("tool_schema_hash") or obs.get("tool_schema_hash") or "") or None

        if idx == 0:
            prev_tool_schema_hash = curr_schema_hash
            continue

        prev_step = token_steps[idx - 1]
        prev_in = int(prev_step.input_tokens or 0)
        curr_in = int(step.input_tokens or 0)
        curr_cached = min(max(int(step.cached_input_tokens or 0), 0), curr_in)
        expected_prefix = min(prev_in, curr_in)

        explicit_cause = act.get("prefix_break_cause") or obs.get("prefix_break_cause")
        schema_mutated = (
            bool(prev_tool_schema_hash and curr_schema_hash and prev_tool_schema_hash != curr_schema_hash)
            or act.get("tool_schema_mutated") is True
            or obs.get("tool_schema_mutated") is True
        )
        shrunk_mid_history = curr_in < int(prev_in * 0.85) or act.get("context_compacted") is True

        cache_drop = (
            has_cache_telemetry
            and prev_in >= 256
            and curr_cached < int(expected_prefix * 0.5)
            and (expected_prefix - curr_cached) >= 256
        )

        if explicit_cause or schema_mutated or shrunk_mid_history or cache_drop:
            if explicit_cause in {
                "dynamic_prompt_injection",
                "mid_history_truncation",
                "tool_schema_mutation",
                "kv_cache_eviction_or_miss",
            }:
                cause = str(explicit_cause)
            elif schema_mutated:
                cause = "tool_schema_mutation"
            elif shrunk_mid_history:
                cause = "mid_history_truncation"
            elif (step.sandbox_idle_ms or 0) >= 5_000 or (prev_step.latency_ms or 0) >= 5_000:
                cause = "kv_cache_eviction_or_miss"
            else:
                cause = "dynamic_prompt_injection"

            invalidated = (
                max(0, expected_prefix - curr_cached)
                if has_cache_telemetry
                else max(0, prev_in - curr_in) if curr_in < prev_in else expected_prefix
            )
            detail_map = {
                "dynamic_prompt_injection": (
                    f"Step {step.step_id} invalidated {invalidated:,} prefix tokens near prompt header "
                    f"(cached={curr_cached:,} vs expected>={expected_prefix:,})."
                ),
                "mid_history_truncation": (
                    f"Step {step.step_id} mutated/truncated mid-history context ({prev_in:,} -> {curr_in:,} tok), "
                    f"forcing {invalidated:,} tokens of uncached re-prefill."
                ),
                "tool_schema_mutation": (
                    f"Step {step.step_id} altered tool schema definition mid-episode, breaking KV prefix cache "
                    f"across {invalidated:,} tokens."
                ),
                "kv_cache_eviction_or_miss": (
                    f"Step {step.step_id} experienced KV prefix eviction after sandbox wait, losing "
                    f"{invalidated:,} cached prefix tokens."
                ),
            }
            break_events.append(
                PrefixBreakEvent(
                    step_id=step.step_id,
                    cause=cause,
                    previous_input_tokens=prev_in,
                    current_input_tokens=curr_in,
                    cached_input_tokens=curr_cached,
                    invalidated_tokens=invalidated,
                    detail=detail_map[cause],
                )
            )

        if curr_schema_hash:
            prev_tool_schema_hash = curr_schema_hash

    return cached_total, uncached_prefill, hit_rate, amplification, break_events


def _has_repeated_action_loop(trace: AgentTrace) -> bool:
    return _detect_action_loop_period(trace) is not None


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

    (
        has_ungrounded_edit,
        ungrounded_edit_files,
        dead_context_ratio,
        dead_read_files,
    ) = _analyze_causal_working_set(trace)

    if has_ungrounded_edit:
        failure_tags.append("no_file_read_before_edit")

    if file_read_count > 5 or (file_read_count >= 4 and dead_context_ratio >= 0.5):
        failure_tags.append("excessive_file_reads")

    loop_period = _detect_action_loop_period(trace)
    if loop_period is not None:
        failure_tags.append("repeated_action_loop")

    if any(step.status in {StepStatus.error, StepStatus.timeout} for step in trace.steps):
        failure_tags.append("tool_error")

    if file_edit_count > 0 and not success:
        failure_tags.append("ineffective_edit")

    (
        cached_input_tokens,
        uncached_prefill_tokens,
        prefix_cache_hit_rate,
        token_amplification_factor,
        prefix_break_events,
    ) = _analyze_kv_prefix_cache(trace)

    if prefix_break_events:
        failure_tags.append("prefix_cache_invalidation")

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
        ungrounded_edit_files=ungrounded_edit_files,
        dead_read_files=dead_read_files,
        dead_context_ratio=dead_context_ratio,
        loop_period=loop_period,
        cached_input_tokens=cached_input_tokens,
        uncached_prefill_tokens=uncached_prefill_tokens,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        token_amplification_factor=token_amplification_factor,
        prefix_break_events=prefix_break_events,
    )
