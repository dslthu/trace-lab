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


def test_per_file_causal_working_set_catches_blind_edit_after_readme():
    """Reading README.md first must NOT excuse blindly editing unread src/core.py."""
    ts = now_utc()
    trace = make_trace(
        [
            AgentStep(
                step_id=1,
                step_type=StepType.file_read,
                timestamp=ts,
                status=StepStatus.ok,
                action={"operation": "read_file", "file_path": "README.md"},
            ),
            AgentStep(
                step_id=2,
                step_type=StepType.file_edit,
                timestamp=ts,
                status=StepStatus.ok,
                action={"operation": "edit_file", "file_path": "src/core.py"},
            ),
            make_step(3, StepType.test_run, observation={"passed": True}),
        ]
    )

    metrics = evaluate_trace(trace)

    assert "no_file_read_before_edit" in metrics.failure_tags
    assert metrics.ungrounded_edit_files == ["src/core.py"]


def test_per_file_working_set_passes_when_target_file_was_read():
    ts = now_utc()
    trace = make_trace(
        [
            AgentStep(
                step_id=1,
                step_type=StepType.file_read,
                timestamp=ts,
                status=StepStatus.ok,
                action={"operation": "read_file", "file_path": "./src/core.py"},
            ),
            AgentStep(
                step_id=2,
                step_type=StepType.file_edit,
                timestamp=ts,
                status=StepStatus.ok,
                action={"operation": "edit_file", "file_path": "/workspace/toy_repo/src/core.py"},
            ),
            make_step(3, StepType.test_run, observation={"passed": True}),
        ]
    )

    metrics = evaluate_trace(trace)

    assert "no_file_read_before_edit" not in metrics.failure_tags
    assert metrics.ungrounded_edit_files == []
    assert metrics.dead_context_ratio == 0.0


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
    assert metrics.loop_period == 1


def test_period_2_edit_pytest_oscillation_loop_detected():
    ts = now_utc()
    steps = [
        AgentStep(
            step_id=1,
            step_type=StepType.file_read,
            timestamp=ts,
            status=StepStatus.ok,
            action={"operation": "read_file", "file_path": "router.py"},
        ),
        AgentStep(
            step_id=2,
            step_type=StepType.file_edit,
            timestamp=ts,
            status=StepStatus.ok,
            action={"operation": "edit_file", "file_path": "router.py"},
            artifacts={"diff": "+ attempt 1"},
        ),
        AgentStep(
            step_id=3,
            step_type=StepType.test_run,
            timestamp=ts,
            status=StepStatus.ok,
            action={"command": "pytest -q"},
            observation={"passed": False, "passed_tests": 3, "total_tests": 5, "returncode": 1},
            artifacts={"stdout": "FAILED tests/test_router.py::test_port - AssertionError"},
        ),
        AgentStep(
            step_id=4,
            step_type=StepType.file_edit,
            timestamp=ts,
            status=StepStatus.ok,
            action={"operation": "edit_file", "file_path": "router.py"},
            artifacts={"diff": "+ attempt 2 same bug"},
        ),
        AgentStep(
            step_id=5,
            step_type=StepType.test_run,
            timestamp=ts,
            status=StepStatus.ok,
            action={"command": "pytest -q"},
            observation={"passed": False, "passed_tests": 3, "total_tests": 5, "returncode": 1},
            artifacts={"stdout": "FAILED tests/test_router.py::test_port - AssertionError"},
        ),
    ]
    metrics = evaluate_trace(make_trace(steps))

    assert "repeated_action_loop" in metrics.failure_tags
    assert metrics.loop_period == 2


def test_period_3_search_read_test_loop_detected():
    ts = now_utc()
    cycle_steps = []
    for c in range(2):
        base = c * 3
        cycle_steps.extend(
            [
                AgentStep(
                    step_id=base + 1,
                    step_type=StepType.tool_call,
                    timestamp=ts,
                    status=StepStatus.ok,
                    action={"tool": "grep", "pattern": "parse_token"},
                ),
                AgentStep(
                    step_id=base + 2,
                    step_type=StepType.file_read,
                    timestamp=ts,
                    status=StepStatus.ok,
                    action={"operation": "read_file", "file_path": "auth.py"},
                ),
                AgentStep(
                    step_id=base + 3,
                    step_type=StepType.test_run,
                    timestamp=ts,
                    status=StepStatus.ok,
                    action={"command": "pytest -q"},
                    observation={"passed": False, "passed_tests": 1, "total_tests": 2, "returncode": 1},
                    artifacts={"stdout": "FAILED test_auth.py::test_exp - ValueError: expired"},
                ),
            ]
        )
    metrics = evaluate_trace(make_trace(cycle_steps))

    assert "repeated_action_loop" in metrics.failure_tags
    assert metrics.loop_period == 3


def test_progressive_multi_edit_debugging_is_not_flagged_as_loop():
    ts = now_utc()
    steps = [
        AgentStep(step_id=1, step_type=StepType.file_read, timestamp=ts, status=StepStatus.ok, action={"file_path": "a.py"}),
        AgentStep(step_id=2, step_type=StepType.file_edit, timestamp=ts, status=StepStatus.ok, action={"file_path": "a.py"}),
        AgentStep(
            step_id=3,
            step_type=StepType.test_run,
            timestamp=ts,
            status=StepStatus.ok,
            observation={"passed": False, "passed_tests": 2, "total_tests": 5},
            artifacts={"stdout": "FAILED test_a.py::test_case_2"},
        ),
        AgentStep(step_id=4, step_type=StepType.file_edit, timestamp=ts, status=StepStatus.ok, action={"file_path": "a.py"}),
        AgentStep(
            step_id=5,
            step_type=StepType.test_run,
            timestamp=ts,
            status=StepStatus.ok,
            observation={"passed": False, "passed_tests": 4, "total_tests": 5},
            artifacts={"stdout": "FAILED test_a.py::test_case_5"},
        ),
        AgentStep(step_id=6, step_type=StepType.file_edit, timestamp=ts, status=StepStatus.ok, action={"file_path": "a.py"}),
        AgentStep(
            step_id=7,
            step_type=StepType.test_run,
            timestamp=ts,
            status=StepStatus.ok,
            observation={"passed": True, "passed_tests": 5, "total_tests": 5},
        ),
    ]
    metrics = evaluate_trace(make_trace(steps))

    assert metrics.success is True
    assert "repeated_action_loop" not in metrics.failure_tags
    assert metrics.loop_period is None


def test_dead_context_ratio_flags_unrelated_distractor_reads():
    ts = now_utc()
    distractors = ["README.md", "docs/design.md", "legacy/old_driver.py"]
    steps = [
        AgentStep(
            step_id=idx + 1,
            step_type=StepType.file_read,
            timestamp=ts,
            status=StepStatus.ok,
            action={"operation": "read_file", "file_path": path},
        )
        for idx, path in enumerate([*distractors, "src/handler.py"])
    ]
    steps.extend(
        [
            AgentStep(
                step_id=5,
                step_type=StepType.file_edit,
                timestamp=ts,
                status=StepStatus.ok,
                action={"operation": "edit_file", "file_path": "src/handler.py"},
            ),
            make_step(6, StepType.test_run, observation={"passed": True}),
        ]
    )

    metrics = evaluate_trace(make_trace(steps))

    assert metrics.file_read_count == 4
    assert metrics.dead_context_ratio == 0.75
    assert metrics.dead_read_files == distractors
    assert "excessive_file_reads" in metrics.failure_tags


def test_kv_prefix_cache_healthy_vs_break_causes():
    ts = now_utc()
    healthy = make_trace(
        [
            AgentStep(step_id=1, step_type=StepType.model_call, timestamp=ts, status=StepStatus.ok, input_tokens=1000, output_tokens=50, cached_input_tokens=800),
            AgentStep(step_id=2, step_type=StepType.file_read, timestamp=ts, status=StepStatus.ok, action={"file_path": "x.py"}, input_tokens=2000, output_tokens=50, cached_input_tokens=1000),
            AgentStep(step_id=3, step_type=StepType.test_run, timestamp=ts, status=StepStatus.ok, observation={"passed": True}, input_tokens=3000, output_tokens=50, cached_input_tokens=2000),
        ]
    )
    hm = evaluate_trace(healthy)
    assert hm.prefix_cache_hit_rate == round(3800 / 6000, 4)
    assert hm.token_amplification_factor == 2.0
    assert hm.prefix_break_events == []
    assert "prefix_cache_invalidation" not in hm.failure_tags

    broken = make_trace(
        [
            AgentStep(
                step_id=1,
                step_type=StepType.file_read,
                timestamp=ts,
                status=StepStatus.ok,
                action={"file_path": "x.py", "tool_schema_hash": "h1"},
                input_tokens=4000,
                output_tokens=60,
                cached_input_tokens=3200,
            ),
            # Mid-history truncation: 4000 -> 2400 tokens
            AgentStep(
                step_id=2,
                step_type=StepType.file_edit,
                timestamp=ts,
                status=StepStatus.ok,
                action={"file_path": "x.py", "tool_schema_hash": "h1"},
                input_tokens=2400,
                output_tokens=80,
                cached_input_tokens=256,
            ),
            # Tool schema mutation: h1 -> h2
            AgentStep(
                step_id=3,
                step_type=StepType.test_run,
                timestamp=ts,
                status=StepStatus.ok,
                action={"command": "pytest", "tool_schema_hash": "h2"},
                observation={"passed": True},
                input_tokens=3500,
                output_tokens=40,
                cached_input_tokens=128,
            ),
        ]
    )
    bm = evaluate_trace(broken)
    assert "prefix_cache_invalidation" in bm.failure_tags
    causes = [ev.cause for ev in bm.prefix_break_events]
    assert causes == ["mid_history_truncation", "tool_schema_mutation"]
    assert all(ev.invalidated_tokens > 1000 for ev in bm.prefix_break_events)


def test_kv_prefix_dynamic_injection_and_sandbox_eviction_causes():
    ts = now_utc()
    trace = make_trace(
        [
            AgentStep(
                step_id=1,
                step_type=StepType.model_call,
                timestamp=ts,
                status=StepStatus.ok,
                input_tokens=3000,
                output_tokens=50,
                cached_input_tokens=2400,
                latency_ms=120,
            ),
            # Dynamic timestamp injected at prompt start -> cached drops to 64 without long wait
            AgentStep(
                step_id=2,
                step_type=StepType.file_read,
                timestamp=ts,
                status=StepStatus.ok,
                action={"file_path": "svc.py"},
                input_tokens=4200,
                output_tokens=60,
                cached_input_tokens=64,
                latency_ms=200,
            ),
            # Long sandbox wait (12s) -> HBM KV cache evicted before step 3
            AgentStep(
                step_id=3,
                step_type=StepType.test_run,
                timestamp=ts,
                status=StepStatus.ok,
                observation={"passed": True},
                input_tokens=5000,
                output_tokens=40,
                cached_input_tokens=128,
                sandbox_idle_ms=12000,
                latency_ms=900,
            ),
        ]
    )
    m = evaluate_trace(trace)
    assert [e.cause for e in m.prefix_break_events] == [
        "dynamic_prompt_injection",
        "kv_cache_eviction_or_miss",
    ]


def test_period_4_oscillation_cycle_detected():
    ts = now_utc()
    steps = []
    for c in range(2):
        b = c * 4
        steps.extend(
            [
                AgentStep(step_id=b + 1, step_type=StepType.tool_call, timestamp=ts, status=StepStatus.ok, action={"tool": "grep", "q": "foo"}),
                AgentStep(step_id=b + 2, step_type=StepType.file_read, timestamp=ts, status=StepStatus.ok, action={"file_path": "mod.py"}),
                AgentStep(step_id=b + 3, step_type=StepType.file_edit, timestamp=ts, status=StepStatus.ok, action={"file_path": "mod.py"}),
                AgentStep(
                    step_id=b + 4,
                    step_type=StepType.test_run,
                    timestamp=ts,
                    status=StepStatus.ok,
                    observation={"passed": False, "passed_tests": 2, "total_tests": 4},
                    artifacts={"stdout": "FAILED test_mod.py::test_x - TypeError"},
                ),
            ]
        )
    m = evaluate_trace(make_trace(steps))
    assert "repeated_action_loop" in m.failure_tags
    assert m.loop_period == 4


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
    descriptions = describe_failure_tags(["no_tests_run", "prefix_cache_invalidation"])

    assert descriptions[0]["tag"] == "no_tests_run"
    assert descriptions[0]["category"] == "verification"
    assert descriptions[0]["severity"] == "high"
    assert "never executed tests" in descriptions[0]["description"]
    assert descriptions[1]["tag"] == "prefix_cache_invalidation"
    assert descriptions[1]["category"] == "runtime"
