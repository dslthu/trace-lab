"""Curated SWE-bench Verified style paired multi-trajectory cohort for TraceLab v2.0.

Provides a 6-task paired benchmark cohort (Candidate: page-aligned KV-preserving scaffold
vs. Baseline: sliding-truncation scaffold) plus multi-rollout GRPO samples on a shared task.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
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
)

SWEBENCH_PAIRED_DATASET = "swebench_verified_paired"
CANDIDATE_MODEL = "qwen2.5-coder-32b"
CANDIDATE_SCAFFOLD = "openhands-v0.21-page-aligned"
BASELINE_MODEL = "qwen2.5-coder-32b-base"
BASELINE_SCAFFOLD = "openhands-v0.18-sliding-trunc"

_TASKS: list[dict[str, Any]] = [
    {
        "slug": "astropy_14995",
        "task_id": "astropy__astropy-14995",
        "repo_name": "astropy/astropy",
        "prompt": (
            "Fix NDDataRef._apply_mask propagation in astropy/nddata/mixins/ndarithmetic.py "
            "when one operand has mask=None during bitwise_or mask combination."
        ),
        "target_file": "astropy/nddata/mixins/ndarithmetic.py",
        "test_file": "astropy/nddata/mixins/tests/test_ndarithmetic.py",
        "distractor_files": [
            "README.rst",
            "docs/nddata/index.rst",
            "astropy/nddata/nduncertainty.py",
            "astropy/utils/masked/core.py",
        ],
        "static_cand": 0.62,
        "static_base": 0.68,
        "cand_pass": (12, 12, True),
        "base_pass": (9, 12, False),
        "base_mode": "mid_trunc_and_oscillation",
        "good_diff": (
            "--- a/astropy/nddata/mixins/ndarithmetic.py\n"
            "+++ b/astropy/nddata/mixins/ndarithmetic.py\n"
            "@@ -520,8 +520,10 @@ class NDArithmeticMixin:\n"
            "         elif self.mask is None and operand is not None:\n"
            "             return deepcopy(operand.mask)\n"
            "-        elif operand is None:\n"
            "+        elif operand is None or operand.mask is None:\n"
            "             return deepcopy(self.mask)\n"
            "         else:\n"
            "             return handle_mask(self.mask, operand.mask, **kwds)\n"
        ),
    },
    {
        "slug": "django_16527",
        "task_id": "django__django-16527",
        "repo_name": "django/django",
        "prompt": (
            "Guard show_save_as_new in django/contrib/admin/templatetags/admin_modify.py "
            "so save_as_new requires has_add_permission in addition to has_change_permission."
        ),
        "target_file": "django/contrib/admin/templatetags/admin_modify.py",
        "test_file": "tests/admin_views/test_templatetags.py",
        "distractor_files": [
            "README.rst",
            "django/contrib/admin/options.py",
            "django/contrib/auth/models.py",
            "docs/ref/contrib/admin/index.txt",
        ],
        "static_cand": 0.55,
        "static_base": 0.60,
        "cand_pass": (18, 18, True),
        "base_pass": (14, 18, False),
        "base_mode": "blind_edit_after_readme",
        "good_diff": (
            "--- a/django/contrib/admin/templatetags/admin_modify.py\n"
            "+++ b/django/contrib/admin/templatetags/admin_modify.py\n"
            "@@ -100,6 +100,7 @@ def submit_row(context):\n"
            "             and context.get('show_delete', True)\n"
            "         ),\n"
            "         'show_save_as_new': not is_popup\n"
            "+        and has_add_permission\n"
            "         and has_change_permission\n"
            "         and change\n"
            "         and save_as,\n"
        ),
    },
    {
        "slug": "sklearn_25747",
        "task_id": "scikit-learn__scikit-learn-25747",
        "repo_name": "scikit-learn/scikit-learn",
        "prompt": (
            "Preserve custom pandas DataFrame index in FeatureUnion._hstack when "
            "set_output(transform='pandas') aggregates transformers returning shifted indices."
        ),
        "target_file": "sklearn/utils/_set_output.py",
        "test_file": "sklearn/utils/tests/test_set_output.py",
        "distractor_files": [
            "README.rst",
            "sklearn/pipeline.py",
            "sklearn/compose/_column_transformer.py",
            "doc/modules/compose.rst",
        ],
        "static_cand": 0.58,
        "static_base": 0.64,
        "cand_pass": (15, 15, True),
        "base_pass": (11, 15, False),
        "base_mode": "schema_break_and_dead_reads",
        "good_diff": (
            "--- a/sklearn/utils/_set_output.py\n"
            "+++ b/sklearn/utils/_set_output.py\n"
            "@@ -55,7 +55,7 @@ def _wrap_in_pandas_container(data_to_wrap, *, columns, index=None):\n"
            "     if isinstance(data_to_wrap, pd.DataFrame):\n"
            "         if columns is not None:\n"
            "             data_to_wrap.columns = columns\n"
            "-        if index is not None:\n"
            "+        if index is not None and len(index) == len(data_to_wrap):\n"
            "             data_to_wrap.index = index\n"
            "         return data_to_wrap\n"
        ),
    },
    {
        "slug": "pytest_11143",
        "task_id": "pytest-dev__pytest-11143",
        "repo_name": "pytest-dev/pytest",
        "prompt": (
            "Fix TypeError in AssertionRewriter.is_marked_for_rewrite when the first "
            "statement in a module AST is a numeric literal instead of a docstring."
        ),
        "target_file": "src/_pytest/assertion/rewrite.py",
        "test_file": "testing/test_assertrewrite.py",
        "distractor_files": [
            "README.rst",
            "CHANGELOG.rst",
            "src/_pytest/config/__init__.py",
            "src/_pytest/nodes.py",
        ],
        "static_cand": 0.70,
        "static_base": 0.72,
        "cand_pass": (22, 22, True),
        "base_pass": (22, 22, True),
        "base_mode": "passing_but_prefix_thrashing",
        "good_diff": (
            "--- a/src/_pytest/assertion/rewrite.py\n"
            "+++ b/src/_pytest/assertion/rewrite.py\n"
            "@@ -742,7 +742,7 @@ class AssertionRewriter(ast.NodeVisitor):\n"
            "     @staticmethod\n"
            "     def is_marked_for_rewrite(node: ast.expr) -> bool:\n"
            "-        return isinstance(node, ast.Constant) and 'PYTEST_DONT_REWRITE' in node.value\n"
            "+        return isinstance(node, ast.Constant) and isinstance(node.value, str) and 'PYTEST_DONT_REWRITE' in node.value\n"
        ),
    },
    {
        "slug": "pydantic_8891",
        "task_id": "pydantic__pydantic-8891",
        "repo_name": "pydantic/pydantic",
        "prompt": (
            "Resolve AliasPath discriminator lookup failure when validating nested union "
            "models with populate_by_name=True in pydantic/_internal/_discriminated_union.py."
        ),
        "target_file": "pydantic/_internal/_discriminated_union.py",
        "test_file": "tests/test_discriminated_union.py",
        "distractor_files": [
            "README.md",
            "docs/concepts/unions.md",
            "pydantic/aliases.py",
            "pydantic/main.py",
        ],
        "static_cand": 0.50,
        "static_base": 0.56,
        "cand_pass": (16, 16, True),
        "base_pass": (10, 16, False),
        "base_mode": "mid_trunc_and_oscillation",
        "good_diff": (
            "--- a/pydantic/_internal/_discriminated_union.py\n"
            "+++ b/pydantic/_internal/_discriminated_union.py\n"
            "@@ -188,6 +188,8 @@ class _ApplyInferredDiscriminator:\n"
            "         if alias_val is not None:\n"
            "             choices[str(alias_val)] = choice\n"
            "+        if field_name not in choices:\n"
            "+            choices[field_name] = choice\n"
        ),
    },
    {
        "slug": "sympy_24213",
        "task_id": "sympy__sympy-24213",
        "repo_name": "sympy/sympy",
        "prompt": (
            "Accept dimensionally equivalent additive terms in UnitSystem._collect_factor_and_dimension "
            "using DimensionSystem.equivalent_dims instead of strict Dimension equality."
        ),
        "target_file": "sympy/physics/units/unitsystem.py",
        "test_file": "sympy/physics/units/tests/test_quantities.py",
        "distractor_files": [
            "README.md",
            "sympy/physics/units/dimensions.py",
            "sympy/physics/units/prefixes.py",
            "doc/src/modules/physics/units/index.rst",
        ],
        "static_cand": 0.48,
        "static_base": 0.52,
        "cand_pass": (13, 14, False),
        "base_pass": (14, 14, True),
        "base_mode": "clean_pass_baseline",
        "good_diff": (
            "--- a/sympy/physics/units/unitsystem.py\n"
            "+++ b/sympy/physics/units/unitsystem.py\n"
            "@@ -175,7 +175,7 @@ class UnitSystem(_QuantityMapper):\n"
            "             dim = addend_dim\n"
            "-            if dim != addend_dim:\n"
            "+            if not self.get_dimension_system().equivalent_dims(dim, addend_dim):\n"
            "                 raise ValueError(f'Dimension mismatch: {dim} vs {addend_dim}')\n"
        ),
    },
]


def _build_candidate_trace(spec: dict[str, Any], base_ts: datetime) -> AgentTrace:
    """Page-aligned prefix-cache-aware candidate trajectory (~85% KV prefix cache hit rate)."""
    passed_n, total_n, ok = spec["cand_pass"]
    target = spec["target_file"]
    test_f = spec["test_file"]

    steps = [
        AgentStep(
            step_id=1,
            step_type=StepType.model_call,
            timestamp=base_ts,
            status=StepStatus.ok,
            reasoning_summary=f"Locate regression in {target} and inspect {test_f} before patching.",
            action={"intent": "plan", "context_policy": "page_aligned_anchor_v2"},
            input_tokens=1800,
            output_tokens=95,
            cached_input_tokens=1536,
            latency_ms=145,
        ),
        AgentStep(
            step_id=2,
            step_type=StepType.file_read,
            timestamp=base_ts + timedelta(seconds=1),
            status=StepStatus.ok,
            reasoning_summary=f"Read target module {target} to inspect control flow and edge cases.",
            action={"operation": "read_file", "file_path": target},
            observation={"file_path": target, "line_count": 240, "chars": 7800},
            artifacts={"file_path": target, "content_preview": f"# Source excerpt: {target}\n"},
            input_tokens=3600,
            output_tokens=72,
            cached_input_tokens=1792,
            latency_ms=180,
        ),
        AgentStep(
            step_id=3,
            step_type=StepType.file_read,
            timestamp=base_ts + timedelta(seconds=2),
            status=StepStatus.ok,
            reasoning_summary=f"Read unit test suite {test_f} to isolate failing assertion.",
            action={"operation": "read_file", "file_path": test_f},
            observation={"file_path": test_f, "line_count": 165, "chars": 5200},
            artifacts={"file_path": test_f, "content_preview": f"# Test suite: {test_f}\n"},
            input_tokens=5100,
            output_tokens=84,
            cached_input_tokens=3584,
            latency_ms=195,
        ),
        AgentStep(
            step_id=4,
            step_type=StepType.test_run,
            timestamp=base_ts + timedelta(seconds=4),
            status=StepStatus.ok,
            reasoning_summary=f"Run pytest on {test_f} to confirm reproduction before editing.",
            action={"command": f"pytest -q {test_f}"},
            observation={
                "command": f"pytest -q {test_f}",
                "returncode": 1,
                "passed": False,
                "passed_tests": max(1, total_n - 2),
                "total_tests": total_n,
            },
            artifacts={"stdout": f"FAILED {test_f}::test_regression - AssertionError\n2 failed, {total_n - 2} passed\n", "stderr": ""},
            input_tokens=6200,
            output_tokens=64,
            cached_input_tokens=5088,
            sandbox_idle_ms=1400,
            latency_ms=920,
        ),
        AgentStep(
            step_id=5,
            step_type=StepType.file_edit,
            timestamp=base_ts + timedelta(seconds=6),
            status=StepStatus.ok,
            reasoning_summary=f"Apply minimal surgical fix to {target}.",
            action={"operation": "edit_file", "file_path": target},
            observation={"file_path": target, "status": "edited"},
            artifacts={"file_path": target, "diff": spec["good_diff"]},
            input_tokens=7100,
            output_tokens=130,
            cached_input_tokens=6144,
            latency_ms=260,
        ),
        AgentStep(
            step_id=6,
            step_type=StepType.test_run,
            timestamp=base_ts + timedelta(seconds=8),
            status=StepStatus.ok,
            reasoning_summary=f"Verify patch against {test_f} in isolated sandbox.",
            action={"command": f"pytest -q {test_f}"},
            observation={
                "command": f"pytest -q {test_f}",
                "returncode": 0 if ok else 1,
                "passed": ok,
                "passed_tests": passed_n,
                "total_tests": total_n,
            },
            artifacts={
                "stdout": (
                    f"{passed_n} passed in 0.42s\n"
                    if ok
                    else f"FAILED {test_f}::test_edge_dim - ValueError\n1 failed, {passed_n} passed\n"
                ),
                "stderr": "",
            },
            input_tokens=7850,
            output_tokens=58,
            cached_input_tokens=7040,
            sandbox_idle_ms=1200,
            latency_ms=860,
        ),
        AgentStep(
            step_id=7,
            step_type=StepType.final,
            timestamp=base_ts + timedelta(seconds=9),
            status=StepStatus.ok,
            reasoning_summary="Conclude repair session with verified test output.",
            action={"action": "finish"},
            observation={"final_output": f"Completed {spec['task_id']} ({passed_n}/{total_n} passing)."},
            input_tokens=8200,
            output_tokens=62,
            cached_input_tokens=7808,
            latency_ms=150,
        ),
    ]

    trace = AgentTrace(
        trace_id=f"demo_swe_cand_{spec['slug']}",
        task=TaskMetadata(
            task_id=spec["task_id"],
            dataset=SWEBENCH_PAIRED_DATASET,
            repo_name=spec["repo_name"],
            prompt=spec["prompt"],
            expected_answer=f"All {total_n} tests in {test_f} pass without regressions.",
            metadata={
                "cohort_role": "candidate",
                "static_retrieval_score": spec["static_cand"],
                "context_policy": "page_aligned_anchor",
            },
        ),
        runtime=RuntimeMetadata(
            run_id=f"run_cand_{spec['slug']}",
            model=CANDIDATE_MODEL,
            scaffold=CANDIDATE_SCAFFOLD,
            agent_version="0.21.0",
            container_image="ghcr.io/dslthu/swebench-runner:2.0",
            git_commit="e41c92a",
            started_at=base_ts,
            ended_at=base_ts + timedelta(seconds=9),
        ),
        steps=steps,
        final_output=f"Resolved {spec['task_id']} with page-aligned KV prefix retention.",
    )
    trace.metrics = evaluate_trace(trace)
    return trace


def _build_baseline_trace(spec: dict[str, Any], base_ts: datetime) -> AgentTrace:
    """Baseline trajectory demonstrating realistic retrieval, loop, and KV prefix-break failure modes."""
    passed_n, total_n, ok = spec["cand_pass"] if spec["base_mode"] == "clean_pass_baseline" else spec["base_pass"]
    if spec["base_mode"] == "clean_pass_baseline":
        passed_n, total_n, ok = spec["base_pass"]

    target = spec["target_file"]
    test_f = spec["test_file"]
    mode = spec["base_mode"]
    steps: list[AgentStep] = []

    if mode == "blind_edit_after_readme":
        # Classic global-boolean bug trap: reads README first, then blindly edits target_file without reading target_file!
        steps = [
            AgentStep(
                step_id=1,
                step_type=StepType.file_read,
                timestamp=base_ts,
                status=StepStatus.ok,
                reasoning_summary="Read top-level README.rst for repository overview.",
                action={"operation": "read_file", "file_path": "README.rst"},
                observation={"file_path": "README.rst", "chars": 3400},
                input_tokens=1900,
                output_tokens=60,
                cached_input_tokens=1400,
                latency_ms=140,
            ),
            AgentStep(
                step_id=2,
                step_type=StepType.file_edit,
                timestamp=base_ts + timedelta(seconds=2),
                status=StepStatus.ok,
                reasoning_summary=f"Speculatively patch {target} without reading its context variables.",
                action={"operation": "edit_file", "file_path": target},
                observation={"file_path": target, "status": "edited"},
                artifacts={"file_path": target, "diff": f"--- a/{target}\n+++ b/{target}\n@@ -98,3 +98,3 @@\n-        'show_save_as_new': not is_popup\n+        'show_save_as_new': request.user.is_superuser\n"},
                input_tokens=3400,
                output_tokens=110,
                cached_input_tokens=1850,
                latency_ms=310,
            ),
            AgentStep(
                step_id=3,
                step_type=StepType.test_run,
                timestamp=base_ts + timedelta(seconds=5),
                status=StepStatus.ok,
                reasoning_summary=f"Execute pytest on {test_f}; NameError on undefined `request`.",
                action={"command": f"pytest -q {test_f}", "prefix_break_cause": "dynamic_prompt_injection"},
                observation={
                    "command": f"pytest -q {test_f}",
                    "returncode": 1,
                    "passed": False,
                    "passed_tests": passed_n,
                    "total_tests": total_n,
                },
                artifacts={"stdout": f"FAILED {test_f}::test_submit_row - NameError: name 'request' is not defined\n", "stderr": ""},
                input_tokens=5200,
                output_tokens=74,
                cached_input_tokens=64,
                latency_ms=1420,
            ),
                AgentStep(
                    step_id=4,
                    step_type=StepType.final,
                    timestamp=base_ts + timedelta(seconds=6),
                    status=StepStatus.ok,
                    reasoning_summary="Aborting run with unresolved test failures.",
                    action={"action": "finish", "prefix_break_cause": "dynamic_prompt_injection"},
                    observation={"final_output": "Patch failed verification."},
                    input_tokens=5800,
                    output_tokens=50,
                    cached_input_tokens=64,
                    latency_ms=160,
                ),
        ]
    elif mode == "mid_trunc_and_oscillation":
        # Reads distractors + target, hits mid-history sliding truncation (breaking KV prefix!), and oscillates in period-2 edit->fail->edit->fail
        for idx, d_path in enumerate(spec["distractor_files"][:3], start=1):
            steps.append(
                AgentStep(
                    step_id=idx,
                    step_type=StepType.file_read,
                    timestamp=base_ts + timedelta(seconds=idx),
                    status=StepStatus.ok,
                    reasoning_summary=f"Broad retrieval read on {d_path}.",
                    action={"operation": "read_file", "file_path": d_path},
                    observation={"file_path": d_path, "chars": 4800},
                    input_tokens=2200 * idx,
                    output_tokens=70,
                    cached_input_tokens=2200 * (idx - 1) if idx > 1 else 1200,
                    latency_ms=210,
                )
            )
        steps.append(
            AgentStep(
                step_id=4,
                step_type=StepType.file_read,
                timestamp=base_ts + timedelta(seconds=4),
                status=StepStatus.ok,
                reasoning_summary=f"Read target implementation {target}.",
                action={"operation": "read_file", "file_path": target},
                observation={"file_path": target, "chars": 8200},
                input_tokens=9400,
                output_tokens=85,
                cached_input_tokens=6500,
                latency_ms=250,
            )
        )
        # Sliding window drops oldest turn at every subsequent step -> continually mutates prefix hash!
        for cycle in range(2):
            base_id = 5 + 2 * cycle
            in_tok = 6100 if cycle == 0 else 6400
            cached_tok = 512 if cycle == 0 else 640
            steps.append(
                AgentStep(
                    step_id=base_id,
                    step_type=StepType.file_edit,
                    timestamp=base_ts + timedelta(seconds=6 + 3 * cycle),
                    status=StepStatus.ok,
                    reasoning_summary=f"Attempt {cycle + 1}: patch {target} after sliding context compaction.",
                    action={
                        "operation": "edit_file",
                        "file_path": target,
                        "context_compacted": True,
                    },
                    observation={"file_path": target, "status": "edited"},
                    artifacts={"file_path": target, "diff": f"--- a/{target}\n+++ b/{target}\n@@ -1,2 +1,2 @@\n-# incomplete attempt\n+# incomplete attempt retry\n"},
                    input_tokens=in_tok,
                    output_tokens=115,
                    cached_input_tokens=cached_tok,
                    latency_ms=540,
                )
            )
            steps.append(
                AgentStep(
                    step_id=base_id + 1,
                    step_type=StepType.test_run,
                    timestamp=base_ts + timedelta(seconds=7 + 3 * cycle),
                    status=StepStatus.ok,
                    reasoning_summary=f"Run pytest {test_f}; same assertion failure persists.",
                    action={"command": f"pytest -q {test_f}"},
                    observation={
                        "command": f"pytest -q {test_f}",
                        "returncode": 1,
                        "passed": False,
                        "passed_tests": passed_n,
                        "total_tests": total_n,
                    },
                    artifacts={
                        "stdout": f"FAILED {test_f}::test_mask_none_operand - AssertionError: mask mismatch\n",
                        "stderr": "",
                    },
                    input_tokens=in_tok + 400,
                    output_tokens=68,
                    cached_input_tokens=768,
                    latency_ms=1150,
                )
            )
        steps.append(
            AgentStep(
                step_id=9,
                step_type=StepType.final,
                timestamp=base_ts + timedelta(seconds=14),
                status=StepStatus.ok,
                reasoning_summary="Exhausted step budget in edit-test oscillation loop.",
                action={"action": "finish"},
                observation={"final_output": "Unresolved failure after retry loop."},
                input_tokens=6600,
                output_tokens=55,
                cached_input_tokens=768,
                latency_ms=180,
            )
        )
    elif mode == "schema_break_and_dead_reads":
        for idx, d_path in enumerate(spec["distractor_files"], start=1):
            steps.append(
                AgentStep(
                    step_id=idx,
                    step_type=StepType.file_read,
                    timestamp=base_ts + timedelta(seconds=idx),
                    status=StepStatus.ok,
                    reasoning_summary=f"Inspect unrelated module {d_path}.",
                    action={"operation": "read_file", "file_path": d_path, "tool_schema_hash": "v1_static"},
                    observation={"file_path": d_path, "chars": 5100},
                    input_tokens=2100 * idx,
                    output_tokens=65,
                    cached_input_tokens=2100 * (idx - 1) if idx > 1 else 1024,
                    latency_ms=220,
                )
            )
        steps.extend(
            [
                AgentStep(
                    step_id=5,
                    step_type=StepType.file_read,
                    timestamp=base_ts + timedelta(seconds=5),
                    status=StepStatus.ok,
                    reasoning_summary=f"Read {target} after dynamic MCP tool injection mutated schema.",
                    action={"operation": "read_file", "file_path": target, "tool_schema_hash": "v2_dynamic_injected"},
                    observation={"file_path": target, "chars": 4900},
                    input_tokens=10400,
                    output_tokens=82,
                    cached_input_tokens=128,
                    latency_ms=690,
                ),
                AgentStep(
                    step_id=6,
                    step_type=StepType.file_edit,
                    timestamp=base_ts + timedelta(seconds=7),
                    status=StepStatus.ok,
                    reasoning_summary=f"Apply partial index wrapper edit to {target}.",
                    action={"operation": "edit_file", "file_path": target, "tool_schema_hash": "v3_mutated"},
                    observation={"file_path": target, "status": "edited"},
                    artifacts={"file_path": target, "diff": f"--- a/{target}\n+++ b/{target}\n@@ -55,2 +55,2 @@\n-        return data_to_wrap\n+        return data_to_wrap.reset_index(drop=True)\n"},
                    input_tokens=11800,
                    output_tokens=104,
                    cached_input_tokens=128,
                    latency_ms=640,
                ),
                AgentStep(
                    step_id=7,
                    step_type=StepType.test_run,
                    timestamp=base_ts + timedelta(seconds=9),
                    status=StepStatus.ok,
                    reasoning_summary=f"Run pytest {test_f}; custom index stripped by reset_index.",
                    action={"command": f"pytest -q {test_f}", "tool_schema_hash": "v4_mutated"},
                    observation={
                        "command": f"pytest -q {test_f}",
                        "returncode": 1,
                        "passed": False,
                        "passed_tests": passed_n,
                        "total_tests": total_n,
                    },
                    artifacts={"stdout": f"FAILED {test_f}::test_pandas_custom_index - AssertionError\n", "stderr": ""},
                    input_tokens=12900,
                    output_tokens=60,
                    cached_input_tokens=128,
                    latency_ms=1180,
                ),
                AgentStep(
                    step_id=8,
                    step_type=StepType.final,
                    timestamp=base_ts + timedelta(seconds=10),
                    status=StepStatus.ok,
                    reasoning_summary="Conclude run with remaining index failures.",
                    action={"action": "finish"},
                    observation={"final_output": "Failed custom index preservation."},
                    input_tokens=13400,
                    output_tokens=48,
                    cached_input_tokens=12800,
                    latency_ms=170,
                ),
            ]
        )
    elif mode == "passing_but_prefix_thrashing":
        # Passes tests, but reads 4 dead distractor files + suffers KV eviction after 14s sandbox wait
        for idx, d_path in enumerate(spec["distractor_files"][:3], start=1):
            steps.append(
                AgentStep(
                    step_id=idx,
                    step_type=StepType.file_read,
                    timestamp=base_ts + timedelta(seconds=idx),
                    status=StepStatus.ok,
                    reasoning_summary=f"Exploratory read on {d_path}.",
                    action={"operation": "read_file", "file_path": d_path},
                    observation={"file_path": d_path, "chars": 4100},
                    input_tokens=2400 * idx,
                    output_tokens=60,
                    cached_input_tokens=2400 * (idx - 1) if idx > 1 else 1200,
                    latency_ms=200,
                )
            )
        steps.extend(
            [
                AgentStep(
                    step_id=4,
                    step_type=StepType.file_read,
                    timestamp=base_ts + timedelta(seconds=4),
                    status=StepStatus.ok,
                    reasoning_summary=f"Read {target}.",
                    action={"operation": "read_file", "file_path": target},
                    observation={"file_path": target, "chars": 7600},
                    input_tokens=9600,
                    output_tokens=75,
                    cached_input_tokens=7100,
                    latency_ms=230,
                ),
                AgentStep(
                    step_id=5,
                    step_type=StepType.file_edit,
                    timestamp=base_ts + timedelta(seconds=6),
                    status=StepStatus.ok,
                    reasoning_summary=f"Guard isinstance(node.value, str) in {target}.",
                    action={"operation": "edit_file", "file_path": target},
                    observation={"file_path": target, "status": "edited"},
                    artifacts={"file_path": target, "diff": spec["good_diff"]},
                    input_tokens=11200,
                    output_tokens=96,
                    cached_input_tokens=9500,
                    latency_ms=290,
                ),
                AgentStep(
                    step_id=6,
                    step_type=StepType.test_run,
                    timestamp=base_ts + timedelta(seconds=22),
                    status=StepStatus.ok,
                    reasoning_summary=f"Full pytest run returned after 15s sandbox wait; HBM RadixCache evicted prefix.",
                    action={"command": f"pytest -q {test_f}"},
                    observation={
                        "command": f"pytest -q {test_f}",
                        "returncode": 0,
                        "passed": True,
                        "passed_tests": passed_n,
                        "total_tests": total_n,
                    },
                    artifacts={"stdout": f"{passed_n} passed in 14.8s\n", "stderr": ""},
                    input_tokens=12600,
                    output_tokens=54,
                    cached_input_tokens=256,
                    sandbox_idle_ms=15200,
                    latency_ms=15900,
                ),
                AgentStep(
                    step_id=7,
                    step_type=StepType.final,
                    timestamp=base_ts + timedelta(seconds=23),
                    status=StepStatus.ok,
                    reasoning_summary="Tests pass despite high token amplification and KV eviction.",
                    action={"action": "finish"},
                    observation={"final_output": f"Resolved {spec['task_id']}."},
                    input_tokens=13100,
                    output_tokens=48,
                    cached_input_tokens=12500,
                    latency_ms=160,
                ),
            ]
        )
    else:
        # clean_pass_baseline
        steps = [
            AgentStep(
                step_id=1,
                step_type=StepType.file_read,
                timestamp=base_ts,
                status=StepStatus.ok,
                reasoning_summary=f"Read {target}.",
                action={"operation": "read_file", "file_path": target},
                observation={"file_path": target, "chars": 6400},
                input_tokens=2600,
                output_tokens=70,
                cached_input_tokens=1500,
                latency_ms=190,
            ),
            AgentStep(
                step_id=2,
                step_type=StepType.file_edit,
                timestamp=base_ts + timedelta(seconds=2),
                status=StepStatus.ok,
                reasoning_summary=f"Update equivalent_dims check in {target}.",
                action={"operation": "edit_file", "file_path": target},
                observation={"file_path": target, "status": "edited"},
                artifacts={"file_path": target, "diff": spec["good_diff"]},
                input_tokens=4800,
                output_tokens=110,
                cached_input_tokens=2560,
                latency_ms=270,
            ),
            AgentStep(
                step_id=3,
                step_type=StepType.test_run,
                timestamp=base_ts + timedelta(seconds=5),
                status=StepStatus.ok,
                reasoning_summary=f"Verify {test_f} passes.",
                action={"command": f"pytest -q {test_f}"},
                observation={
                    "command": f"pytest -q {test_f}",
                    "returncode": 0,
                    "passed": True,
                    "passed_tests": passed_n,
                    "total_tests": total_n,
                },
                artifacts={"stdout": f"{passed_n} passed in 0.61s\n", "stderr": ""},
                input_tokens=6100,
                output_tokens=52,
                cached_input_tokens=4736,
                latency_ms=980,
            ),
            AgentStep(
                step_id=4,
                step_type=StepType.final,
                timestamp=base_ts + timedelta(seconds=6),
                status=StepStatus.ok,
                reasoning_summary="Verified dimensional equivalence fix.",
                action={"action": "finish"},
                observation={"final_output": f"Resolved {spec['task_id']}."},
                input_tokens=6500,
                output_tokens=44,
                cached_input_tokens=6080,
                latency_ms=150,
            ),
        ]

    trace = AgentTrace(
        trace_id=f"demo_swe_base_{spec['slug']}",
        task=TaskMetadata(
            task_id=spec["task_id"],
            dataset=SWEBENCH_PAIRED_DATASET,
            repo_name=spec["repo_name"],
            prompt=spec["prompt"],
            expected_answer=f"All {total_n} tests in {test_f} pass without regressions.",
            metadata={
                "cohort_role": "baseline",
                "static_retrieval_score": spec["static_base"],
                "context_policy": "sliding_window_truncation",
            },
        ),
        runtime=RuntimeMetadata(
            run_id=f"run_base_{spec['slug']}",
            model=BASELINE_MODEL,
            scaffold=BASELINE_SCAFFOLD,
            agent_version="0.18.0",
            container_image="ghcr.io/dslthu/swebench-runner:1.8",
            git_commit="89b10d4",
            started_at=base_ts - timedelta(hours=2),
            ended_at=base_ts - timedelta(hours=2) + timedelta(seconds=18),
        ),
        steps=steps,
        final_output=f"Baseline execution finished for {spec['task_id']}.",
    )
    trace.metrics = evaluate_trace(trace)
    return trace


def build_builtin_paired_cohort() -> tuple[list[AgentTrace], list[AgentTrace]]:
    """Return (candidate_traces, baseline_traces) across the 6 SWE-bench paired tasks."""
    anchor = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
    candidates: list[AgentTrace] = []
    baselines: list[AgentTrace] = []
    for idx, spec in enumerate(_TASKS):
        ts = anchor + timedelta(minutes=10 * idx)
        candidates.append(_build_candidate_trace(spec, ts))
        baselines.append(_build_baseline_trace(spec, ts))
    return candidates, baselines


def materialize_cohort_to_dir(target_dir: Path) -> list[Path]:
    """Write curated SWE-bench paired demo_swe_*.json fixtures to target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    candidates, baselines = build_builtin_paired_cohort()
    written: list[Path] = []
    for trace in [*candidates, *baselines]:
        out = target_dir / f"{trace.trace_id}.json"
        out.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
        written.append(out)
    return written
