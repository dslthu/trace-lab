"""Command-line interface for TraceLab v2.0 regression gating, GRPO export, and static demo builds.

Usage examples:
  PYTHONPATH=backend python -m app.cli compare --markdown
  python -m backend.app.cli compare --min-pass-rate-delta 0.0
  python -m backend.app.cli export-grpo --output grpo_rollouts.jsonl
  python -m backend.app.cli export-static-demo --output frontend/public/demo-data.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from . import trace_store
from .adapters import list_supported_adapters
from .constants import APP_NAME, APP_VERSION, TRACE_SCHEMA_VERSION
from .evaluator import FAILURE_TAG_DESCRIPTIONS, describe_failure_tags, evaluate_trace
from .mock_agent import list_scenarios
from .paired_stats import compare_trace_suites
from .rl_dataset import (
    build_rollout_dataset,
    export_grpo_dataset,
    grpo_records_to_jsonl,
)
from .schemas import AgentTrace
from .swebench_cohort import (
    BASELINE_MODEL,
    CANDIDATE_MODEL,
    SWEBENCH_PAIRED_DATASET,
    build_builtin_paired_cohort,
)


def _load_traces_from_path(path: Path) -> list[AgentTrace]:
    if path.is_file():
        raw = path.read_text(encoding="utf-8").strip()
        if path.suffix == ".jsonl":
            traces = [AgentTrace.model_validate_json(line) for line in raw.splitlines() if line.strip()]
        else:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                traces = [AgentTrace.model_validate(item) for item in parsed]
            else:
                traces = [AgentTrace.model_validate(parsed)]
    elif path.is_dir():
        traces = [
            AgentTrace.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(path.glob("*.json"))
        ]
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    for tr in traces:
        if tr.metrics is None:
            tr.metrics = evaluate_trace(tr)
    return traces


def _cmd_compare(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    store_filters = (args.candidate_model, args.baseline_model, args.dataset)
    use_store = any(value is not None for value in store_filters)
    if args.candidate_path is not None or args.baseline_path is not None:
        if not args.candidate_path or not args.baseline_path:
            parser.error("compare requires both --candidate-path and --baseline-path.")
        if use_store:
            parser.error("Use --candidate-path and --baseline-path without model or dataset filters.")
        cand_traces = _load_traces_from_path(Path(args.candidate_path))
        base_traces = _load_traces_from_path(Path(args.baseline_path))
    elif use_store:
        if not args.candidate_model or not args.baseline_model:
            parser.error("Stored comparisons require both --candidate-model and --baseline-model.")
        cand_summaries = trace_store.list_traces(dataset=args.dataset, model=args.candidate_model)
        base_summaries = trace_store.list_traces(dataset=args.dataset, model=args.baseline_model)
        cand_traces = [trace_store.load_trace(s["trace_id"]) for s in cand_summaries]
        base_traces = [trace_store.load_trace(s["trace_id"]) for s in base_summaries]
    else:
        cand_summaries = trace_store.list_traces(dataset=SWEBENCH_PAIRED_DATASET, model=CANDIDATE_MODEL)
        base_summaries = trace_store.list_traces(dataset=SWEBENCH_PAIRED_DATASET, model=BASELINE_MODEL)
        if cand_summaries and base_summaries:
            cand_traces = [trace_store.load_trace(s["trace_id"]) for s in cand_summaries]
            base_traces = [trace_store.load_trace(s["trace_id"]) for s in base_summaries]
        else:
            cand_traces, base_traces = build_builtin_paired_cohort()

    report = compare_trace_suites(
        candidate_traces=cand_traces,
        baseline_traces=base_traces,
        candidate_label=args.candidate_label,
        baseline_label=args.baseline_label,
        min_pass_rate_delta=args.min_pass_rate_delta,
        max_token_inflation_ratio=args.max_token_inflation_ratio,
    )

    rendered = report.model_dump_json(indent=2) if args.json else report.markdown_summary
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if args.no_gate:
        return 0
    return 0 if report.gate_passed else 1


def _cmd_export_grpo(args: argparse.Namespace) -> int:
    summaries = trace_store.list_traces(dataset=args.dataset, task_id=args.task_id)
    if summaries:
        traces = [trace_store.load_trace(s["trace_id"]) for s in summaries]
    else:
        cand, base = build_builtin_paired_cohort()
        traces = [*cand, *base]
        if args.task_id:
            traces = [t for t in traces if t.task.task_id == args.task_id]

    records = export_grpo_dataset(traces, gamma=args.gamma, step_cost=args.step_cost)
    jsonl = grpo_records_to_jsonl(records)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(jsonl, encoding="utf-8")
    else:
        sys.stdout.write(jsonl)
    return 0


def build_static_demo_bundle() -> dict[str, object]:
    """Assemble deterministic static JSON snapshot for zero-backend GitHub Pages demo mode."""
    summaries = trace_store.list_traces()
    traces_by_id: dict[str, dict[str, object]] = {}
    rollouts_by_id: dict[str, dict[str, object]] = {}
    trace_objs: list[AgentTrace] = []

    for item in summaries:
        tid = str(item["trace_id"])
        tr = trace_store.load_trace(tid)
        tr.metrics = evaluate_trace(tr)
        trace_objs.append(tr)
        traces_by_id[tid] = json.loads(tr.model_dump_json())
        rollout = build_rollout_dataset(tr)
        rollouts_by_id[tid] = json.loads(rollout.model_dump_json())

    cand_swe = [t for t in trace_objs if t.task.dataset == SWEBENCH_PAIRED_DATASET and t.runtime.model == CANDIDATE_MODEL]
    base_swe = [t for t in trace_objs if t.task.dataset == SWEBENCH_PAIRED_DATASET and t.runtime.model == BASELINE_MODEL]
    if not cand_swe or not base_swe:
        cand_swe, base_swe = build_builtin_paired_cohort()

    suite_report = compare_trace_suites(cand_swe, base_swe)
    grpo_records = export_grpo_dataset(trace_objs)
    analytics = trace_store.query_trace_analytics()

    sample_dir = trace_store.get_project_root() / "examples" / "sample_imports"
    samples = []
    if sample_dir.exists():
        for path in sorted(sample_dir.iterdir()):
            if path.suffix in {".json", ".jsonl"}:
                fmt = "openhands" if "openhands" in path.name else "openai" if "openai" in path.name else "auto"
                samples.append({"name": path.name, "format": fmt, "content": path.read_text(encoding="utf-8")})

    serialized_summaries = json.loads(json.dumps(summaries, default=str))

    return {
        "version": {
            "app_name": APP_NAME,
            "app_version": APP_VERSION,
            "schema_version": TRACE_SCHEMA_VERSION,
        },
        "scenarios": list_scenarios(),
        "adapters": {
            "adapters": list_supported_adapters(),
            "samples": samples,
        },
        "failure_tags": describe_failure_tags(list(FAILURE_TAG_DESCRIPTIONS)),
        "runs": serialized_summaries,
        "traces": traces_by_id,
        "rollouts": rollouts_by_id,
        "grpo_rollouts": [json.loads(r.model_dump_json()) for r in grpo_records],
        "suite_comparison": json.loads(suite_report.model_dump_json()),
        "analytics": analytics,
    }


def _cmd_export_static_demo(args: argparse.Namespace) -> int:
    bundle = build_static_demo_bundle()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"Exported static demo snapshot ({len(bundle['runs'])} traces) -> {out_path}")  # type: ignore[arg-type]
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracelab",
        description="TraceLab v2.0 CLI: TRACE paired statistical regression gate & GRPO rollout exporter.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cmp_p = sub.add_parser("compare", help="Run paired TRACE suite regression analysis and CI gate.")
    cmp_p.add_argument("--candidate-path", help="Candidate trace JSON/JSONL file or directory.")
    cmp_p.add_argument("--baseline-path", help="Baseline trace JSON/JSONL file or directory.")
    cmp_p.add_argument("--candidate-model", help="Filter stored runs by candidate model name.")
    cmp_p.add_argument("--baseline-model", help="Filter stored runs by baseline model name.")
    cmp_p.add_argument("--dataset", help="Optional dataset filter when querying trace store.")
    cmp_p.add_argument("--candidate-label", help="Display label for candidate suite.")
    cmp_p.add_argument("--baseline-label", help="Display label for baseline suite.")
    cmp_p.add_argument("--min-pass-rate-delta", type=float, default=-0.02, help="Gate floor for paired pass_rate delta.")
    cmp_p.add_argument("--max-token-inflation-ratio", type=float, default=1.50, help="Max candidate/baseline token ratio.")
    cmp_p.add_argument("--markdown", action="store_true", help="Emit GitHub PR Markdown table (default).")
    cmp_p.add_argument("--json", action="store_true", help="Emit full JSON SuiteComparisonReport.")
    cmp_p.add_argument("--no-gate", action="store_true", help="Always return exit code 0 even if gate fails.")
    cmp_p.add_argument("--output", help="Optional file path to write report.")

    grpo_p = sub.add_parser("export-grpo", help="Export PBRS + GRPO group-normalized verl JSONL rollouts.")
    grpo_p.add_argument("--task-id", help="Filter by task_id.")
    grpo_p.add_argument("--dataset", help="Filter by dataset.")
    grpo_p.add_argument("--gamma", type=float, default=1.0, help="PBRS discount factor gamma.")
    grpo_p.add_argument("--step-cost", type=float, default=0.01, help="Per-step action cost.")
    grpo_p.add_argument("--output", help="Output JSONL path (defaults to stdout).")

    demo_p = sub.add_parser("export-static-demo", help="Generate static demo-data.json for GitHub Pages.")
    demo_p.add_argument(
        "--output",
        default="frontend/public/demo-data.json",
        help="Destination path for static demo bundle.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        return _cmd_compare(args, parser)
    if args.command == "export-grpo":
        return _cmd_export_grpo(args)
    if args.command == "export-static-demo":
        return _cmd_export_static_demo(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
