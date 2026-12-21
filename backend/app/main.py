from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import trace_store
from .adapters import ingest_trace, list_supported_adapters
from .constants import APP_NAME, APP_VERSION, TRACE_SCHEMA_VERSION
from .evaluator import FAILURE_TAG_DESCRIPTIONS, describe_failure_tags
from .mock_agent import list_scenarios, run_mock_agent
from .paired_stats import SuiteComparisonReport, compare_trace_suites
from .rl_dataset import (
    GRPORolloutRecord,
    RolloutDataset,
    build_rollout_dataset,
    export_grpo_dataset,
    grpo_records_to_jsonl,
    rollout_to_jsonl,
)
from .schemas import AgentStep, AgentTrace, EvaluationMetrics
from .swebench_cohort import (
    BASELINE_MODEL,
    CANDIDATE_MODEL,
    SWEBENCH_PAIRED_DATASET,
    build_builtin_paired_cohort,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(APP_NAME)

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="Agent Trajectory Observability, TRACE Paired Statistical Evaluation & GRPO Rollout Platform",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestRequest(BaseModel):
    format: str = "auto"
    payload: str | dict[str, Any] | list[Any]
    save: bool = True


class SuiteCompareRequest(BaseModel):
    candidate_trace_ids: list[str] = Field(default_factory=list)
    baseline_trace_ids: list[str] = Field(default_factory=list)
    candidate_traces: list[AgentTrace] = Field(default_factory=list)
    baseline_traces: list[AgentTrace] = Field(default_factory=list)
    candidate_model: str | None = None
    baseline_model: str | None = None
    dataset: str | None = None
    candidate_label: str | None = None
    baseline_label: str | None = None
    min_pass_rate_delta: float = -0.02
    max_token_inflation_ratio: float = 1.50
    use_builtin_if_empty: bool = False


def _log_event(event: str, **fields: object) -> None:
    logger.info(json.dumps({"event": event, **fields}, default=str))


def _toy_repo_root() -> Path:
    return trace_store.get_project_root() / "examples" / "repos" / "toy_repo"


def _sample_imports_dir() -> Path:
    return trace_store.get_project_root() / "examples" / "sample_imports"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/version")
def version() -> dict[str, str]:
    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "schema_version": TRACE_SCHEMA_VERSION,
    }


@app.get("/scenarios")
def scenarios() -> list[dict[str, Any]]:
    return list_scenarios()


@app.get("/adapters")
def adapters() -> dict[str, Any]:
    samples: list[dict[str, str]] = []
    sample_dir = _sample_imports_dir()
    if sample_dir.exists():
        for path in sorted(sample_dir.iterdir()):
            if path.suffix in {".json", ".jsonl"}:
                fmt = "openhands" if "openhands" in path.name else "openai" if "openai" in path.name else "auto"
                samples.append(
                    {
                        "name": path.name,
                        "format": fmt,
                        "content": path.read_text(encoding="utf-8"),
                    }
                )
    return {
        "adapters": list_supported_adapters(),
        "samples": samples,
    }


@app.post("/runs/mock", response_model=AgentTrace)
def run_mock(scenario: str = Query(default="passing_fix")) -> AgentTrace:
    _log_event("simulation_started", repo=str(_toy_repo_root()), scenario=scenario)
    try:
        trace = run_mock_agent(_toy_repo_root(), scenario=scenario)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    trace_store.save_trace(trace)
    _log_event(
        "simulation_finished",
        trace_id=trace.trace_id,
        scenario=scenario,
        success=trace.metrics.success if trace.metrics else None,
        total_latency_ms=trace.metrics.total_latency_ms if trace.metrics else None,
        failure_tags=trace.metrics.failure_tags if trace.metrics else [],
    )
    return trace


@app.post("/runs/ingest", response_model=AgentTrace)
def ingest_run(req: IngestRequest) -> AgentTrace:
    try:
        trace = ingest_trace(req.payload, adapter_format=req.format)
        if req.save:
            trace_store.save_trace(trace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _log_event(
        "trace_ingested",
        trace_id=trace.trace_id,
        adapter_format=req.format,
        scaffold=trace.runtime.scaffold,
        success=trace.metrics.success if trace.metrics else None,
        failure_tags=trace.metrics.failure_tags if trace.metrics else [],
    )
    return trace


@app.get("/runs")
def runs(
    dataset: str | None = Query(default=None),
    model: str | None = Query(default=None),
    task_id: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    return trace_store.list_traces(dataset=dataset, model=model, task_id=task_id)


@app.get("/analytics/summary")
def analytics_summary(dataset: str | None = Query(default=None)) -> dict[str, Any]:
    return trace_store.query_trace_analytics(dataset=dataset)


@app.get("/runs/{trace_id}", response_model=AgentTrace)
def get_run(trace_id: str) -> AgentTrace:
    try:
        return trace_store.load_trace(trace_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Trace not found") from exc


@app.delete("/runs/{trace_id}")
def remove_run(trace_id: str) -> dict[str, str]:
    try:
        trace_store.delete_trace(trace_id)
        return {"deleted": trace_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Trace not found") from exc


@app.get("/runs/{trace_id}/steps", response_model=list[AgentStep])
def get_steps(trace_id: str) -> list[AgentStep]:
    return get_run(trace_id).steps


@app.get("/runs/{trace_id}/metrics", response_model=Optional[EvaluationMetrics])
def get_metrics(trace_id: str) -> EvaluationMetrics | None:
    return get_run(trace_id).metrics


@app.get("/failure-tags")
def get_failure_tags() -> list[dict[str, str]]:
    return describe_failure_tags(list(FAILURE_TAG_DESCRIPTIONS))


@app.get("/runs/{trace_id}/failure-tags")
def get_trace_failure_tags(trace_id: str) -> list[dict[str, str]]:
    trace = get_run(trace_id)
    return describe_failure_tags(trace.metrics.failure_tags if trace.metrics else [])


@app.get("/runs/{trace_id}/rollout", response_model=RolloutDataset)
def get_rollout(trace_id: str) -> RolloutDataset:
    return build_rollout_dataset(get_run(trace_id))


@app.get("/runs/{trace_id}/rollout.jsonl", response_class=PlainTextResponse)
def get_rollout_jsonl(trace_id: str) -> PlainTextResponse:
    dataset = build_rollout_dataset(get_run(trace_id))
    return PlainTextResponse(
        content=rollout_to_jsonl(dataset),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{trace_id}_rollout.jsonl"'},
    )


def _load_filtered_traces(
    dataset: str | None = None,
    model: str | None = None,
    task_id: str | None = None,
) -> list[AgentTrace]:
    summaries = trace_store.list_traces(dataset=dataset, model=model, task_id=task_id)
    return [trace_store.load_trace(item["trace_id"]) for item in summaries]


@app.get("/rollouts/grpo", response_model=list[GRPORolloutRecord])
def get_grpo_rollouts(
    task_id: str | None = Query(default=None),
    dataset: str | None = Query(default=None),
) -> list[GRPORolloutRecord]:
    traces = _load_filtered_traces(dataset=dataset, task_id=task_id)
    return export_grpo_dataset(traces)


@app.get("/rollouts/grpo.jsonl", response_class=PlainTextResponse)
def get_grpo_rollouts_jsonl(
    task_id: str | None = Query(default=None),
    dataset: str | None = Query(default=None),
) -> PlainTextResponse:
    traces = _load_filtered_traces(dataset=dataset, task_id=task_id)
    records = export_grpo_dataset(traces)
    filename = f"grpo_{task_id or dataset or 'all'}.jsonl"
    return PlainTextResponse(
        content=grpo_records_to_jsonl(records),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/suites/compare", response_model=SuiteComparisonReport)
def compare_suites_endpoint(req: SuiteCompareRequest) -> SuiteComparisonReport:
    try:
        cand_traces = list(req.candidate_traces)
        base_traces = list(req.baseline_traces)

        if not cand_traces and req.candidate_trace_ids:
            cand_traces = [trace_store.load_trace(tid) for tid in req.candidate_trace_ids]
        if not base_traces and req.baseline_trace_ids:
            base_traces = [trace_store.load_trace(tid) for tid in req.baseline_trace_ids]

        if not cand_traces and req.candidate_model:
            cand_traces = _load_filtered_traces(dataset=req.dataset, model=req.candidate_model)
        if not base_traces and req.baseline_model:
            base_traces = _load_filtered_traces(dataset=req.dataset, model=req.baseline_model)

        if (not cand_traces or not base_traces) and req.use_builtin_if_empty:
            cand_traces, base_traces = build_builtin_paired_cohort()

        return compare_trace_suites(
            candidate_traces=cand_traces,
            baseline_traces=base_traces,
            candidate_label=req.candidate_label,
            baseline_label=req.baseline_label,
            min_pass_rate_delta=req.min_pass_rate_delta,
            max_token_inflation_ratio=req.max_token_inflation_ratio,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/suites/compare/default", response_model=SuiteComparisonReport)
def compare_default_swebench_suite() -> SuiteComparisonReport:
    cand_traces = _load_filtered_traces(dataset=SWEBENCH_PAIRED_DATASET, model=CANDIDATE_MODEL)
    base_traces = _load_filtered_traces(dataset=SWEBENCH_PAIRED_DATASET, model=BASELINE_MODEL)
    if not cand_traces or not base_traces:
        cand_traces, base_traces = build_builtin_paired_cohort()
    return compare_trace_suites(
        candidate_traces=cand_traces,
        baseline_traces=base_traces,
        candidate_label=f"{CANDIDATE_MODEL} ({cand_traces[0].runtime.scaffold})",
        baseline_label=f"{BASELINE_MODEL} ({base_traces[0].runtime.scaffold})",
    )
