import type {
  AdaptersCatalog,
  AgentTrace,
  FailureTagDescription,
  GRPORolloutRecord,
  RolloutDataset,
  RunSummary,
  ScenarioSpec,
  SuiteComparisonReport,
  VersionInfo,
} from "./types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
export const IS_STATIC_DEMO =
  import.meta.env.VITE_STATIC_DEMO === "1" || import.meta.env.VITE_STATIC_DEMO === "true";

interface StaticDemoBundle {
  version: VersionInfo;
  scenarios: ScenarioSpec[];
  adapters: AdaptersCatalog;
  failure_tags: FailureTagDescription[];
  runs: RunSummary[];
  traces: Record<string, AgentTrace>;
  rollouts: Record<string, RolloutDataset>;
  grpo_rollouts: GRPORolloutRecord[];
  suite_comparison: SuiteComparisonReport;
}

let staticBundlePromise: Promise<StaticDemoBundle> | null = null;

function loadStaticBundle(): Promise<StaticDemoBundle> {
  if (!staticBundlePromise) {
    const url = `${import.meta.env.BASE_URL}demo-data.json`;
    staticBundlePromise = fetch(url).then(async (res) => {
      if (!res.ok) {
        throw new Error(`Failed to load static demo snapshot (${res.status})`);
      }
      return (await res.json()) as StaticDemoBundle;
    });
  }
  return staticBundlePromise;
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, options);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) {
        detail = body.detail;
      }
    } catch {
      // keep HTTP status fallback
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function getVersion(): Promise<VersionInfo> {
  if (IS_STATIC_DEMO) {
    return (await loadStaticBundle()).version;
  }
  return request<VersionInfo>("/version");
}

export async function listScenarios(): Promise<ScenarioSpec[]> {
  if (IS_STATIC_DEMO) {
    return (await loadStaticBundle()).scenarios;
  }
  return request<ScenarioSpec[]>("/scenarios");
}

export async function getAdaptersCatalog(): Promise<AdaptersCatalog> {
  if (IS_STATIC_DEMO) {
    return (await loadStaticBundle()).adapters;
  }
  return request<AdaptersCatalog>("/adapters");
}

export async function listRuns(): Promise<RunSummary[]> {
  if (IS_STATIC_DEMO) {
    return [...(await loadStaticBundle()).runs];
  }
  return request<RunSummary[]>("/runs");
}

export async function runSimulation(scenario = "passing_fix"): Promise<AgentTrace> {
  if (IS_STATIC_DEMO) {
    const bundle = await loadStaticBundle();
    const scenarioToDemoId: Record<string, string> = {
      passing_fix: "demo_v21_verified_fix",
      edit_before_read: "demo_v10_blind_patch",
      retrieval_loop: "demo_v14_retrieval_loop",
      tool_timeout: "demo_openai_cache_timeout",
      no_tests_run: "demo_v10_blind_patch",
    };
    const templateId = scenarioToDemoId[scenario] ?? Object.keys(bundle.traces)[0];
    const template = bundle.traces[templateId];
    if (!template) {
      throw new Error("No static scenario template available");
    }
    const cloneId = `demo_sim_${scenario}_${Math.random().toString(16).slice(2, 6)}`;
    const nowIso = new Date().toISOString();
    const cloned: AgentTrace = {
      ...template,
      trace_id: cloneId,
      runtime: { ...template.runtime, started_at: nowIso },
    };
    bundle.traces[cloneId] = cloned;
    const baseRollout = bundle.rollouts[templateId];
    if (baseRollout) {
      bundle.rollouts[cloneId] = {
        ...baseRollout,
        trace_id: cloneId,
        transitions: baseRollout.transitions.map((t) => ({ ...t, trace_id: cloneId })),
      };
    }
    bundle.runs.unshift({
      trace_id: cloneId,
      task_id: cloned.task.task_id,
      dataset: cloned.task.dataset,
      repo_name: cloned.task.repo_name,
      prompt: cloned.task.prompt,
      model: cloned.runtime.model,
      scaffold: cloned.runtime.scaffold,
      git_commit: cloned.runtime.git_commit,
      success: cloned.metrics?.success ?? null,
      pass_rate: cloned.metrics?.pass_rate ?? null,
      failure_tags: cloned.metrics?.failure_tags ?? [],
      total_tokens: cloned.metrics?.total_tokens ?? 0,
      prefix_cache_hit_rate: cloned.metrics?.prefix_cache_hit_rate ?? null,
      total_latency_ms: cloned.metrics?.total_latency_ms ?? 0,
      step_count: cloned.steps.length,
      started_at: nowIso,
      ended_at: nowIso,
    });
    return cloned;
  }
  return request<AgentTrace>(`/runs/mock?scenario=${encodeURIComponent(scenario)}`, {
    method: "POST",
  });
}

export async function ingestTrace(format: string, payload: string): Promise<AgentTrace> {
  if (IS_STATIC_DEMO) {
    const bundle = await loadStaticBundle();
    if (payload.includes("url_router")) {
      const target = bundle.traces["demo_openhands_url_router"];
      if (target) return target;
    }
    if (payload.includes("session_cache")) {
      const target = bundle.traces["demo_openai_cache_timeout"];
      if (target) return target;
    }
    const parsed = JSON.parse(payload) as Partial<AgentTrace>;
    if (parsed && Array.isArray(parsed.steps)) {
      const newId = parsed.trace_id ?? `demo_import_${Math.random().toString(16).slice(2, 6)}`;
      const fallback = Object.values(bundle.traces)[0];
      const trace: AgentTrace = {
        schema_version: parsed.schema_version ?? "0.1.0",
        trace_id: newId,
        task: parsed.task ?? fallback.task,
        runtime: parsed.runtime ?? fallback.runtime,
        steps: parsed.steps,
        metrics: parsed.metrics ?? fallback.metrics,
        final_output: parsed.final_output ?? "Imported in Static Demo mode.",
      };
      bundle.traces[newId] = trace;
      bundle.runs.unshift({
        trace_id: newId,
        task_id: trace.task.task_id,
        repo_name: trace.task.repo_name,
        model: trace.runtime.model,
        scaffold: trace.runtime.scaffold,
        success: trace.metrics?.success ?? true,
        failure_tags: trace.metrics?.failure_tags ?? [],
        total_tokens: trace.metrics?.total_tokens ?? 0,
        total_latency_ms: trace.metrics?.total_latency_ms ?? 0,
        step_count: trace.steps.length,
        started_at: new Date().toISOString(),
        ended_at: null,
      });
      return trace;
    }
    throw new Error("In static demo mode, use Canonical AgentTrace JSON or quick-load sample buttons.");
  }
  return request<AgentTrace>("/runs/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ format, payload, save: true }),
  });
}

export async function getRun(traceId: string): Promise<AgentTrace> {
  if (IS_STATIC_DEMO) {
    const bundle = await loadStaticBundle();
    const trace = bundle.traces[traceId];
    if (!trace) throw new Error(`Trace not found: ${traceId}`);
    return trace;
  }
  return request<AgentTrace>(`/runs/${encodeURIComponent(traceId)}`);
}

export async function deleteRun(traceId: string): Promise<{ deleted: string }> {
  if (IS_STATIC_DEMO) {
    const bundle = await loadStaticBundle();
    bundle.runs = bundle.runs.filter((r) => r.trace_id !== traceId);
    delete bundle.traces[traceId];
    return { deleted: traceId };
  }
  return request<{ deleted: string }>(`/runs/${encodeURIComponent(traceId)}`, {
    method: "DELETE",
  });
}

export async function getFailureTags(): Promise<FailureTagDescription[]> {
  if (IS_STATIC_DEMO) {
    return (await loadStaticBundle()).failure_tags;
  }
  return request<FailureTagDescription[]>("/failure-tags");
}

export async function getRollout(traceId: string): Promise<RolloutDataset> {
  if (IS_STATIC_DEMO) {
    const bundle = await loadStaticBundle();
    const ds = bundle.rollouts[traceId];
    if (!ds) throw new Error(`Rollout not found: ${traceId}`);
    return ds;
  }
  return request<RolloutDataset>(`/runs/${encodeURIComponent(traceId)}/rollout`);
}

export async function getGrpoRollouts(taskId?: string): Promise<GRPORolloutRecord[]> {
  if (IS_STATIC_DEMO) {
    const bundle = await loadStaticBundle();
    return taskId
      ? bundle.grpo_rollouts.filter((r) => r.task_id === taskId)
      : bundle.grpo_rollouts;
  }
  const q = taskId ? `?task_id=${encodeURIComponent(taskId)}` : "";
  return request<GRPORolloutRecord[]>(`/rollouts/grpo${q}`);
}

export async function getDefaultSuiteComparison(): Promise<SuiteComparisonReport> {
  if (IS_STATIC_DEMO) {
    return (await loadStaticBundle()).suite_comparison;
  }
  return request<SuiteComparisonReport>("/suites/compare/default");
}

export function getRolloutJsonlUrl(traceId: string): string {
  return `${API_BASE_URL}/runs/${encodeURIComponent(traceId)}/rollout.jsonl`;
}

export function downloadTextAsFile(filename: string, content: string): void {
  const blob = new Blob([content], { type: "application/x-ndjson;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
