import type {
  AdaptersCatalog,
  AgentTrace,
  FailureTagDescription,
  RolloutDataset,
  RunSummary,
  ScenarioSpec,
  VersionInfo,
} from "./types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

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

export function getVersion(): Promise<VersionInfo> {
  return request<VersionInfo>("/version");
}

export function listScenarios(): Promise<ScenarioSpec[]> {
  return request<ScenarioSpec[]>("/scenarios");
}

export function getAdaptersCatalog(): Promise<AdaptersCatalog> {
  return request<AdaptersCatalog>("/adapters");
}

export function listRuns(): Promise<RunSummary[]> {
  return request<RunSummary[]>("/runs");
}

export function runSimulation(scenario = "passing_fix"): Promise<AgentTrace> {
  return request<AgentTrace>(`/runs/mock?scenario=${encodeURIComponent(scenario)}`, {
    method: "POST",
  });
}

export function ingestTrace(format: string, payload: string): Promise<AgentTrace> {
  return request<AgentTrace>("/runs/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ format, payload, save: true }),
  });
}

export function getRun(traceId: string): Promise<AgentTrace> {
  return request<AgentTrace>(`/runs/${encodeURIComponent(traceId)}`);
}

export function deleteRun(traceId: string): Promise<{ deleted: string }> {
  return request<{ deleted: string }>(`/runs/${encodeURIComponent(traceId)}`, {
    method: "DELETE",
  });
}

export function getFailureTags(): Promise<FailureTagDescription[]> {
  return request<FailureTagDescription[]>("/failure-tags");
}

export function getRollout(traceId: string): Promise<RolloutDataset> {
  return request<RolloutDataset>(`/runs/${encodeURIComponent(traceId)}/rollout`);
}

export function getRolloutJsonlUrl(traceId: string): string {
  return `${API_BASE_URL}/runs/${encodeURIComponent(traceId)}/rollout.jsonl`;
}
