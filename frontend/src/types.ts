export type StepType =
  | "model_call"
  | "tool_call"
  | "file_read"
  | "file_edit"
  | "test_run"
  | "observation"
  | "final";

export type StepStatus = "ok" | "error" | "timeout" | "skipped";

export interface TaskMetadata {
  task_id: string;
  dataset: string;
  repo_name: string;
  prompt: string;
  expected_answer: string | null;
  metadata: Record<string, unknown>;
}

export interface RuntimeMetadata {
  run_id: string;
  model: string;
  scaffold: string;
  agent_version: string;
  container_image: string | null;
  git_commit: string | null;
  started_at: string;
  ended_at: string | null;
}

export interface AgentStep {
  step_id: number;
  step_type: StepType;
  timestamp: string;
  status: StepStatus;
  reasoning_summary: string | null;
  action: Record<string, unknown> | null;
  observation: Record<string, unknown> | null;
  input_tokens: number | null;
  output_tokens: number | null;
  latency_ms: number | null;
  artifacts: Record<string, unknown> | null;
  error_message: string | null;
}

export interface EvaluationMetrics {
  success: boolean;
  pass_rate: number | null;
  total_tokens: number;
  total_latency_ms: number;
  tool_call_count: number;
  file_read_count: number;
  file_edit_count: number;
  test_run_count: number;
  failure_tags: string[];
}

export interface AgentTrace {
  schema_version: string;
  trace_id: string;
  task: TaskMetadata;
  runtime: RuntimeMetadata;
  steps: AgentStep[];
  metrics: EvaluationMetrics | null;
  final_output: string | null;
}

export interface RunSummary {
  trace_id: string;
  task_id: string;
  dataset?: string;
  repo_name: string;
  prompt?: string;
  model: string;
  scaffold: string;
  git_commit?: string | null;
  success: boolean | null;
  pass_rate?: number | null;
  failure_tags: string[];
  total_tokens: number | null;
  total_latency_ms: number | null;
  step_count: number;
  started_at: string;
  ended_at: string | null;
}

export interface FailureTagDescription {
  tag: string;
  category?: string;
  severity?: string;
  description: string;
}

export interface ScenarioSpec {
  id: string;
  title: string;
  model: string;
  scaffold: string;
  agent_version: string;
  git_commit: string;
  description: string;
  expected_success: boolean;
  expected_tags: string[];
}

export interface AdapterInfo {
  id: string;
  description: string;
}

export interface SampleImportPayload {
  name: string;
  format: string;
  content: string;
}

export interface AdaptersCatalog {
  adapters: AdapterInfo[];
  samples: SampleImportPayload[];
}

export interface RolloutTransition {
  trace_id: string;
  step_id: number;
  state_summary: string;
  action_type: string;
  action: Record<string, unknown> | null;
  observation: Record<string, unknown> | null;
  reward: number;
  done: boolean;
  metadata: Record<string, unknown>;
}

export interface RolloutDataset {
  trace_id: string;
  task_id: string;
  success: boolean;
  total_reward: number;
  transitions: RolloutTransition[];
}

export interface VersionInfo {
  app_name: string;
  app_version: string;
  schema_version: string;
}
