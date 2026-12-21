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

export interface PrefixBreakEvent {
  step_id: number;
  cause: string;
  previous_input_tokens: number;
  current_input_tokens: number;
  cached_input_tokens: number;
  invalidated_tokens: number;
  detail: string;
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
  cached_input_tokens?: number | null;
  cache_write_tokens?: number | null;
  sandbox_idle_ms?: number | null;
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
  ungrounded_edit_files?: string[];
  dead_read_files?: string[];
  dead_context_ratio?: number;
  loop_period?: number | null;
  cached_input_tokens?: number;
  uncached_prefill_tokens?: number;
  prefix_cache_hit_rate?: number | null;
  token_amplification_factor?: number;
  prefix_break_events?: PrefixBreakEvent[];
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
  cached_input_tokens?: number | null;
  prefix_cache_hit_rate?: number | null;
  token_amplification_factor?: number | null;
  dead_context_ratio?: number | null;
  prefix_break_count?: number;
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
  potential_before?: number;
  potential_after?: number;
  loss_mask?: number;
  metadata: Record<string, unknown>;
}

export interface RolloutDataset {
  trace_id: string;
  task_id: string;
  success: boolean;
  total_reward: number;
  shaping_method?: string;
  gamma?: number;
  step_cost?: number;
  transitions: RolloutTransition[];
}

export interface VerlSegment {
  role: string;
  step_id: number | null;
  content: string;
  loss_mask: number;
  step_reward: number;
}

export interface GRPORolloutRecord {
  group_id: string;
  task_id: string;
  trace_id: string;
  repo_name: string;
  model: string;
  scaffold: string;
  group_size: number;
  success: boolean;
  episode_return: number;
  group_mean_return: number;
  group_std_return: number;
  grpo_advantage: number;
  assistant_segments: number;
  masked_env_segments: number;
  segment_loss_masks: number[];
  segments: VerlSegment[];
}

export interface MetricContrastReport {
  metric: string;
  higher_is_better: boolean;
  n_paired: number;
  candidate_mean: number;
  baseline_mean: number;
  paired_delta: number;
  ci_low: number;
  ci_high: number;
  p_value_raw: number;
  p_value_holm: number;
  loo_min: number | null;
  loo_max: number | null;
}

export interface TraceTransferReport {
  n_paired: number;
  tau_static: number | null;
  tau_loop: number;
  transfer_gap_g: number | null;
  composition_shift: Record<string, number> | null;
}

export interface TaskPairDiff {
  task_id: string;
  repo_name: string;
  candidate_trace_id: string;
  baseline_trace_id: string;
  candidate_success: boolean;
  baseline_success: boolean;
  candidate_pass_rate: number;
  baseline_pass_rate: number;
  pass_rate_delta: number;
  token_delta: number;
  candidate_prefix_hit_rate: number | null;
  baseline_prefix_hit_rate: number | null;
  resolved_tags: string[];
  introduced_tags: string[];
}

export interface SuiteComparisonReport {
  candidate_label: string;
  baseline_label: string;
  n_candidate_total: number;
  n_baseline_total: number;
  n_paired_tasks: number;
  paired_task_ids: string[];
  unpaired_candidate_tasks: string[];
  unpaired_baseline_tasks: string[];
  contrasts: MetricContrastReport[];
  transfer_analysis: TraceTransferReport;
  task_pairs: TaskPairDiff[];
  resolved_failure_counts: Record<string, number>;
  introduced_failure_counts: Record<string, number>;
  gate_passed: boolean;
  gate_reasons: string[];
  markdown_summary: string;
}

export interface VersionInfo {
  app_name: string;
  app_version: string;
  schema_version: string;
}
