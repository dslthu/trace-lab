import type { AgentStep, EvaluationMetrics, StepType } from "../types";

interface Props {
  metrics: EvaluationMetrics | null;
  steps: AgentStep[];
}

const STEP_COLORS: Record<StepType, string> = {
  model_call: "#6366f1",
  file_read: "#0ea5e9",
  file_edit: "#f59e0b",
  test_run: "#10b981",
  tool_call: "#8b5cf6",
  observation: "#64748b",
  final: "#334155",
};

export function MetricsPanel({ metrics, steps }: Props) {
  if (!metrics) {
    return <section className="panel">No evaluation metrics recorded.</section>;
  }

  const latencyByType = steps.reduce<Record<string, number>>((acc, step) => {
    const ms = step.latency_ms ?? 0;
    acc[step.step_type] = (acc[step.step_type] ?? 0) + ms;
    return acc;
  }, {});

  const totalLatency = Math.max(metrics.total_latency_ms, 1);

  const items = [
    ["Total Tokens", metrics.total_tokens.toLocaleString()],
    ["Total Latency", `${metrics.total_latency_ms.toLocaleString()} ms`],
    ["File Reads", String(metrics.file_read_count)],
    ["File Edits", String(metrics.file_edit_count)],
    ["Test Runs", String(metrics.test_run_count)],
    ["Tool Calls", String(metrics.tool_call_count)],
  ];

  return (
    <section className="panel">
      <div className="sectionHeader">
        <h2>Trajectory Telemetry</h2>
        <span className="mutedSmall">{steps.length} recorded steps</span>
      </div>

      <div className="metricsGrid">
        {items.map(([label, value]) => (
          <div className="metric" key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>

      <div className="latencyBreakdown">
        <div className="latencyHeader">
          <span>Latency Distribution by Step Type</span>
          <span>{metrics.total_latency_ms} ms</span>
        </div>
        <div className="latencyBarTrack">
          {Object.entries(latencyByType).map(([type, ms]) => {
            if (ms <= 0) return null;
            const widthPct = Math.max((ms / totalLatency) * 100, 2);
            const color = STEP_COLORS[type as StepType] ?? "#64748b";
            return (
              <div
                className="latencySegment"
                key={type}
                style={{ width: `${widthPct}%`, backgroundColor: color }}
                title={`${type}: ${ms} ms (${Math.round((ms / totalLatency) * 100)}%)`}
              />
            );
          })}
        </div>
        <div className="latencyLegend">
          {Object.entries(latencyByType).map(([type, ms]) => (
            <span className="legendItem" key={type}>
              <i style={{ backgroundColor: STEP_COLORS[type as StepType] ?? "#64748b" }} />
              {type} ({ms}ms)
            </span>
          ))}
        </div>
      </div>
    </section>
  );
}
