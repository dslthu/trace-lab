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
  const hitRateText =
    metrics.prefix_cache_hit_rate != null
      ? `${(metrics.prefix_cache_hit_rate * 100).toFixed(1)}%`
      : "n/a";
  const ampText =
    metrics.token_amplification_factor != null
      ? `${metrics.token_amplification_factor.toFixed(2)}x`
      : "1.00x";
  const deadCtxText =
    metrics.dead_context_ratio != null
      ? `${Math.round(metrics.dead_context_ratio * 100)}%`
      : "0%";

  const items = [
    ["Total Tokens", metrics.total_tokens.toLocaleString()],
    ["KV Prefix Hit Rate", hitRateText],
    ["Token Amplification", ampText],
    ["Dead Context Waste", deadCtxText],
    ["Total Latency", `${metrics.total_latency_ms.toLocaleString()} ms`],
    [
      "R / E / T Steps",
      `${metrics.file_read_count} / ${metrics.file_edit_count} / ${metrics.test_run_count}`,
    ],
  ];

  const prefixBreaks = metrics.prefix_break_events ?? [];
  const ungroundedFiles = metrics.ungrounded_edit_files ?? [];

  return (
    <section className="panel">
      <div className="sectionHeader">
        <h2>Trajectory &amp; KV-Prefix Telemetry</h2>
        <span className="mutedSmall">
          {steps.length} steps
          {metrics.loop_period ? ` · loop period k=${metrics.loop_period}` : ""}
        </span>
      </div>

      <div className="metricsGrid">
        {items.map(([label, value]) => (
          <div className="metric" key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>

      {ungroundedFiles.length > 0 && (
        <div className="prefixBreakSection">
          <h4>Ungrounded Causal Edits (Edited Before Reading Target File)</h4>
          <div className="miniTagStack">
            {ungroundedFiles.map((path) => (
              <span className="introducedTag" key={path}>
                {path}
              </span>
            ))}
          </div>
        </div>
      )}

      {prefixBreaks.length > 0 && (
        <div className="prefixBreakSection">
          <h4>KV-Prefix Cache Invalidation Diagnostics ({prefixBreaks.length})</h4>
          <div className="prefixBreakList">
            {prefixBreaks.map((ev) => (
              <div className="prefixBreakCard" key={`${ev.step_id}-${ev.cause}`}>
                <div className="tagCardTop">
                  <span className="tag">Step #{ev.step_id}</span>
                  <span className="severityChip sev-medium">{ev.cause}</span>
                  <span className="codePill">
                    -{ev.invalidated_tokens.toLocaleString()} cached tok
                  </span>
                </div>
                <span className="tagDescription">{ev.detail}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="latencyBreakdown">
        <div className="latencyHeader">
          <span>Latency Distribution by Step Type</span>
          <span>{metrics.total_latency_ms.toLocaleString()} ms</span>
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
