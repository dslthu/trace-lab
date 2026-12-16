import type { AgentTrace, FailureTagDescription } from "../types";

interface Props {
  primary: AgentTrace | null;
  comparison: AgentTrace | null;
  failureCatalog: Record<string, FailureTagDescription>;
  onSwap?: () => void;
}

function formatNumericDelta(
  primaryVal: number | null | undefined,
  baselineVal: number | null | undefined,
  unit = "",
  lowerIsBetter = true
): { text: string; tone: "good" | "bad" | "neutral" } {
  if (
    primaryVal === null ||
    primaryVal === undefined ||
    baselineVal === null ||
    baselineVal === undefined
  ) {
    return { text: "n/a", tone: "neutral" };
  }
  const diff = primaryVal - baselineVal;
  if (diff === 0) {
    return { text: "0 (unchanged)", tone: "neutral" };
  }
  const sign = diff > 0 ? "+" : "";
  const pct =
    baselineVal !== 0 ? ` (${sign}${Math.round((diff / baselineVal) * 100)}%)` : "";
  const isImprovement = lowerIsBetter ? diff < 0 : diff > 0;
  return {
    text: `${sign}${diff.toLocaleString()}${unit}${pct}`,
    tone: isImprovement ? "good" : "bad",
  };
}

export function RunComparison({ primary, comparison, failureCatalog, onSwap }: Props) {
  if (!primary || !comparison) {
    return (
      <section className="panel">
        <h2>Side-by-Side Regression Analysis</h2>
        <p className="muted">
          Select a comparison baseline run from the top bar or sidebar to inspect outcome, cost, latency, and failure-mode deltas.
        </p>
      </section>
    );
  }

  const pm = primary.metrics;
  const cm = comparison.metrics;

  const primaryTags = new Set(pm?.failure_tags ?? []);
  const baselineTags = new Set(cm?.failure_tags ?? []);

  const resolvedTags = [...baselineTags].filter((t) => !primaryTags.has(t));
  const introducedTags = [...primaryTags].filter((t) => !baselineTags.has(t));
  const persistingTags = [...primaryTags].filter((t) => baselineTags.has(t));

  let verdictLabel = "STABLE OUTCOME";
  let verdictClass = "neutralBadge";
  if (pm?.success && !cm?.success) {
    verdictLabel = "REGRESSION RESOLVED";
    verdictClass = "statusBadge success";
  } else if (!pm?.success && cm?.success) {
    verdictLabel = "NEW REGRESSION";
    verdictClass = "statusBadge failed";
  } else if (pm?.success && cm?.success && resolvedTags.length > 0 && introducedTags.length === 0) {
    verdictLabel = "QUALITY / EFFICIENCY GAIN";
    verdictClass = "statusBadge success";
  }

  const rows: Array<{
    label: string;
    primaryText: string;
    baselineText: string;
    delta: { text: string; tone: "good" | "bad" | "neutral" };
  }> = [
    {
      label: "Verification Outcome",
      primaryText: pm?.success ? "PASS" : "FAIL",
      baselineText: cm?.success ? "PASS" : "FAIL",
      delta:
        pm?.success === cm?.success
          ? { text: "unchanged", tone: "neutral" }
          : pm?.success
            ? { text: "FAIL -> PASS", tone: "good" }
            : { text: "PASS -> FAIL", tone: "bad" },
    },
    {
      label: "Unit Test Pass Rate",
      primaryText: pm?.pass_rate != null ? `${Math.round(pm.pass_rate * 100)}%` : "n/a",
      baselineText: cm?.pass_rate != null ? `${Math.round(cm.pass_rate * 100)}%` : "n/a",
      delta: formatNumericDelta(
        pm?.pass_rate != null ? Math.round(pm.pass_rate * 100) : null,
        cm?.pass_rate != null ? Math.round(cm.pass_rate * 100) : null,
        " pp",
        false
      ),
    },
    {
      label: "Total Tokens",
      primaryText: (pm?.total_tokens ?? 0).toLocaleString(),
      baselineText: (cm?.total_tokens ?? 0).toLocaleString(),
      delta: formatNumericDelta(pm?.total_tokens, cm?.total_tokens, "", true),
    },
    {
      label: "End-to-End Latency",
      primaryText: `${(pm?.total_latency_ms ?? 0).toLocaleString()} ms`,
      baselineText: `${(cm?.total_latency_ms ?? 0).toLocaleString()} ms`,
      delta: formatNumericDelta(pm?.total_latency_ms, cm?.total_latency_ms, " ms", true),
    },
    {
      label: "Recorded Steps",
      primaryText: String(primary.steps.length),
      baselineText: String(comparison.steps.length),
      delta: formatNumericDelta(primary.steps.length, comparison.steps.length, "", true),
    },
    {
      label: "File Reads",
      primaryText: String(pm?.file_read_count ?? 0),
      baselineText: String(cm?.file_read_count ?? 0),
      delta: formatNumericDelta(pm?.file_read_count, cm?.file_read_count, "", true),
    },
    {
      label: "File Edits",
      primaryText: String(pm?.file_edit_count ?? 0),
      baselineText: String(cm?.file_edit_count ?? 0),
      delta: formatNumericDelta(pm?.file_edit_count, cm?.file_edit_count, "", true),
    },
    {
      label: "Test Executions",
      primaryText: String(pm?.test_run_count ?? 0),
      baselineText: String(cm?.test_run_count ?? 0),
      delta: {
        text: `${(pm?.test_run_count ?? 0) - (cm?.test_run_count ?? 0)}`,
        tone: "neutral",
      },
    },
  ];

  return (
    <section className="panel">
      <div className="sectionHeader">
        <div>
          <p className="eyebrow">Candidate vs. Baseline Iteration</p>
          <h2>Regression Comparison</h2>
        </div>
        <div className="badgeRow">
          {onSwap && (
            <button className="ghostButton" type="button" onClick={onSwap}>
              Swap Candidate / Baseline
            </button>
          )}
          <span className={verdictClass}>{verdictLabel}</span>
        </div>
      </div>

      <div className="compareRunCards">
        <div className="compareRunCard candidateCard">
          <span className="eyebrow">Candidate (Primary)</span>
          <strong className="monoText">{primary.trace_id}</strong>
          <span>
            {primary.runtime.model} · {primary.runtime.scaffold}
          </span>
          <span className="mutedSmall">
            task: {primary.task.task_id} · commit: {primary.runtime.git_commit ?? "n/a"}
          </span>
        </div>
        <div className="compareRunCard baselineCard">
          <span className="eyebrow">Baseline (Comparison)</span>
          <strong className="monoText">{comparison.trace_id}</strong>
          <span>
            {comparison.runtime.model} · {comparison.runtime.scaffold}
          </span>
          <span className="mutedSmall">
            task: {comparison.task.task_id} · commit: {comparison.runtime.git_commit ?? "n/a"}
          </span>
        </div>
      </div>

      <div className="comparisonTable">
        <div className="comparisonHeader">Metric</div>
        <div className="comparisonHeader">Candidate ({primary.runtime.model})</div>
        <div className="comparisonHeader">Baseline ({comparison.runtime.model})</div>
        <div className="comparisonHeader">Delta (Candidate - Baseline)</div>
        {rows.map((row) => (
          <div className="comparisonRow" key={row.label}>
            <span className="metricNameCell">{row.label}</span>
            <span className="monoText">{row.primaryText}</span>
            <span className="monoText">{row.baselineText}</span>
            <strong className={`deltaCell delta-${row.delta.tone}`}>{row.delta.text}</strong>
          </div>
        ))}
      </div>

      <div className="failureDiffThreeCol">
        <div className="diffBox resolvedBox">
          <h3>Resolved Failure Modes ({resolvedTags.length})</h3>
          {resolvedTags.length === 0 ? (
            <p className="mutedSmall">None</p>
          ) : (
            <div className="miniTagStack">
              {resolvedTags.map((t) => (
                <span className="resolvedTag" key={t} title={failureCatalog[t]?.description}>
                  ✓ {t}
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="diffBox introducedBox">
          <h3>Introduced Regressions ({introducedTags.length})</h3>
          {introducedTags.length === 0 ? (
            <p className="mutedSmall">None</p>
          ) : (
            <div className="miniTagStack">
              {introducedTags.map((t) => (
                <span className="introducedTag" key={t} title={failureCatalog[t]?.description}>
                  ✕ {t}
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="diffBox persistingBox">
          <h3>Persisting Anomalies ({persistingTags.length})</h3>
          {persistingTags.length === 0 ? (
            <p className="mutedSmall">None</p>
          ) : (
            <div className="miniTagStack">
              {persistingTags.map((t) => (
                <span className="persistingTag" key={t} title={failureCatalog[t]?.description}>
                  • {t}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
