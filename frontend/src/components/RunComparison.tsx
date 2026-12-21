import { useEffect, useState } from "react";
import { getDefaultSuiteComparison } from "../api";
import type { AgentTrace, FailureTagDescription, SuiteComparisonReport } from "../types";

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

function fmtSigned(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined) return "N/A";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(digits)}`;
}

export function RunComparison({ primary, comparison, failureCatalog, onSwap }: Props) {
  const [suiteReport, setSuiteReport] = useState<SuiteComparisonReport | null>(null);

  useEffect(() => {
    let cancelled = false;
    getDefaultSuiteComparison()
      .then((rep) => {
        if (!cancelled) setSuiteReport(rep);
      })
      .catch(() => {
        // Optional cohort view when custom empty store is active
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="comparisonStack">
      {suiteReport && (
        <section className="panel">
          <div className="sectionHeader">
            <div>
              <p className="eyebrow">AAAI 2027 TRACE Paired Cohort Estimands</p>
              <h2>Suite-Level Statistical Regression Gate (N = {suiteReport.n_paired_tasks} Paired Tasks)</h2>
            </div>
            <span className={suiteReport.gate_passed ? "statusBadge success" : "statusBadge failed"}>
              {suiteReport.gate_passed ? "CI GATE PASS" : "CI GATE FAIL"}
            </span>
          </div>

          <div className="traceEstimandBanner">
            <div className="metric">
              <span>Static Contrast (tau_static)</span>
              <strong className="monoText">{fmtSigned(suiteReport.transfer_analysis.tau_static)}</strong>
            </div>
            <div className="metric">
              <span>Closed-Loop Contrast (tau_loop)</span>
              <strong className="monoText successText">{fmtSigned(suiteReport.transfer_analysis.tau_loop)}</strong>
            </div>
            <div className="metric">
              <span>Transfer Gap (G = tau_loop - tau_static)</span>
              <strong className="monoText successText">{fmtSigned(suiteReport.transfer_analysis.transfer_gap_g)}</strong>
            </div>
            <div className="metric">
              <span>4-Term Shift Residual</span>
              <strong className="monoText">
                {suiteReport.transfer_analysis.composition_shift
                  ? suiteReport.transfer_analysis.composition_shift.residual.toExponential(1)
                  : "0.0e+0"}
              </strong>
            </div>
          </div>

          <div className="rolloutTableWrap">
            <table className="rolloutTable">
              <thead>
                <tr>
                  <th>Metric Family</th>
                  <th>Candidate Mean</th>
                  <th>Baseline Mean</th>
                  <th>Paired Delta</th>
                  <th>95% Paired Bootstrap CI</th>
                  <th>Exact DP Sign-Flip p</th>
                  <th>Holm p_adj</th>
                </tr>
              </thead>
              <tbody>
                {suiteReport.contrasts.map((c) => {
                  const good = c.higher_is_better ? c.paired_delta > 0 : c.paired_delta < 0;
                  return (
                    <tr key={c.metric}>
                      <td className="monoText">
                        <strong>{c.metric}</strong>
                      </td>
                      <td className="monoText">{c.candidate_mean.toFixed(4)}</td>
                      <td className="monoText">{c.baseline_mean.toFixed(4)}</td>
                      <td className={`monoText ${good ? "delta-good" : c.paired_delta === 0 ? "delta-neutral" : "delta-bad"}`}>
                        <strong>{fmtSigned(c.paired_delta)}</strong>
                      </td>
                      <td className="monoText">
                        [{fmtSigned(c.ci_low)}, {fmtSigned(c.ci_high)}]
                      </td>
                      <td className="monoText">{c.p_value_raw.toFixed(4)}</td>
                      <td className="monoText">{c.p_value_holm.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {!primary || !comparison ? (
        <section className="panel">
          <h2>Side-by-Side Trajectory Diff</h2>
          <p className="muted">
            Select a comparison baseline run from the top bar or sidebar to inspect outcome, KV-prefix hit rate, latency, and failure-mode deltas.
          </p>
        </section>
      ) : (
        <SinglePairComparison
          primary={primary}
          comparison={comparison}
          failureCatalog={failureCatalog}
          onSwap={onSwap}
        />
      )}
    </div>
  );
}

function SinglePairComparison({ primary, comparison, failureCatalog, onSwap }: Props) {
  if (!primary || !comparison) return null;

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

  const pHit = pm?.prefix_cache_hit_rate != null ? Math.round(pm.prefix_cache_hit_rate * 100) : null;
  const cHit = cm?.prefix_cache_hit_rate != null ? Math.round(cm.prefix_cache_hit_rate * 100) : null;

  const pDead = pm?.dead_context_ratio != null ? Math.round(pm.dead_context_ratio * 100) : null;
  const cDead = cm?.dead_context_ratio != null ? Math.round(cm.dead_context_ratio * 100) : null;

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
      label: "KV Prefix Cache Hit Rate",
      primaryText: pHit != null ? `${pHit}%` : "n/a",
      baselineText: cHit != null ? `${cHit}%` : "n/a",
      delta: formatNumericDelta(pHit, cHit, " pp", false),
    },
    {
      label: "Dead Context Waste Ratio",
      primaryText: pDead != null ? `${pDead}%` : "n/a",
      baselineText: cDead != null ? `${cDead}%` : "n/a",
      delta: formatNumericDelta(pDead, cDead, " pp", true),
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
  ];

  return (
    <section className="panel">
      <div className="sectionHeader">
        <div>
          <p className="eyebrow">Single-Task Trajectory Pair</p>
          <h2>Candidate vs. Baseline Iteration Diff</h2>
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
