import { useEffect, useState } from "react";
import {
  IS_STATIC_DEMO,
  downloadTextAsFile,
  getGrpoRollouts,
  getRollout,
  getRolloutJsonlUrl,
} from "../api";
import type { GRPORolloutRecord, RolloutDataset } from "../types";

interface Props {
  traceId: string;
  taskId?: string;
}

export function RolloutPanel({ traceId, taskId }: Props) {
  const [dataset, setDataset] = useState<RolloutDataset | null>(null);
  const [grpoRecords, setGrpoRecords] = useState<GRPORolloutRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"pbrs" | "grpo" | "jsonl">("pbrs");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    Promise.all([getRollout(traceId), getGrpoRollouts(taskId)])
      .then(([res, grpo]) => {
        if (!cancelled) {
          setDataset(res);
          setGrpoRecords(grpo);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [traceId, taskId]);

  if (loading) {
    return <section className="panel">Building PBRS &amp; GRPO rollout datasets...</section>;
  }

  if (error) {
    return (
      <section className="panel">
        <div className="errorBanner">{error}</div>
      </section>
    );
  }

  if (!dataset) {
    return null;
  }

  const pbrsJsonl = dataset.transitions.map((t) => JSON.stringify(t)).join("\n") + "\n";
  const grpoJsonl = grpoRecords.map((r) => JSON.stringify(r)).join("\n") + "\n";
  const activeGrpo = grpoRecords.find((r) => r.trace_id === traceId);

  function handleExportJsonl() {
    if (viewMode === "grpo") {
      downloadTextAsFile(`grpo_${taskId ?? traceId}_verl.jsonl`, grpoJsonl);
      return;
    }
    if (IS_STATIC_DEMO) {
      downloadTextAsFile(`${traceId}_pbrs_rollout.jsonl`, pbrsJsonl);
    }
  }

  return (
    <section className="panel">
      <div className="sectionHeader">
        <div>
          <p className="eyebrow">Post-Training RL Pipeline (PBRS + verl GRPO Loss Masking)</p>
          <h2>RL Rollout &amp; GRPO Dataset Exporter</h2>
        </div>
        <div className="badgeRow">
          <button
            className={`ghostButton ${viewMode === "pbrs" ? "activeGhost" : ""}`}
            type="button"
            onClick={() => setViewMode("pbrs")}
          >
            PBRS Step Transitions
          </button>
          <button
            className={`ghostButton ${viewMode === "grpo" ? "activeGhost" : ""}`}
            type="button"
            onClick={() => setViewMode("grpo")}
          >
            GRPO + verl loss_mask ({grpoRecords.length})
          </button>
          <button
            className={`ghostButton ${viewMode === "jsonl" ? "activeGhost" : ""}`}
            type="button"
            onClick={() => setViewMode("jsonl")}
          >
            Raw NDJSON
          </button>
          {viewMode === "grpo" || IS_STATIC_DEMO ? (
            <button className="primaryButtonInline" type="button" onClick={handleExportJsonl}>
              {viewMode === "grpo" ? "Export verl GRPO (.jsonl)" : "Export PBRS (.jsonl)"}
            </button>
          ) : (
            <a
              className="primaryButtonInline"
              href={getRolloutJsonlUrl(traceId)}
              download={`${traceId}_rollout.jsonl`}
            >
              Export PBRS (.jsonl)
            </a>
          )}
        </div>
      </div>

      <div className="rolloutSummaryRow">
        <div className="metric">
          <span>Episode Outcome</span>
          <strong className={dataset.success ? "successText" : "failedText"}>
            {dataset.success ? "SOLVED" : "UNSOLVED"}
          </strong>
        </div>
        <div className="metric">
          <span>PBRS Shaped Return</span>
          <strong className={dataset.total_reward >= 0 ? "successText" : "failedText"}>
            {dataset.total_reward >= 0 ? `+${dataset.total_reward}` : dataset.total_reward}
          </strong>
        </div>
        <div className="metric">
          <span>GRPO Advantage (A_hat)</span>
          <strong className="monoText">
            {activeGrpo
              ? `${activeGrpo.grpo_advantage >= 0 ? "+" : ""}${activeGrpo.grpo_advantage.toFixed(3)} (G=${activeGrpo.group_size})`
              : "0.000 (G=1)"}
          </strong>
        </div>
        <div className="rewardLegendBox">
          <span>Anti-Reward-Hacking Potential Shaping (Ng et al., 1999)</span>
          <p>
            <code>r_t = gamma * Phi(s') - Phi(s) - 0.01</code> where{" "}
            <code>Phi(s) = max_pass_rate</code> (prevents repeated <code>pytest</code> farming) +{" "}
            <code>+1/-1</code> terminal outcome · <code>loss_mask=1</code> assistant / <code>0</code> env
          </p>
        </div>
      </div>

      {viewMode === "jsonl" && (
        <div className="artifactBlock">
          <h4>NDJSON Stream</h4>
          <pre className="terminalPre">{pbrsJsonl}</pre>
        </div>
      )}

      {viewMode === "grpo" && (
        <div className="rolloutTableWrap">
          <table className="rolloutTable">
            <thead>
              <tr>
                <th>Trace ID</th>
                <th>Model / Scaffold</th>
                <th>Group Size</th>
                <th>Episode Return</th>
                <th>GRPO Advantage</th>
                <th>verl Segment Loss Masks (1=Policy, 0=Env)</th>
              </tr>
            </thead>
            <tbody>
              {grpoRecords.map((rec) => (
                <tr key={rec.trace_id}>
                  <td className="monoText">{rec.trace_id}</td>
                  <td>
                    {rec.model} · <span className="mutedSmall">{rec.scaffold}</span>
                  </td>
                  <td className="monoText">G={rec.group_size}</td>
                  <td className="monoText">
                    {rec.episode_return >= 0 ? `+${rec.episode_return.toFixed(3)}` : rec.episode_return.toFixed(3)}
                  </td>
                  <td>
                    <span
                      className={`rewardBadge ${
                        rec.grpo_advantage > 0
                          ? "rewardPos"
                          : rec.grpo_advantage < 0
                            ? "rewardNeg"
                            : "rewardZero"
                      }`}
                    >
                      {rec.grpo_advantage >= 0 ? `+${rec.grpo_advantage.toFixed(4)}` : rec.grpo_advantage.toFixed(4)}
                    </span>
                  </td>
                  <td className="monoText">
                    [{rec.segment_loss_masks.join(", ")}] ({rec.assistant_segments} policy / {rec.masked_env_segments} masked)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {viewMode === "pbrs" && (
        <div className="rolloutTableWrap">
          <table className="rolloutTable">
            <thead>
              <tr>
                <th>Step</th>
                <th>Action Type</th>
                <th>Potential Phi(s) -&gt; Phi(s&apos;)</th>
                <th>Loss Mask</th>
                <th>Redacted Reasoning Summary</th>
                <th>Reward</th>
              </tr>
            </thead>
            <tbody>
              {dataset.transitions.map((tr) => {
                const rewardClass =
                  tr.reward > 0 ? "rewardPos" : tr.reward < 0 ? "rewardNeg" : "rewardZero";
                const maskVal = tr.loss_mask ?? 1;
                return (
                  <tr key={tr.step_id}>
                    <td className="monoText">#{tr.step_id}</td>
                    <td>
                      <span className={`stepTypeBadge type-${tr.action_type}`}>
                        {tr.action_type}
                      </span>
                    </td>
                    <td className="monoText">
                      {(tr.potential_before ?? 0).toFixed(2)} -&gt; {(tr.potential_after ?? 0).toFixed(2)}
                    </td>
                    <td>
                      <span className="codePill">mask={maskVal}</span>
                    </td>
                    <td>{String(tr.metadata.reasoning_summary ?? "—")}</td>
                    <td>
                      <span className={`rewardBadge ${rewardClass}`}>
                        {tr.reward > 0 ? `+${tr.reward}` : tr.reward}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
