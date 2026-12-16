import { useEffect, useState } from "react";
import { getRollout, getRolloutJsonlUrl } from "../api";
import type { RolloutDataset } from "../types";

interface Props {
  traceId: string;
}

export function RolloutPanel({ traceId }: Props) {
  const [dataset, setDataset] = useState<RolloutDataset | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showRawJsonl, setShowRawJsonl] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    getRollout(traceId)
      .then((res) => {
        if (!cancelled) setDataset(res);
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
  }, [traceId]);

  if (loading) {
    return <section className="panel">Building RL rollout transitions...</section>;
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

  const jsonlPreview = dataset.transitions.map((t) => JSON.stringify(t)).join("\n");

  return (
    <section className="panel">
      <div className="sectionHeader">
        <div>
          <p className="eyebrow">Post-Training &amp; Offline Policy Data Pipeline</p>
          <h2>RL Rollout Transition Builder</h2>
        </div>
        <div className="badgeRow">
          <button
            className="ghostButton"
            type="button"
            onClick={() => setShowRawJsonl((prev) => !prev)}
          >
            {showRawJsonl ? "View Transition Table" : "Preview NDJSON / JSONL"}
          </button>
          <a
            className="primaryButtonInline"
            href={getRolloutJsonlUrl(traceId)}
            download={`${traceId}_rollout.jsonl`}
          >
            Export Rollout (.jsonl)
          </a>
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
          <span>Cumulative Shaped Return</span>
          <strong className={dataset.total_reward >= 0 ? "successText" : "failedText"}>
            {dataset.total_reward >= 0 ? `+${dataset.total_reward}` : dataset.total_reward}
          </strong>
        </div>
        <div className="metric">
          <span>Transitions (S, A, O, R)</span>
          <strong>{dataset.transitions.length}</strong>
        </div>
        <div className="rewardLegendBox">
          <span>Reward Shaping Policy</span>
          <p>
            <code>+1.0 / -1.0</code> terminal outcome · <code>+0.3 / -0.3</code> pytest signal ·{" "}
            <code>-0.05</code> edit cost · <code>-0.5</code> runtime/tool timeout
          </p>
        </div>
      </div>

      {showRawJsonl ? (
        <div className="artifactBlock">
          <h4>JSONL Stream ({dataset.transitions.length} lines)</h4>
          <pre className="terminalPre">{jsonlPreview}</pre>
        </div>
      ) : (
        <div className="rolloutTableWrap">
          <table className="rolloutTable">
            <thead>
              <tr>
                <th>Step</th>
                <th>Action Type</th>
                <th>Redacted State &amp; Reasoning Summary</th>
                <th>Reward</th>
                <th>Done</th>
              </tr>
            </thead>
            <tbody>
              {dataset.transitions.map((tr) => {
                const rewardClass =
                  tr.reward > 0 ? "rewardPos" : tr.reward < 0 ? "rewardNeg" : "rewardZero";
                return (
                  <tr key={tr.step_id}>
                    <td className="monoText">#{tr.step_id}</td>
                    <td>
                      <span className={`stepTypeBadge type-${tr.action_type}`}>
                        {tr.action_type}
                      </span>
                    </td>
                    <td>
                      <div className="rolloutStateCell">
                        <span className="mutedSmall">{tr.state_summary}</span>
                        <span>
                          {String(tr.metadata.reasoning_summary ?? "—")}
                        </span>
                      </div>
                    </td>
                    <td>
                      <span className={`rewardBadge ${rewardClass}`}>
                        {tr.reward > 0 ? `+${tr.reward}` : tr.reward}
                      </span>
                    </td>
                    <td className="monoText">{tr.done ? "true" : "false"}</td>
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
