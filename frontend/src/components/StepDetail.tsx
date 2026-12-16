import type { AgentStep } from "../types";
import { ArtifactViewer } from "./ArtifactViewer";

interface Props {
  step: AgentStep | null;
}

function JsonBlock({ label, value }: { label: string; value: unknown }) {
  if (value === null || value === undefined) {
    return null;
  }
  return (
    <div className="jsonBlock">
      <h4>{label}</h4>
      <pre>{JSON.stringify(value, null, 2)}</pre>
    </div>
  );
}

export function StepDetail({ step }: Props) {
  if (!step) {
    return (
      <section className="panel detailPanel">
        <p className="muted">Select an execution step from the timeline to inspect artifacts, diffs, and I/O.</p>
      </section>
    );
  }

  const inTok = step.input_tokens ?? 0;
  const outTok = step.output_tokens ?? 0;
  const totalTok = inTok + outTok;

  return (
    <section className="panel detailPanel">
      <div className="sectionHeader">
        <div>
          <p className="eyebrow">Step Inspector</p>
          <h2>
            Step #{step.step_id} · <span className="monoText">{step.step_type}</span>
          </h2>
        </div>
        <span className={`statusBadge ${step.status === "ok" ? "success" : "failed"}`}>
          {step.status.toUpperCase()}
        </span>
      </div>

      <div className="detailMeta">
        <span className="codePill">{step.latency_ms ?? 0} ms</span>
        {totalTok > 0 && (
          <span className="codePill">
            {totalTok} tokens ({inTok} in / {outTok} out)
          </span>
        )}
        <span className="mutedSmall">{new Date(step.timestamp).toLocaleString()}</span>
      </div>

      {step.error_message && (
        <div className="errorCallout">
          <strong>Runtime / Tool Error:</strong> {step.error_message}
        </div>
      )}

      <div className="reasoningBox">
        <div className="reasoningHeader">
          <h4>Redacted Reasoning Summary</h4>
          <span className="privacyHint">Safe telemetry · No raw CoT</span>
        </div>
        <p>{step.reasoning_summary ?? "No reasoning summary recorded for this step."}</p>
      </div>

      <ArtifactViewer step={step} />

      <div className="ioGrid">
        <JsonBlock label="Structured Action" value={step.action} />
        <JsonBlock label="Structured Observation" value={step.observation} />
      </div>
    </section>
  );
}
