import { useMemo, useState } from "react";
import type { AgentStep, StepType } from "../types";

interface Props {
  steps: AgentStep[];
  selectedStepId: number | null;
  onSelect: (step: AgentStep) => void;
}

function stepLabel(step: AgentStep): string {
  if (step.step_type === "file_read" || step.step_type === "file_edit") {
    const filePath = step.artifacts?.file_path ?? step.action?.file_path;
    return typeof filePath === "string" ? filePath : step.step_type;
  }
  if (step.step_type === "test_run") {
    if (step.status === "timeout") return "test execution timed out";
    return step.observation?.passed === true ? "pytest suite passed" : "pytest suite failed";
  }
  if (step.step_type === "tool_call") {
    const tool = step.action?.tool ?? step.action?.command;
    if (typeof tool === "string") return tool;
  }
  return step.reasoning_summary?.slice(0, 78) ?? step.step_type;
}

export function StepTimeline({ steps, selectedStepId, onSelect }: Props) {
  const [typeFilter, setTypeFilter] = useState<StepType | "all">("all");

  const presentTypes = useMemo(() => {
    const counts = new Map<StepType, number>();
    for (const s of steps) {
      counts.set(s.step_type, (counts.get(s.step_type) ?? 0) + 1);
    }
    return Array.from(counts.entries());
  }, [steps]);

  const filteredSteps = useMemo(
    () => (typeFilter === "all" ? steps : steps.filter((s) => s.step_type === typeFilter)),
    [steps, typeFilter]
  );

  const maxLatency = useMemo(
    () => Math.max(...steps.map((s) => s.latency_ms ?? 0), 1),
    [steps]
  );

  const firstEdit = steps.find((s) => s.step_type === "file_edit");
  const firstAnomaly = steps.find(
    (s) =>
      s.status !== "ok" ||
      (s.step_type === "test_run" && s.observation?.passed === false)
  );

  return (
    <section className="panel timelinePanel">
      <div className="sectionHeader">
        <h2>Execution Timeline</h2>
        <div className="quickJumpRow">
          {firstEdit && (
            <button
              className="ghostChip"
              type="button"
              onClick={() => {
                setTypeFilter("all");
                onSelect(firstEdit);
              }}
            >
              Jump to Diff (#{firstEdit.step_id})
            </button>
          )}
          {firstAnomaly && (
            <button
              className="ghostChip alertChip"
              type="button"
              onClick={() => {
                setTypeFilter("all");
                onSelect(firstAnomaly);
              }}
            >
              Jump to Failure (#{firstAnomaly.step_id})
            </button>
          )}
        </div>
      </div>

      <div className="filterChips">
        <button
          type="button"
          className={`filterChip ${typeFilter === "all" ? "active" : ""}`}
          onClick={() => setTypeFilter("all")}
        >
          All ({steps.length})
        </button>
        {presentTypes.map(([type, count]) => (
          <button
            key={type}
            type="button"
            className={`filterChip ${typeFilter === type ? "active" : ""}`}
            onClick={() => setTypeFilter(type)}
          >
            {type} ({count})
          </button>
        ))}
      </div>

      <div className="timeline">
        {filteredSteps.map((step) => {
          const tokens = (step.input_tokens ?? 0) + (step.output_tokens ?? 0);
          const latency = step.latency_ms ?? 0;
          const barPct = Math.max(Math.round((latency / maxLatency) * 100), 4);
          const isFailedTest = step.step_type === "test_run" && step.observation?.passed === false;
          const dotStatus = isFailedTest && step.status === "ok" ? "warn" : step.status;

          return (
            <button
              className={`timelineItem ${selectedStepId === step.step_id ? "active" : ""}`}
              key={step.step_id}
              onClick={() => onSelect(step)}
              type="button"
            >
              <span className="stepNumber">#{step.step_id}</span>
              <span className={`stepTypeBadge type-${step.step_type}`}>{step.step_type}</span>
              <span className={`statusDot ${dotStatus}`} />
              <span className="stepLabel">{stepLabel(step)}</span>
              <span className="stepMetaRight">
                {tokens > 0 && <span className="tokenPill">{tokens} tok</span>}
                <span className="stepLatency">
                  <i className="miniLatencyBar" style={{ width: `${barPct}%` }} />
                  {latency}ms
                </span>
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
