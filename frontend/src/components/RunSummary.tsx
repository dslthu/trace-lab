import type { AgentTrace, FailureTagDescription } from "../types";

interface Props {
  trace: AgentTrace;
  failureCatalog: Record<string, FailureTagDescription>;
}

export function RunSummary({ trace, failureCatalog }: Props) {
  const metrics = trace.metrics;
  const passRatePct =
    metrics?.pass_rate !== null && metrics?.pass_rate !== undefined
      ? `${Math.round(metrics.pass_rate * 100)}%`
      : "n/a";

  return (
    <section className="panel">
      <div className="sectionHeader">
        <div>
          <p className="eyebrow">Task Specification &amp; Runtime</p>
          <h2>{trace.task.task_id}</h2>
        </div>
        <div className="badgeRow">
          <span className="neutralBadge">Pass Rate: {passRatePct}</span>
          <span className={`statusBadge ${metrics?.success ? "success" : "failed"}`}>
            {metrics?.success ? "VERIFIED PASS" : "FAILED / UNVERIFIED"}
          </span>
        </div>
      </div>

      <div className="promptBanner">
        <span className="promptLabel">Prompt</span>
        <p>{trace.task.prompt}</p>
      </div>

      <dl className="summaryGrid">
        <div>
          <dt>Trace ID</dt>
          <dd className="monoText">{trace.trace_id}</dd>
        </div>
        <div>
          <dt>Repository / Dataset</dt>
          <dd>
            {trace.task.repo_name} <span className="mutedInline">({trace.task.dataset})</span>
          </dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd className="monoText">{trace.runtime.model}</dd>
        </div>
        <div>
          <dt>Scaffold</dt>
          <dd className="monoText">{trace.runtime.scaffold}</dd>
        </div>
        <div>
          <dt>Commit / Agent Ver.</dt>
          <dd className="monoText">
            {trace.runtime.git_commit ?? "n/a"} · v{trace.runtime.agent_version}
          </dd>
        </div>
        <div>
          <dt>Schema Version</dt>
          <dd className="monoText">v{trace.schema_version}</dd>
        </div>
      </dl>

      <div className="taxonomySection">
        <h3>Failure-Mode Taxonomy Diagnosis</h3>
        <FailureTags tags={metrics?.failure_tags ?? []} catalog={failureCatalog} />
      </div>

      {trace.final_output && (
        <div className="finalOutputBox">
          <span className="promptLabel">Final Agent Output</span>
          <p className="finalOutput">{trace.final_output}</p>
        </div>
      )}
    </section>
  );
}

export function FailureTags({
  tags,
  catalog,
}: {
  tags: string[];
  catalog: Record<string, FailureTagDescription>;
}) {
  if (tags.length === 0) {
    return (
      <div className="cleanDiagnosis">
        <span className="cleanDot" />
        <span>Zero trajectory failure modes detected across retrieval, planning, edit, and verification gates.</span>
      </div>
    );
  }

  return (
    <div className="tagList">
      {tags.map((tag) => {
        const meta = catalog[tag];
        const severity = meta?.severity ?? "medium";
        const category = meta?.category ?? "general";
        return (
          <div className={`tagCard severity-${severity}`} key={tag}>
            <div className="tagCardTop">
              <span className="tag">{tag}</span>
              <span className="categoryChip">{category}</span>
              <span className={`severityChip sev-${severity}`}>{severity}</span>
            </div>
            <span className="tagDescription">{meta?.description ?? "Trajectory anomaly flagged by evaluator."}</span>
          </div>
        );
      })}
    </div>
  );
}
