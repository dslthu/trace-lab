import { useEffect, useMemo, useState } from "react";
import {
  IS_STATIC_DEMO,
  getAdaptersCatalog,
  getFailureTags,
  getRun,
  getVersion,
  ingestTrace,
  listRuns,
  listScenarios,
  runSimulation,
} from "./api";
import { IngestModal } from "./components/IngestModal";
import { MetricsPanel } from "./components/MetricsPanel";
import { RolloutPanel } from "./components/RolloutPanel";
import { RunComparison } from "./components/RunComparison";
import { RunSummary } from "./components/RunSummary";
import { StepDetail } from "./components/StepDetail";
import { StepTimeline } from "./components/StepTimeline";
import type {
  AdapterInfo,
  AgentStep,
  AgentTrace,
  FailureTagDescription,
  RunSummary as RunSummaryType,
  SampleImportPayload,
  ScenarioSpec,
  VersionInfo,
} from "./types";

type ActiveTab = "trajectory" | "comparison" | "rollout";
type StatusFilter = "all" | "passed" | "failed";

function shortId(traceId: string): string {
  return traceId.startsWith("trace_") ? traceId.slice(6) : traceId;
}

function pickInitialStep(trace: AgentTrace): AgentStep | null {
  return (
    trace.steps.find((s) => s.step_type === "file_edit") ??
    trace.steps[0] ??
    null
  );
}

export default function App() {
  const [runs, setRuns] = useState<RunSummaryType[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [comparisonRunId, setComparisonRunId] = useState<string | null>(null);
  const [selectedTrace, setSelectedTrace] = useState<AgentTrace | null>(null);
  const [comparisonTrace, setComparisonTrace] = useState<AgentTrace | null>(null);
  const [selectedStep, setSelectedStep] = useState<AgentStep | null>(null);

  const [failureCatalog, setFailureCatalog] = useState<Record<string, FailureTagDescription>>({});
  const [scenarios, setScenarios] = useState<ScenarioSpec[]>([]);
  const [selectedScenario, setSelectedScenario] = useState("passing_fix");
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [importSamples, setImportSamples] = useState<SampleImportPayload[]>([]);
  const [versionInfo, setVersionInfo] = useState<VersionInfo | null>(null);

  const [activeTab, setActiveTab] = useState<ActiveTab>("trajectory");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [ingestOpen, setIngestOpen] = useState(false);

  const [loading, setLoading] = useState(false);
  const [simulating, setSimulating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function refreshRuns(preferredPrimaryId?: string) {
    const nextRuns = await listRuns();
    setRuns(nextRuns);
    const primaryId = preferredPrimaryId ?? selectedRunId ?? nextRuns[0]?.trace_id ?? null;
    if (primaryId && primaryId !== selectedRunId) {
      setSelectedRunId(primaryId);
    }
    if (!comparisonRunId && primaryId && nextRuns.length > 1) {
      const primarySummary = nextRuns.find((r) => r.trace_id === primaryId);
      const sameTaskFailed = nextRuns.find(
        (r) =>
          r.trace_id !== primaryId &&
          r.task_id === primarySummary?.task_id &&
          r.success === false
      );
      const sameTaskOther = nextRuns.find(
        (r) => r.trace_id !== primaryId && r.task_id === primarySummary?.task_id
      );
      const fallback = nextRuns.find((r) => r.trace_id !== primaryId);
      setComparisonRunId((sameTaskFailed ?? sameTaskOther ?? fallback)?.trace_id ?? null);
    }
  }

  useEffect(() => {
    setLoading(true);
    Promise.all([
      refreshRuns(),
      getFailureTags(),
      listScenarios(),
      getAdaptersCatalog(),
      getVersion(),
    ])
      .then(([, tags, scenarioList, adapterCatalog, ver]) => {
        setFailureCatalog(Object.fromEntries(tags.map((item) => [item.tag, item])));
        setScenarios(scenarioList);
        if (scenarioList.length > 0) {
          setSelectedScenario(scenarioList[0].id);
        }
        setAdapters(adapterCatalog.adapters);
        setImportSamples(adapterCatalog.samples);
        setVersionInfo(ver);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!selectedRunId) {
      setSelectedTrace(null);
      setSelectedStep(null);
      return;
    }
    setLoading(true);
    getRun(selectedRunId)
      .then((trace) => {
        setSelectedTrace(trace);
        setSelectedStep(pickInitialStep(trace));
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [selectedRunId]);

  useEffect(() => {
    if (!comparisonRunId) {
      setComparisonTrace(null);
      return;
    }
    getRun(comparisonRunId)
      .then(setComparisonTrace)
      .catch((err: Error) => setError(err.message));
  }, [comparisonRunId]);

  async function handleRunScenario() {
    setSimulating(true);
    setError(null);
    try {
      const previousPrimary = selectedRunId;
      const trace = await runSimulation(selectedScenario);
      await refreshRuns(trace.trace_id);
      setSelectedRunId(trace.trace_id);
      setSelectedTrace(trace);
      setSelectedStep(pickInitialStep(trace));
      if (previousPrimary && previousPrimary !== trace.trace_id) {
        setComparisonRunId(previousPrimary);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Simulation failed");
    } finally {
      setSimulating(false);
    }
  }

  async function handleIngestTrace(format: string, payload: string) {
    setError(null);
    const trace = await ingestTrace(format, payload);
    await refreshRuns(trace.trace_id);
    setSelectedRunId(trace.trace_id);
    setSelectedTrace(trace);
    setSelectedStep(pickInitialStep(trace));
    setActiveTab("trajectory");
  }

  function handleSwapComparison() {
    if (!selectedRunId || !comparisonRunId) return;
    const prevPrimary = selectedRunId;
    setSelectedRunId(comparisonRunId);
    setComparisonRunId(prevPrimary);
  }

  const activeScenarioSpec = useMemo(
    () => scenarios.find((s) => s.id === selectedScenario),
    [scenarios, selectedScenario]
  );

  const filteredRuns = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return runs.filter((run) => {
      if (statusFilter === "passed" && run.success !== true) return false;
      if (statusFilter === "failed" && run.success !== false) return false;
      if (!q) return true;
      const haystack = [
        run.trace_id,
        run.task_id,
        run.repo_name,
        run.model,
        run.scaffold,
        ...run.failure_tags,
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [runs, statusFilter, searchQuery]);

  const selectedRun = useMemo(
    () => runs.find((run) => run.trace_id === selectedRunId),
    [runs, selectedRunId]
  );

  const passedCount = useMemo(() => runs.filter((r) => r.success === true).length, [runs]);
  const failedCount = useMemo(() => runs.filter((r) => r.success === false).length, [runs]);

  return (
    <div className="appShell">
      <aside className="sidebar">
        <div className="brandBlock">
          <div className="brandTitleRow">
            <h1>TraceLab</h1>
            <div className="badgeRow">
              {IS_STATIC_DEMO && <span className="demoModePill">Live Demo</span>}
              {versionInfo && (
                <span className="versionPill">v{versionInfo.app_version}</span>
              )}
            </div>
          </div>
          <p>Agent Trajectory Observability, Failure-Mode Eval &amp; Regression Platform</p>
        </div>

        <div className="controlCard">
          <label className="fieldLabel">
            Sandbox Evaluation Scenario
            <select
              value={selectedScenario}
              onChange={(e) => setSelectedScenario(e.target.value)}
              disabled={simulating}
            >
              {scenarios.map((sc) => (
                <option key={sc.id} value={sc.id}>
                  {sc.title}
                </option>
              ))}
            </select>
          </label>
          {activeScenarioSpec && (
            <p className="scenarioHint">{activeScenarioSpec.description}</p>
          )}
          <div className="actionButtonsStack">
            <button
              className="primaryButton"
              type="button"
              onClick={handleRunScenario}
              disabled={simulating}
            >
              {simulating ? "Executing in Sandbox..." : "Run Sandbox Scenario"}
            </button>
            <button
              className="secondaryButton"
              type="button"
              onClick={() => setIngestOpen(true)}
            >
              Import Trace (JSON / JSONL)
            </button>
          </div>
        </div>

        {error && <div className="errorBanner">{error}</div>}

        <div className="explorerControls">
          <div className="runListHeader">
            <span>Recorded Trajectories</span>
            <span>{filteredRuns.length} / {runs.length}</span>
          </div>
          <div className="statusTabs">
            <button
              type="button"
              className={statusFilter === "all" ? "active" : ""}
              onClick={() => setStatusFilter("all")}
            >
              All ({runs.length})
            </button>
            <button
              type="button"
              className={statusFilter === "passed" ? "active" : ""}
              onClick={() => setStatusFilter("passed")}
            >
              Pass ({passedCount})
            </button>
            <button
              type="button"
              className={statusFilter === "failed" ? "active" : ""}
              onClick={() => setStatusFilter("failed")}
            >
              Fail ({failedCount})
            </button>
          </div>
          <input
            className="searchInput"
            type="search"
            placeholder="Filter by task, model, scaffold, or tag..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>

        <div className="runList">
          {filteredRuns.length === 0 && (
            <p className="emptyState">No matching traces found.</p>
          )}
          {filteredRuns.map((run) => {
            const isPrimary = run.trace_id === selectedRunId;
            const isBaseline = run.trace_id === comparisonRunId;
            return (
              <div
                className={`runItem ${isPrimary ? "selected" : ""} ${isBaseline ? "baseline" : ""}`}
                key={run.trace_id}
              >
                <button
                  className="runMainButton"
                  type="button"
                  onClick={() => setSelectedRunId(run.trace_id)}
                >
                  <div className="runCardTop">
                    <strong className="monoText">{shortId(run.trace_id)}</strong>
                    <span className={`miniOutcome ${run.success ? "pass" : "fail"}`}>
                      {run.success ? "PASS" : "FAIL"}
                    </span>
                  </div>
                  <span className="runModelLine">
                    {run.model} · {run.scaffold}
                  </span>
                  <span className="runRepoLine">
                    {run.repo_name} / {run.task_id}
                  </span>
                  <div className="runStatsLine">
                    <span>{(run.total_tokens ?? 0).toLocaleString()} tok</span>
                    <span>{(run.total_latency_ms ?? 0).toLocaleString()} ms</span>
                    <span>{run.step_count} steps</span>
                  </div>
                  {run.failure_tags.length > 0 && (
                    <div className="runMiniTags">
                      {run.failure_tags.slice(0, 2).map((t) => (
                        <span key={t}>{t}</span>
                      ))}
                      {run.failure_tags.length > 2 && (
                        <span>+{run.failure_tags.length - 2}</span>
                      )}
                    </div>
                  )}
                </button>
                <button
                  className={`compareButton ${isBaseline ? "activeBaseline" : ""}`}
                  type="button"
                  title="Set as Regression Baseline"
                  onClick={() => {
                    setComparisonRunId(run.trace_id);
                    setActiveTab("comparison");
                  }}
                >
                  {isBaseline ? "Base" : "Diff"}
                </button>
              </div>
            );
          })}
        </div>
      </aside>

      <main className="mainArea">
        <header className="topBar">
          <div className="primaryHeaderInfo">
            <p className="eyebrow">Active Candidate Run</p>
            <div className="titleWithMeta">
              <h2 className="monoText">
                {selectedRun ? shortId(selectedRun.trace_id) : "No trace selected"}
              </h2>
              {selectedRun && (
                <span className="headerSubMeta">
                  {selectedRun.model} · {selectedRun.scaffold} · {selectedRun.repo_name}
                </span>
              )}
            </div>
          </div>

          <div className="topBarControls">
            <div className="workspaceTabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "trajectory"}
                className={activeTab === "trajectory" ? "active" : ""}
                onClick={() => setActiveTab("trajectory")}
              >
                Trajectory &amp; Diff Inspector
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "comparison"}
                className={activeTab === "comparison" ? "active" : ""}
                onClick={() => setActiveTab("comparison")}
              >
                Regression Compare
                {comparisonRunId && <span className="tabDot" />}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "rollout"}
                className={activeTab === "rollout" ? "active" : ""}
                onClick={() => setActiveTab("rollout")}
              >
                RL Rollout Export
              </button>
            </div>

            <label className="comparisonSelect">
              <span>Baseline</span>
              <select
                value={comparisonRunId ?? ""}
                onChange={(event) => setComparisonRunId(event.target.value || null)}
              >
                <option value="">None</option>
                {runs.map((run) => (
                  <option key={run.trace_id} value={run.trace_id}>
                    {shortId(run.trace_id)} ({run.model} · {run.success ? "PASS" : "FAIL"})
                  </option>
                ))}
              </select>
            </label>
          </div>
        </header>

        {!selectedTrace && !loading && (
          <section className="panel">
            Run a sandbox scenario or import an agent trajectory to begin inspection.
          </section>
        )}

        {selectedTrace && activeTab === "trajectory" && (
          <div className="contentGrid">
            <div className="leftColumn">
              <RunSummary trace={selectedTrace} failureCatalog={failureCatalog} />
              <MetricsPanel metrics={selectedTrace.metrics} steps={selectedTrace.steps} />
              <StepTimeline
                steps={selectedTrace.steps}
                selectedStepId={selectedStep?.step_id ?? null}
                onSelect={setSelectedStep}
              />
            </div>
            <StepDetail step={selectedStep} />
          </div>
        )}

        {selectedTrace && activeTab === "comparison" && (
          <RunComparison
            primary={selectedTrace}
            comparison={comparisonTrace}
            failureCatalog={failureCatalog}
            onSwap={handleSwapComparison}
          />
        )}

        {selectedTrace && activeTab === "rollout" && (
          <RolloutPanel
            traceId={selectedTrace.trace_id}
            taskId={selectedTrace.task.task_id}
          />
        )}
      </main>

      <IngestModal
        isOpen={ingestOpen}
        adapters={adapters}
        samples={importSamples}
        onClose={() => setIngestOpen(false)}
        onIngest={handleIngestTrace}
      />
    </div>
  );
}
