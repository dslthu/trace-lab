import type { AgentStep } from "../types";

interface Props {
  step: AgentStep;
}

function pretty(value: unknown): string {
  return JSON.stringify(value, null, 2);
}

function UnifiedDiffViewer({ filePath, diff }: { filePath: string; diff: string }) {
  if (!diff.trim()) {
    return (
      <div className="artifactBlock">
        <div className="artifactHeader">
          <span className="fileBadge">{filePath}</span>
          <span className="mutedSmall">Empty diff</span>
        </div>
        <p className="muted">No diff hunks were produced for this edit step.</p>
      </div>
    );
  }

  const lines = diff.replace(/\n$/, "").split("\n");
  let additions = 0;
  let deletions = 0;
  for (const line of lines) {
    if (line.startsWith("+") && !line.startsWith("+++")) additions += 1;
    if (line.startsWith("-") && !line.startsWith("---")) deletions += 1;
  }

  return (
    <div className="artifactBlock">
      <div className="artifactHeader">
        <span className="fileBadge">{filePath}</span>
        <div className="diffStats">
          <span className="diffStatAdd">+{additions}</span>
          <span className="diffStatDel">-{deletions}</span>
        </div>
      </div>
      <div className="diffContainer" role="region" aria-label="Unified code diff">
        {lines.map((line, index) => {
          let lineClass = "diffLine";
          if (line.startsWith("+++") || line.startsWith("---")) {
            lineClass += " diffFileHeader";
          } else if (line.startsWith("@@")) {
            lineClass += " diffHunkHeader";
          } else if (line.startsWith("+")) {
            lineClass += " diffAdded";
          } else if (line.startsWith("-")) {
            lineClass += " diffRemoved";
          }
          return (
            <div className={lineClass} key={index}>
              <span className="diffLineNo">{index + 1}</span>
              <span className="diffLineText">{line || " "}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function CodePreview({ filePath, content }: { filePath: string; content: string }) {
  const lines = content.replace(/\n$/, "").split("\n");
  return (
    <div className="artifactBlock">
      <div className="artifactHeader">
        <span className="fileBadge">{filePath}</span>
        <span className="mutedSmall">{lines.length} lines</span>
      </div>
      <div className="codeContainer">
        {lines.map((line, idx) => (
          <div className="codeLine" key={idx}>
            <span className="codeLineNo">{idx + 1}</span>
            <span className="codeLineText">{line || " "}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ArtifactViewer({ step }: Props) {
  const artifacts = step.artifacts ?? {};
  const observation = step.observation ?? {};

  if (step.step_type === "file_read") {
    return (
      <CodePreview
        filePath={String(artifacts.file_path ?? step.action?.file_path ?? "file")}
        content={String(artifacts.content_preview ?? "")}
      />
    );
  }

  if (step.step_type === "file_edit") {
    return (
      <UnifiedDiffViewer
        filePath={String(artifacts.file_path ?? step.action?.file_path ?? "diff")}
        diff={String(artifacts.diff ?? "")}
      />
    );
  }

  if (step.step_type === "test_run") {
    const passed = observation.passed === true;
    const returnCode = observation.returncode ?? "timeout";
    const passedCount = observation.passed_tests;
    const totalCount = observation.total_tests;
    const stdout = String(artifacts.stdout ?? "");
    const stderr = String(artifacts.stderr ?? "");

    return (
      <div className="artifactBlock">
        <div className="artifactHeader">
          <div className="testMeta">
            <span className={`statusBadge ${passed ? "success" : "failed"}`}>
              {passed ? "TESTS PASSED" : "TESTS FAILED"}
            </span>
            <span className="codePill">exit: {String(returnCode)}</span>
            {typeof passedCount === "number" && typeof totalCount === "number" && (
              <span className="codePill">
                {passedCount}/{totalCount} passed
              </span>
            )}
          </div>
          {Boolean(observation.command) && (
            <span className="mutedSmall monoText">{String(observation.command)}</span>
          )}
        </div>
        <div className="terminalSection">
          <h4>stdout</h4>
          <pre className="terminalPre">{stdout || "(empty stdout)"}</pre>
        </div>
        {stderr.trim().length > 0 && (
          <div className="terminalSection">
            <h4>stderr</h4>
            <pre className="terminalPre stderrPre">{stderr}</pre>
          </div>
        )}
      </div>
    );
  }

  if (Object.keys(artifacts).length === 0) {
    return null;
  }

  return (
    <div className="artifactBlock">
      <h4>Step Artifacts</h4>
      <pre>{pretty(artifacts)}</pre>
    </div>
  );
}
