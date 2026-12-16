import { useState, type ChangeEvent } from "react";
import type { AdapterInfo, SampleImportPayload } from "../types";

interface Props {
  isOpen: boolean;
  adapters: AdapterInfo[];
  samples: SampleImportPayload[];
  onClose: () => void;
  onIngest: (format: string, payload: string) => Promise<void>;
}

export function IngestModal({ isOpen, adapters, samples, onClose, onIngest }: Props) {
  const [format, setFormat] = useState("auto");
  const [payload, setPayload] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  if (!isOpen) return null;

  function handleLoadSample(sample: SampleImportPayload) {
    setFormat(sample.format);
    setPayload(sample.content);
    setLocalError(null);
  }

  function handleFileUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setPayload(reader.result);
        setLocalError(null);
      }
    };
    reader.readAsText(file);
  }

  async function handleSubmit() {
    if (!payload.trim()) {
      setLocalError("Paste a JSON / JSONL trajectory or select a sample file first.");
      return;
    }
    setSubmitting(true);
    setLocalError(null);
    try {
      await onIngest(format, payload);
      setPayload("");
      onClose();
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Failed to ingest trajectory");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="modalBackdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modalCard" onClick={(e) => e.stopPropagation()}>
        <div className="sectionHeader">
          <div>
            <p className="eyebrow">Multi-Scaffold Adapter Pipeline</p>
            <h2>Import External Agent Trajectory</h2>
          </div>
          <button className="ghostButton" type="button" onClick={onClose}>
            Close
          </button>
        </div>

        <p className="mutedSmall">
          Normalize OpenHands event streams, OpenAI-compatible tool-call logs, or canonical AgentTrace JSON into TraceLab for evaluation and regression diffing.
        </p>

        <div className="modalControlsRow">
          <label className="fieldLabel">
            Adapter Format
            <select value={format} onChange={(e) => setFormat(e.target.value)}>
              {adapters.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.id} — {a.description.slice(0, 62)}
                </option>
              ))}
            </select>
          </label>

          <label className="fileUploadLabel">
            Upload .json / .jsonl
            <input type="file" accept=".json,.jsonl,.txt" onChange={handleFileUpload} />
          </label>
        </div>

        {samples.length > 0 && (
          <div className="sampleBar">
            <span className="mutedSmall">Quick-load fixture:</span>
            {samples.map((sample) => (
              <button
                className="ghostChip"
                key={sample.name}
                type="button"
                onClick={() => handleLoadSample(sample)}
              >
                {sample.name} ({sample.format})
              </button>
            ))}
          </div>
        )}

        {localError && <div className="errorBanner">{localError}</div>}

        <textarea
          className="ingestTextarea"
          placeholder='Paste OpenHands JSONL events, OpenAI {"messages": [...]} tool logs, or Canonical AgentTrace JSON...'
          rows={13}
          value={payload}
          onChange={(e) => setPayload(e.target.value)}
        />

        <div className="modalFooter">
          <button className="ghostButton" type="button" onClick={onClose} disabled={submitting}>
            Cancel
          </button>
          <button
            className="primaryButtonInline"
            type="button"
            onClick={handleSubmit}
            disabled={submitting}
          >
            {submitting ? "Normalizing & Evaluating..." : "Ingest & Evaluate Trace"}
          </button>
        </div>
      </div>
    </div>
  );
}
