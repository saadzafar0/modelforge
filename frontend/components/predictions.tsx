"use client";

import { Zap } from "lucide-react";
import { useState } from "react";
import type { FormEvent } from "react";
import { csvRequest, errorMessage, jsonRequest, request } from "@/lib/api";
import type { Model, PredictionResult } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { FilePicker, Notice, percent } from "./ui";

export function Predictions() {
  const active = useResource<Model>("/models/active", 5000, 503);
  return (
    <section className="panel">
      <div className="panel-heading">
        <span className="panel-icon"><Zap size={19} /></span>
        <div><h2>Score with the active model</h2>{active.data?.uri && <p className="mono">{active.data.uri}</p>}</div>
      </div>
      <Notice>{active.error}</Notice>
      {active.data?.id ? <PredictionForm key={active.data.id} model={active.data} /> :
        <p className="empty">{active.loading ? "Loading the active model…" : "Activate a verified model to make predictions."}</p>}
    </section>
  );
}

function PredictionForm({ model }: { model: Model }) {
  const [mode, setMode] = useState<"single" | "csv">("single");
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<PredictionResult>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  function changeMode(next: "single" | "csv") {
    setMode(next);
    setResult(undefined);
    setError("");
  }

  async function predict(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || (mode === "csv" && !file)) return;
    const entries = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      if (mode === "csv" && file) {
        setResult(await request<PredictionResult>("/predict/csv", csvRequest(file)));
      } else {
        const row = Object.fromEntries(model.schema.features.map((field, index) => {
          const raw = entries.get(String(index));
          const text = typeof raw === "string" ? raw.trim() : "";
          return [field.name, text ? (field.type === "number" ? Number(text) : text) : null];
        }));
        setResult(await request<PredictionResult>("/predict", jsonRequest({ rows: [row] })));
      }
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="form-flow">
      <div className="segmented" aria-label="Prediction input">
        <button type="button" aria-pressed={mode === "single"} disabled={busy} onClick={() => changeMode("single")}>Single row</button>
        <button type="button" aria-pressed={mode === "csv"} disabled={busy} onClick={() => changeMode("csv")}>CSV batch</button>
      </div>
      <form className="form-flow" onSubmit={predict}>
        {mode === "single" ? <>
          <div className="input-grid prediction-grid">
            {model.schema.features.map((field, index) => (
              <label key={field.name}>{field.name}
                <input name={String(index)} type={field.type === "number" ? "number" : "text"}
                  step={field.type === "number" ? "any" : undefined} placeholder={field.type === "number" ? "Enter a value" : "Enter text"} />
              </label>
            ))}
          </div>
          <p className="muted fine">Leave a value blank to use the model’s fitted preprocessing.</p>
        </> : <>
          <FilePicker label="Prediction CSV" file={file} onFile={setFile} />
          <p className="muted fine">Use the active model’s feature headers and up to 1,000 rows.</p>
        </>}
        <Notice>{error}</Notice>
        <button className="primary" disabled={busy || (mode === "csv" && !file)}>{busy ? "Scoring…" : mode === "csv" ? "Predict CSV rows" : "Predict"}</button>
      </form>
      {result && <PredictionOutput result={result} single={mode === "single"} />}
    </div>
  );
}

function PredictionOutput({ result, single }: { result: PredictionResult; single: boolean }) {
  const first = result.predictions[0];
  if (!first) return null;
  const classes = Object.keys(first.probabilities);

  if (single) return (
    <section className="inner-panel" aria-live="polite">
      <h3>Prediction <span className="outcome">{first.label}</span></h3>
      {classes.map((label) => (
        <div key={label} className="probability">
          <span>{label}</span><progress max={1} value={first.probabilities[label]} aria-label={`${label} probability`} />
          <strong>{percent(first.probabilities[label])}</strong>
        </div>
      ))}
    </section>
  );

  return (
    <section className="inner-panel" aria-live="polite">
      <h3>Predictions <span className="muted">{result.predictions.length} {result.predictions.length === 1 ? "row" : "rows"}</span></h3>
      <div className="table-scroll prediction-table">
        <table>
          <thead><tr><th>Row</th><th>Prediction</th>{classes.map((label) => <th key={label}>{label}</th>)}</tr></thead>
          <tbody>{result.predictions.map((entry, index) => (
            <tr key={index}><th scope="row">{index + 1}</th><td><strong>{entry.label}</strong></td>
              {classes.map((label) => <td key={label}>{percent(entry.probabilities[label])}</td>)}</tr>
          ))}</tbody>
        </table>
      </div>
    </section>
  );
}
