"use client";

import { Boxes, History, Layers3 } from "lucide-react";
import { useState } from "react";
import { errorMessage, request } from "@/lib/api";
import type { Job, Model } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { Notice, Status, integer, percent, value } from "./ui";

export function Models({ onActivation }: { onActivation: () => void }) {
  const catalog = useResource<Model[]>("/models", 5000);
  const jobs = useResource<Job[]>("/jobs", 5000);
  const active = useResource<Model>("/models/active", 5000, 503);
  const [run, setRun] = useState("");
  const [selected, setSelected] = useState("");
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const runs = [...new Set(catalog.data?.map((item) => item.job_id ?? "benchmark"))];
  const currentRun = runs.includes(run) ? run : runs[0];
  const candidates = catalog.data?.filter((item) => (item.job_id ?? "benchmark") === currentRun) ?? [];
  const model = candidates.find((item) => item.id === selected) ?? candidates[0];
  const recommended = jobs.data?.find((job) => job.id === currentRun)?.recommended_model;

  async function activate(path: string) {
    setWorking(true);
    setError("");
    setMessage("");
    try {
      const result = await request<Model>(path, { method: "POST" });
      setMessage(`${result.uri} is now serving predictions.`);
      active.reload();
      onActivation();
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setWorking(false);
    }
  }

  return (
    <div className="form-flow">
      <section className="panel active-panel">
        <span className="panel-icon"><Layers3 size={21} /></span>
        <div>
          <h2>Active model</h2>
          <p className="mono">{active.data?.uri ?? "No verified model is active"}</p>
        </div>
        {active.data?.id && <button className="secondary" disabled={working} onClick={() => activate("/models/rollback")}><History size={16} /> Restore previous version</button>}
      </section>
      <Notice>{error || catalog.error || active.error}</Notice>
      <Notice kind="success">{message}</Notice>
      <section className="panel">
        <div className="panel-heading">
          <span className="panel-icon"><Boxes size={20} /></span>
          <div><h2>Compare model candidates</h2><p>Review validation scores and held-out results before activation.</p></div>
        </div>
        {model ? (
          <div className="form-flow">
            <label className="compact-field">Training run
              <select value={currentRun} onChange={(event) => { setRun(event.target.value); setSelected(""); }}>
                {runs.map((id) => <option key={id} value={id}>{id === "benchmark" ? "Wisconsin benchmark" : `Training job ${id.slice(0, 8)}`}</option>)}
              </select>
            </label>
            <div className="table-scroll">
              <table>
                <thead><tr><th>Model</th><th>Validation F1</th><th>Test F1</th><th>Test accuracy</th><th>Latency</th><th>Parameters</th><th>Checkpoint</th></tr></thead>
                <tbody>{candidates.map((candidate) => (
                  <tr key={candidate.id}>
                    <td>
                      <strong>{candidate.role.toUpperCase()}</strong>
                      {candidate.id === recommended && <Status status="recommended" />}
                      {candidate.id === active.data?.id && <Status status="active" />}
                    </td>
                    <td>{value(candidate.metrics.validation_macro_f1)}</td>
                    <td>{value(candidate.metrics.test_macro_f1)}</td>
                    <td>{percent(candidate.metrics.test_accuracy)}</td>
                    <td>{value(candidate.metrics.inference_latency_median_ms)} ms</td>
                    <td>{integer.format(candidate.metrics.parameter_count)}</td>
                    <td>{value(candidate.metrics.checkpoint_size_bytes / 1024)} KB</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
            <div className="action-row">
              <label className="compact-field">Inspect model version
                <select value={model.id} onChange={(event) => setSelected(event.target.value)}>
                  {candidates.map((item) => <option key={item.id} value={item.id}>{item.uri}</option>)}
                </select>
              </label>
              <button className="primary" disabled={working || model.id === active.data?.id}
                onClick={() => activate(`/models/${model.id}/activate`)}>
                {model.id === active.data?.id ? "Active version" : "Activate model"}
              </button>
            </div>
            {model.metrics.confusion_matrix && (
              <details>
                <summary>Confusion matrix</summary>
                <p className="muted fine">Rows are actual classes. Columns are predicted classes.</p>
                <div className="table-scroll">
                  <table>
                    <thead><tr><th scope="col">Actual</th>{model.schema.classes.map((label) => <th key={label} scope="col">{label}</th>)}</tr></thead>
                    <tbody>{model.metrics.confusion_matrix.map((row, index) => <tr key={model.schema.classes[index]}><th scope="row">{model.schema.classes[index]}</th>{row.map((count, col) => <td key={model.schema.classes[col]}>{count}</td>)}</tr>)}</tbody>
                  </table>
                </div>
              </details>
            )}
          </div>
        ) : <p className="empty">{catalog.loading ? "Loading model versions…" : "Verified models from completed jobs will appear here."}</p>}
      </section>
    </div>
  );
}
