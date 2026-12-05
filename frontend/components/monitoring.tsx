"use client";

import { Activity, Clock3, Gauge, ScanLine } from "lucide-react";
import { useState } from "react";
import { errorMessage, jsonRequest, request } from "@/lib/api";
import type { Job, Monitoring as Report } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { Notice, Status, integer, percent, value } from "./ui";

export function Monitoring() {
  const monitor = useResource<Report>("/monitoring", 10000);
  const summary = monitor.data;
  const counters = summary?.service;
  const alerts = summary?.results?.some((item) => item.alert);
  const [revision, setRevision] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const choices = summary?.retraining?.datasets ?? [];
  const selected = choices.find((item) => item.id === revision) ?? choices[0];

  async function retrain() {
    if (!selected || !summary?.retraining || busy) return;
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const job = await request<Job>("/jobs", jsonRequest({
        dataset_id: selected.id, trials: summary.retraining.trials, retrain_of: summary.retraining.job_id,
      }));
      setMessage(`Retraining job ${job.id.slice(0, 8)} is queued. Track it under Training.`);
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="form-flow">
      <Notice>{monitor.error}</Notice>
      <div className="metrics">
        <div className="metric"><Activity size={19} /><p>Requests · 5 min</p><strong>{counters?.requests == null ? "—" : integer.format(Math.round(counters.requests))}</strong></div>
        <div className="metric"><Gauge size={19} /><p>Error rate · 5 min</p><strong>{percent(counters?.error_rate)}</strong></div>
        <div className="metric"><Clock3 size={19} /><p>p95 latency · 5 min</p><strong>{value(counters?.p95_latency_ms)}{counters?.p95_latency_ms != null && <small> ms</small>}</strong></div>
      </div>
      <section className="panel">
        <div className="panel-heading">
          <span className="panel-icon"><ScanLine size={20} /></span>
          <div><h2>Feature and prediction drift</h2><p>{summary?.model_uri ?? "Awaiting an active model"}</p></div>
        </div>
        {summary?.model_id && <>
          <div className="window-progress">
            <label htmlFor="window">Current window <span>{summary.collected} / {summary.window_rows} predictions</span></label>
            <progress id="window" value={summary.collected} max={summary.window_rows} />
          </div>
          {summary.results ? <>
            {alerts && <Notice kind="info">Drift detected. Queue retraining with a compatible labeled dataset revision.</Notice>}
            <div className="table-scroll">
              <table>
                <thead><tr><th>Signal</th><th>Type</th><th>Distance</th><th>Status</th></tr></thead>
                <tbody>{[...summary.results].sort((a, b) => b.distance - a.distance).map((item) => (
                  <tr key={`${item.kind}-${item.name}`}>
                    <th scope="row">{item.name}</th><td>{item.kind}</td>
                    <td><div className="distance"><progress max={1} value={item.distance} aria-label={`${item.name} drift distance`} /> {value(item.distance)}</div></td>
                    <td>{item.alert ? <Status status="drift" /> : <Status status="stable" />}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </> : <p className="empty">Drift results appear after the first complete prediction window.</p>}
          {alerts && selected && (
            <div className="form-flow inner-panel">
              <div className="action-row">
                <label className="compact-field">Labeled revision
                  <select value={selected.id} onChange={(event) => setRevision(event.target.value)}>
                    {choices.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.id.slice(0, 8)}</option>)}
                  </select>
                </label>
                <button className="primary" disabled={busy} onClick={retrain}>{busy ? "Queuing…" : "Queue retraining"}</button>
              </div>
              <Notice>{error}</Notice>
              <Notice kind="success">{message}</Notice>
            </div>
          )}
        </>}
      </section>
    </div>
  );
}
