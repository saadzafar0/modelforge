"use client";

import { ListTodo, Play } from "lucide-react";
import { useState } from "react";
import type { FormEvent } from "react";
import { errorMessage, jsonRequest, request } from "@/lib/api";
import type { Dataset, Job } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { Notice, Status } from "./ui";

export function Training() {
  const datasets = useResource<Dataset[]>("/datasets", 5000);
  const jobs = useResource<Job[]>("/jobs", 4000);
  const [selected, setSelected] = useState("");
  const [retrain, setRetrain] = useState("");
  const [trials, setTrials] = useState(10);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const ready = (datasets.data ?? []).filter((revision) => revision.status === "ready");
  const revision = ready.find((item) => item.id === selected) ?? ready[0];
  const eligible = useResource<Job[]>(revision && `/datasets/${revision.id}/retraining-jobs` || null, 5000);

  async function train(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!revision || busy) return;
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const job = await request<Job>("/jobs", jsonRequest({
        dataset_id: revision.id,
        trials,
        retrain_of: eligible.data?.some((item) => item.id === retrain) ? retrain : null,
      }));
      setMessage(`Job ${job.id.slice(0, 8)} was queued.`);
      jobs.reload();
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page-grid">
      <section className="panel">
        <div className="panel-heading">
          <span className="panel-icon"><Play size={19} /></span>
          <div><h2>Queue a job</h2><p>The worker trains a baseline, then runs neural architecture search.</p></div>
        </div>
        <Notice>{datasets.error ?? eligible.error}</Notice>
        {revision ? (
          <form className="form-flow" onSubmit={train}>
            <label>Dataset revision
              <select value={revision.id} onChange={(event) => { setSelected(event.target.value); setRetrain(""); }}>
                {ready.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.id.slice(0, 8)}</option>)}
              </select>
            </label>
            <label>Training mode
              <select value={retrain} onChange={(event) => setRetrain(event.target.value)}>
                <option value="">New training run</option>
                {eligible.data?.map((job) => <option key={job.id} value={job.id}>Retrain job {job.id.slice(0, 8)}</option>)}
              </select>
            </label>
            <label>NAS trials <input type="number" value={trials} min={1} max={15} required onChange={(event) => setTrials(Number(event.target.value))} /></label>
            <Notice>{error}</Notice>
            <Notice kind="success">{message}</Notice>
            <button className="primary" disabled={busy}>{busy ? "Queuing…" : "Queue training"}</button>
          </form>
        ) : <p className="empty">{datasets.loading ? "Loading datasets…" : "Upload a dataset and wait for DVC versioning before training."}</p>}
      </section>
      <section className="panel">
        <div className="panel-heading">
          <span className="panel-icon"><ListTodo size={19} /></span>
          <div><h2>Training jobs</h2><p>Jobs run one at a time, in queue order.</p></div>
        </div>
        <Notice>{jobs.error}</Notice>
        {jobs.loading && <p className="empty">Loading jobs…</p>}
        {jobs.data?.length === 0 && <p className="empty">Training jobs will appear here.</p>}
        <div className="records">
          {jobs.data?.map((job) => (
            <article key={job.id} className="record">
              <div className="record-title">
                <div><strong>{datasets.data?.find((item) => item.id === job.dataset_id)?.name ?? "Training job"}</strong><p className="muted mono">{job.id.slice(0, 8)}</p></div>
                <Status status={job.status} />
              </div>
              <p className="muted">
                {job.progress.stage || `${job.trials} NAS trials`}
                {job.progress.trial ? ` · Trial ${job.progress.trial} of ${job.progress.trials}` : ""}
              </p>
              {job.progress.trial && <progress value={job.progress.trial} max={job.progress.trials} aria-label="NAS trials" />}
              <Notice>{job.error}</Notice>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
