"use client";

import { Database, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { csvRequest, errorMessage, request } from "@/lib/api";
import type { Dataset } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { FilePicker, Notice, Status, integer } from "./ui";

export function Datasets() {
  const versions = useResource<Dataset[]>("/datasets", 5000);
  const [file, setFile] = useState<File | null>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [target, setTarget] = useState("");
  const [ignore, setIgnore] = useState<string[]>([]);
  const [prior, setPrior] = useState("");
  const [checking, setChecking] = useState(false);
  const [sending, setSending] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const inspection = useRef<AbortController | null>(null);

  useEffect(() => () => inspection.current?.abort(), []);

  async function inspect(next: File | null) {
    inspection.current?.abort();
    setFile(next);
    setColumns([]);
    setTarget("");
    setIgnore([]);
    setError("");
    setMessage("");
    setChecking(Boolean(next));
    if (!next) return;
    setName(next.name.replace(/\.csv$/i, ""));
    const controller = new AbortController();
    inspection.current = controller;
    try {
      const response = await request<{ columns: string[] }>("/datasets/inspect", csvRequest(next, controller.signal));
      if (!controller.signal.aborted) setColumns(response.columns);
    } catch (error) {
      if (!controller.signal.aborted) setError(errorMessage(error));
    } finally {
      if (!controller.signal.aborted) setChecking(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !target || sending) return;
    const query = new URLSearchParams({ target, name });
    if (prior) query.set("existing_dataset_id", prior);
    for (const column of ignore) query.append("ignore", column);
    setSending(true);
    setError("");
    setMessage("");
    try {
      const revision = await request<Dataset>("/datasets?" + query, csvRequest(file));
      setMessage(`${revision.name} was accepted. Training is available once DVC versioning finishes.`);
      versions.reload();
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setSending(false);
    }
  }

  async function retry(id: string) {
    setError("");
    try {
      await request(`/datasets/${id}/retry`, { method: "POST" });
      versions.reload();
    } catch (error) {
      setError(errorMessage(error));
    }
  }

  return (
    <div className="page-grid datasets-grid">
      <section className="panel">
        <div className="panel-heading">
          <span className="panel-icon"><Upload size={19} /></span>
          <div><h2>Upload a dataset</h2><p>Choose the label your model should learn to predict.</p></div>
        </div>
        <form onSubmit={submit} className="form-flow">
          <FilePicker file={file} onFile={inspect} label="Labeled CSV" />
          {checking && <p className="muted" role="status">Checking column headers…</p>}
          {columns.length > 0 && <>
            <div className="input-grid">
              <label>Dataset name <input value={name} onChange={(event) => setName(event.target.value)} maxLength={100} /></label>
              <label>Target column
                <select value={target} onChange={(event) => {
                  setTarget(event.target.value);
                  setIgnore((current) => current.filter((column) => column !== event.target.value));
                }} required>
                  <option value="" disabled>Select target</option>
                  {columns.map((column) => <option key={column}>{column}</option>)}
                </select>
              </label>
            </div>
            <fieldset>
              <legend>Exclude columns <span className="muted">Optional</span></legend>
              <div className="chip-grid">
                {columns.filter((column) => column !== target).map((column) => (
                  <label className="choice" key={column}>
                    <input type="checkbox" checked={ignore.includes(column)} onChange={(event) => setIgnore(
                      (current) => event.target.checked ? [...current, column] : current.filter((item) => item !== column),
                    )} />
                    <span>{column}</span>
                  </label>
                ))}
              </div>
            </fieldset>
            <label>Dataset version
              <select value={prior} onChange={(event) => setPrior(event.target.value)}>
                <option value="">Create a dataset</option>
                {versions.data?.map((revision) => <option key={revision.id} value={revision.id}>{revision.name} · {revision.id.slice(0, 8)}</option>)}
              </select>
            </label>
          </>}
          <p className="muted fine">Uploaded files are versioned in the configured DagsHub repository.</p>
          <Notice>{error}</Notice>
          <Notice kind="success">{message}</Notice>
          <button className="primary" disabled={!target || sending || checking}>{sending ? "Uploading…" : "Validate and upload"}</button>
        </form>
      </section>
      <section className="panel">
        <div className="panel-heading">
          <span className="panel-icon"><Database size={19} /></span>
          <div><h2>Dataset versions</h2><p>Train on any version marked ready.</p></div>
        </div>
        <Notice>{versions.error}</Notice>
        {versions.loading && <p className="empty">Loading dataset versions…</p>}
        {versions.data?.length === 0 && <p className="empty">Uploaded datasets will appear here.</p>}
        <div className="records">
          {versions.data?.map((revision) => (
            <article key={revision.id} className="record">
              <div className="record-title"><div><strong>{revision.name}</strong><p className="muted mono">{revision.id.slice(0, 8)}</p></div><Status status={revision.status} /></div>
              <p className="muted">{integer.format(revision.rows)} rows · Target {revision.schema.target}</p>
              {revision.dvc_hash && <p className="muted mono" title={revision.dvc_hash}>DVC {revision.dvc_hash.slice(0, 12)}</p>}
              <Notice>{revision.error}</Notice>
              {revision.status === "failed" && <button className="secondary" onClick={() => retry(revision.id)}>Retry versioning</button>}
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
