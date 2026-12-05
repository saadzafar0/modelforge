export type Schema = {
  target: string;
  features: { name: string; type: "number" | "category" }[];
  classes: string[];
};

export type Dataset = {
  id: string;
  name: string;
  status: string;
  rows: number;
  dvc_hash: string | null;
  error: string | null;
  schema: Schema;
};

export type Job = {
  id: string;
  dataset_id: string;
  status: string;
  trials: number;
  progress: { stage?: string; trial?: number; trials?: number };
  recommended_model: string | null;
  error: string | null;
};

export type Model = {
  id: string;
  job_id: string | null;
  role: string;
  uri: string;
  schema: Schema;
  metrics: {
    test_accuracy: number;
    test_macro_f1: number;
    validation_macro_f1?: number;
    inference_latency_median_ms: number;
    parameter_count: number;
    checkpoint_size_bytes: number;
    confusion_matrix?: number[][];
  };
};

export type Health = { status: string; model_uri?: string; detail?: string };

export type PredictionResult = {
  model_uri: string;
  predictions: { label: string; probabilities: Record<string, number> }[];
};

export type Monitoring = {
  model_id: string | null;
  model_uri: string | null;
  threshold: number;
  collected: number;
  window_rows: number;
  results: { name: string; kind: "feature" | "prediction"; distance: number; alert: boolean }[] | null;
  service: { requests: number | null; error_rate: number | null; p95_latency_ms: number | null };
  retraining: { job_id: string; trials: number; datasets: Dataset[] } | null;
};

export class ApiError extends Error {
  constructor(readonly status: number, message: string, readonly payload: unknown) {
    super(message);
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch("/api" + path, init);
  const value = await response.json();
  if (!response.ok) {
    const detail = value.detail;
    const message =
      typeof detail === "string" ? detail :
      Array.isArray(detail) && typeof detail[0]?.msg === "string" ? detail[0].msg :
      `Request failed (${response.status}).`;
    throw new ApiError(response.status, message, value);
  }
  return value as T;
}

export function csvRequest(file: File, signal?: AbortSignal): RequestInit {
  return { method: "POST", headers: { "Content-Type": "text/csv" }, body: file, signal };
}

export function jsonRequest(body: unknown): RequestInit {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "The request could not be completed.";
}
