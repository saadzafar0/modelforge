"use client";

import { useCallback, useEffect, useState } from "react";
import { ApiError, errorMessage, request } from "./api";

type Resource<T> = { path: string; data?: T; error?: string };

export function useResource<T>(path: string | null, interval = 0, acceptedStatus = 0) {
  const [result, setResult] = useState<Resource<T>>();
  const [generation, setGeneration] = useState(0);
  const reload = useCallback(() => setGeneration((current) => current + 1), []);

  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        const data = await request<T>(path, { signal: controller.signal, cache: "no-store" });
        if (!controller.signal.aborted) setResult({ path, data });
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof ApiError && error.status === acceptedStatus) {
          setResult({ path, data: error.payload as T });
        } else {
          setResult((previous) => ({
            path,
            data: previous?.path === path ? previous.data : undefined,
            error: errorMessage(error),
          }));
        }
      } finally {
        if (interval && !controller.signal.aborted) timer = setTimeout(load, interval);
      }
    };
    void load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [path, interval, acceptedStatus, generation]);

  const current = result?.path === path ? result : undefined;
  return { data: current?.data, error: current?.error, loading: Boolean(path && !current), reload };
}
