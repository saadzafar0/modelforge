"use client";

import { Activity, Boxes, Database, Hexagon, ListTodo, Zap } from "lucide-react";
import Link from "next/link";
import type { Health } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { Datasets } from "./datasets";
import { Models } from "./models";
import { Monitoring } from "./monitoring";
import { Predictions } from "./predictions";
import { Training } from "./training";

const sections = {
  datasets: { href: "/", label: "Datasets", icon: Database, description: "Upload and version labeled data for training." },
  training: { href: "/training", label: "Training", icon: ListTodo, description: "Queue a baseline and architecture search for a ready dataset." },
  models: { href: "/models", label: "Models", icon: Boxes, description: "Review registered candidates and manage the active version." },
  predictions: { href: "/predictions", label: "Predictions", icon: Zap, description: "Run the active classifier on a single record or a CSV batch." },
  monitoring: { href: "/monitoring", label: "Monitoring", icon: Activity, description: "Inspect service performance and drift from the training data." },
} as const;

export function Workspace({ section }: { section: keyof typeof sections }) {
  const current = sections[section];
  const health = useResource<Health>("/health", 7000, 503);
  const state = health.error ? "offline" : health.data?.status ?? "checking";
  const statusLabel = state === "ready" ? "Model ready" : state === "offline" ? "API unavailable" :
    state === "unready" ? "Model unready" : "Checking API";

  return (
    <div className="shell">
      <aside className="sidebar">
        <Link className="brand" href="/" aria-label="ModelForge home">
          <span className="brand-icon"><Hexagon size={22} strokeWidth={2.3} /></span>
          <span>Model<span>Forge</span></span>
        </Link>
        <nav aria-label="Main navigation">
          {Object.entries(sections).map(([key, item]) => (
            <Link className="nav-link" key={key} href={item.href} aria-current={key === section ? "page" : undefined}>
              <item.icon size={18} strokeWidth={1.8} /> <span>{item.label}</span>
            </Link>
          ))}
        </nav>
        {health.data?.model_uri && <div className="sidebar-model">
          <span>Serving</span><strong title={health.data.model_uri}>{health.data.model_uri.replace(/^models:\/+/, "")}</strong>
        </div>}
      </aside>
      <main className="workspace">
        <header className="page-header">
          <div><h1>{current.label}</h1><p>{current.description}</p></div>
          <div className={`system-state system-${state}`} role="status" title={health.data?.detail || health.error}>
            <span aria-hidden />{statusLabel}
          </div>
        </header>
        {section === "datasets" && <Datasets />}
        {section === "training" && <Training />}
        {section === "models" && <Models onActivation={health.reload} />}
        {section === "predictions" && <Predictions />}
        {section === "monitoring" && <Monitoring />}
      </main>
    </div>
  );
}
