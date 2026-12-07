# ModelForge architecture

The repository separates the reusable ML core from platform interfaces and generated artifacts.

## Implemented for Deliverable 1

| Location | Responsibility |
| --- | --- |
| `backend/src/modelforge/data/` | Source ingestion, checksum verification, validation, and preprocessing. |
| `backend/src/modelforge/models/` | PyTorch MLP blocks, checkpoint loading, and raw-feature MLflow inference. |
| `backend/src/modelforge/training/` | Fixed baseline training and sequential Optuna NAS. |
| `backend/src/modelforge/evaluation/` | Held-out metrics, latency/size measurement, comparison, and evaluation artifacts. |
| `backend/src/modelforge/tracking/` | Remote model registration and hosted prediction verification. |
| `backend/src/modelforge/utils/` | Configuration, JSON output, deterministic execution, and tracking authentication. |
| `backend/src/modelforge/pipeline.py` | Thin CLI entry point used by DVC. |
| `params.yaml` | Versioned data, split, model, search, and tracking parameters. |
| `configs/report.yaml` | Report metadata and the supplied team roster. |
| `scripts/evidence/` | Capture actual remote MLflow screens and the real DVC dependency graph. |
| `scripts/reports/` | Generate the submission PDF from real results and evidence. |
| `reports/data/` | Validation and split summaries. |
| `reports/metrics/` | Baseline/main metrics and their comparison. |
| `reports/classification/` | Per-class evaluation reports. |
| `reports/figures/` | Confusion matrices. |
| `reports/tracking/` | Registry version and Staging verification. |
| `reports/verification/` | Reproduction evidence when requested. |
| `submission/deliverable_1/` | Final PDF and accompanying write-up. |

```mermaid
flowchart TD
  source[UCI source] --> ingest[Ingest and checksum]
  ingest --> validate[Validate]
  validate --> prep[Split and fit preprocessing]
  prep --> baseline[Fixed MLP]
  prep --> nas[Optuna NAS]
  baseline --> evalbase[Baseline evaluation]
  nas --> evalmain[Main evaluation]
  evalbase --> compare[Comparison]
  evalmain --> compare
  evalmain --> registry[MLflow Staging registry]
  ingest -. data version .-> dvc[DVC / DagsHub storage]
  nas -. trial logs .-> mlflow[Remote MLflow]
  baseline -. run logs .-> mlflow
```

## Deliverable 2 local platform

```mermaid
flowchart LR
  operator[Local operator] --> dashboard[Next.js dashboard]
  dashboard --> api[FastAPI: CSV validation, inference and job control]
  api <--> state[(SQLite and cached artifacts)]
  worker[Sequential CPU training worker] <--> state
  worker <--> dvc[(DagsHub DVC storage)]
  worker <--> registry[(DagsHub MLflow runs and registry)]
  api --> metrics[Prometheus scrape endpoint]
  prometheus[Prometheus] --> metrics
  api --> prometheus
  git[GitHub push or pull request] --> ci[Lint, pytest and Docker smoke checks]
  ci --> hub[Docker Hub images from main]
```

The Next.js server forwards browser requests to FastAPI. The Python API reads CSV headers, validates training uploads and prediction batches, and records pending revisions. The worker pushes the DVC object and records its hash before accepting a job. It fits preprocessing on training data, trains both models, and verifies both downloaded registry artifacts against their held-out predictions. Each candidate retains the original data hash, DVC pointer, split indexes, settings, preprocessing, and label schema. The API activates a cached version after a local prediction probe and keeps an activation history for rollback.

The app serves a single active task at a time. Promotions create fresh drift windows. Windows retain aggregate feature and prediction distributions, and Prometheus records request counts, status codes, and duration buckets. FastAPI queries Prometheus and supplies compatible labeled revisions to the dashboard when the operator chooses to retrain.

Docker Compose runs the API, worker, Next.js frontend, and Prometheus. The worker alone receives the DagsHub token. GitHub Actions checks the same stack and publishes the verified backend and frontend images to Docker Hub with separate commit-SHA tags. Cloud deployment belongs to the hosting milestone.
