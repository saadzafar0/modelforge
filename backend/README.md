# ModelForge API

This directory contains the Python package used by both the benchmark pipeline and the local platform. FastAPI runs from `modelforge.platform.api:app`. The CPU worker runs with
`python -m modelforge.platform.worker`. Docker Compose starts both and shares
the SQLite and artifact volume. Interactive API documentation is at
[localhost:8000/docs](http://127.0.0.1:8000/docs).

| Method and route | Behavior |
| --- | --- |
| `GET /live` | API process is accepting requests. |
| `GET /health` | Active model status, version, and readiness. HTTP 503 before activation. |
| `POST /datasets/inspect` | Accepts `text/csv` and returns the header names for the upload form. |
| `POST /datasets` | Accepts `text/csv` and query parameters `target`, optional `name`, repeated `ignore`, and optional `existing_dataset_id`. Returns an asynchronous revision. |
| `GET /datasets` | Revision status and DVC checksum after versioning. |
| `POST /datasets/{id}/retry` | Requeues a revision after a failed DVC upload. |
| `GET /datasets/{id}/retraining-jobs` | Completed jobs compatible with the selected revision. |
| `POST /jobs` | Queues a ready revision. JSON fields are `dataset_id`, optional `trials` (1–15, default 10), and optional `retrain_of` (a completed job ID). |
| `GET /jobs`, `GET /jobs/{id}` | Queue status, current trial, failure, and recommended model. |
| `GET /models`, `GET /models/active` | Verified model versions, feature schema, and evaluation metrics. |
| `POST /models/{id}/activate`, `POST /models/rollback` | Manually activate a verified version or restore the previous one. |
| `POST /predict` | Accepts `{"rows": [{"feature_name": 1.0}]}` with the active schema’s field names and returns labels, probabilities by class, and the model version. Up to 1,000 rows per request. |
| `POST /predict/csv` | Scores up to 1,000 rows from a `text/csv` body with the active model’s feature headers. |
| `GET /metrics`, `GET /monitoring` | Prometheus counters and histograms, service metrics, drift results, and eligible retraining revisions. |

Example upload and training request. Set `DATASET_ID` to the ID returned by
the upload and wait for it to report `ready`.

```bash
curl --fail-with-body -X POST \
  -H 'Content-Type: text/csv' --data-binary @training.csv \
  'http://127.0.0.1:8000/datasets?target=target&ignore=id&name=Example'

curl --fail-with-body -X POST http://127.0.0.1:8000/jobs \
  -H 'Content-Type: application/json' \
  --data "{\"dataset_id\": \"$DATASET_ID\"}"
```

Training can complete before activation. Inference accepts numbers for numeric
fields, strings for categorical fields, and null for a value handled by the
fitted imputer. Drift uses 200 successful rows per window and total variation
distance of at least 0.20 to raise an alert.

For development without Docker, use Python 3.12 and run from the repository root:

```bash
python -m pip install -r backend/requirements.txt
python -m pip install --no-deps -e .
python -m uvicorn modelforge.platform.api:app --host 127.0.0.1 --port 8000
```

Start `python -m modelforge.platform.worker` in another terminal for training
jobs. Supply the DagsHub credentials from the example environment file and
use the same `MODELFORGE_STATE_DIR` for both processes. The API reads
`MODELFORGE_PROMETHEUS_URL` to query service metrics.

Run `python -m pytest -q` from the root. The integration test uses temporary
DVC and MLflow stores.
