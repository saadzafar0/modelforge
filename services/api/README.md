# ModelForge API

FastAPI runs from `modelforge.platform.api:app`. The CPU worker runs with
`python -m modelforge.platform.worker`. Docker Compose starts both and shares
the SQLite and artifact volume. Interactive API documentation is at
[localhost:8000/docs](http://127.0.0.1:8000/docs).

| Method and route | Behavior |
| --- | --- |
| `GET /live` | API process is accepting requests. |
| `GET /health` | Active model status, version, and readiness. HTTP 503 before activation. |
| `POST /datasets` | Accepts `text/csv` and query parameters `target`, optional `name`, repeated `ignore`, and optional `existing_dataset_id`. Returns an asynchronous revision. |
| `GET /datasets` | Revision status and DVC checksum after versioning. |
| `POST /datasets/{id}/retry` | Requeues a revision after a failed DVC upload. |
| `POST /jobs` | Queues a ready revision. JSON fields are `dataset_id`, optional `trials` (1–15, default 10), and optional `retrain_of` (a completed job ID). |
| `GET /jobs`, `GET /jobs/{id}` | Queue status, current trial, failure, and recommended model. |
| `GET /models`, `GET /models/active` | Verified model versions, feature schema, and evaluation metrics. |
| `POST /models/{id}/activate`, `POST /models/rollback` | Manually activate a verified version or restore the previous one. |
| `POST /predict` | Accepts `{"rows": [{"feature_name": 1.0}]}` with the active schema’s field names and returns labels, probabilities by class, and the model version. Up to 1,000 rows per request. |
| `GET /metrics`, `GET /monitoring` | Prometheus counters and histograms, and the latest completed drift window. |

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

For development tests install `requirements-platform.txt` and run
`pytest -q`. The integration test uses temporary DVC and MLflow stores.
