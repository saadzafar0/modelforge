# Deliverable 2

This package documents the Next.js frontend, FastAPI backend, sequential
worker, and Prometheus. From the repository root, run
`python scripts/reports/build_submission_2.py` to generate the PDF and ZIP
using ReportLab and Graphviz.

| File | Capture |
| --- | --- |
| `01_ci.png` | Passing GitHub Actions verification and image publication |
| `02_containers.png` | Compose service status from the CI smoke check |
| `03_monitoring.png` | Next.js Monitoring with measured traffic and a synthetic drift demonstration |
| `04_dashboard.png` | Next.js CSV prediction result for the active Wisconsin model |
| `05_api.png` | Local FastAPI prediction request and response |
| `06_live.png` | Hosted endpoint or dashboard after deployment |

The ZIP includes the PDF, screenshots, and supporting test and CI results.
`ci_run.json` identifies the verified revision, the GitHub Actions run, and the
image tags and digests for the backend and frontend. The
local prediction and drift captures use an isolated copy of the active model.
During the hosting milestone, add the live capture and run the builder with
`--live-url`.
