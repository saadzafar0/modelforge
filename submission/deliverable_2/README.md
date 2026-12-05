# Deliverable 2

These captures document the original Deliverable 2 stack. The current
[frontend](../../frontend/README.md) is served by Next.js.

Run `python scripts/reports/build_submission_2.py` from the repository root.
It uses ReportLab and Graphviz to build the PDF and ZIP. Leave the evidence
directory empty until a check has actually run, or add the real screenshots
under the following names.

| File | Capture |
| --- | --- |
| `01_ci.png` | Passing GitHub Actions check and image publication |
| `02_containers.png` | `docker compose ps` with all services running |
| `03_monitoring.png` | ModelForge Monitoring page with live metrics or drift |
| `04_dashboard.png` | Local dashboard prediction result |
| `05_api.png` | Local `POST /predict` request and response |
| `06_live.png` | Hosted endpoint or dashboard after deployment |

Pass `--live-url` after hosting. The report includes labels for evidence still
pending. The ZIP includes the PDF and any captured screenshots or text
transcripts in `evidence/`.

The included local evidence covers pytest, the API, predictions, monitoring,
and a Compose smoke run using host networking and mounted dependencies.
The GitHub Actions and hosted endpoint captures belong to their first
successful remote runs.
