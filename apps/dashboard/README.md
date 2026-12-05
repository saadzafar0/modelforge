# ModelForge dashboard

Streamlit runs on [localhost:8501](http://127.0.0.1:8501) after
`docker compose up --build`. It communicates with the FastAPI and Prometheus
containers. Use Datasets to upload a labeled CSV, Training to run NAS,
Models to compare and activate candidates, Predictions to score rows,
and Monitoring to inspect service metrics and drift.

For dashboard-only development, install `requirements-dashboard.txt` and run
`streamlit run apps/dashboard/app.py` from the repository root. The dashboard
expects the API on port 8000 and Prometheus on port 9090 by default.
