Productionize your Phase 1 pipeline i.e, wrap it in an API, containerize it, automate CI/CD, add basic monitoring, and deploy it to the cloud.

Core Deliverables:
- Inference Server / API: Expose your model, RAG, or agent pipeline through a REST API (FastAPI, Flask, or equivalent) with a `/predict` and `/health` endpoint. A simple frontend/dashboard (Streamlit, Gradio, etc.) is recommended if applicable.
- Containerization: Provide a clean Dockerfile and docker-compose.yml so the full stack (API, UI, monitoring, etc.) builds and runs with a single command.
- CI/CD Automation: Set up a GitHub Actions (or equivalent) workflow that runs linting, pytest tests, and builds/pushes or deploys your container on every push.
- Cloud Deployment: Deploy your containerized service on a cloud provider (AWS, GCP, Azure, Render, Railway, HF Spaces, etc.) and provide a live testable endpoint or UI link.
- Monitoring & Drift / Retraining: Track basic service and model health (request latency, error rates, prediction/data drift via Evidently, Prometheus/Grafana, or structured logs) and include a retraining trigger or pipeline hook.
- Architecture Diagram: Include a clean diagram showing how your data/DVC storage, MLflow registry, API containers, CI/CD, and monitoring connect.

Submission Instructions:
The PDF report inside the zip must include:
    - Links to your GitHub repo, DagsHub/MLflow server, and live deployed endpoint/UI.
    - Your architecture diagram.
    - Screenshots of passing CI/CD, running containers, monitoring/logs, and live API/UI output.
    - A short write-up summarizing your whole project.