FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 GIT_PYTHON_REFRESH=quiet
RUN groupadd -g 10001 app && useradd -u 10001 -g app -m app
WORKDIR /app

FROM base AS backend
COPY backend/requirements.txt backend/requirements.txt
RUN python -m pip install --no-cache-dir -r backend/requirements.txt
COPY pyproject.toml params.yaml dvc.yaml dvc.lock ./
COPY .dvc/config .dvc/config
COPY reports/tracking/registry.json reports/tracking/registry.json
COPY reports/metrics/nas.json reports/metrics/nas.json
COPY backend/src/ backend/src/
RUN python -m pip install --no-deps . && install -d -o app -g app /state
ENV MODELFORGE_STATE_DIR=/state
USER app
EXPOSE 8000
CMD ["uvicorn", "modelforge.platform.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS dashboard
COPY requirements-dashboard.txt ./
RUN python -m pip install --no-cache-dir -r requirements-dashboard.txt
COPY apps/dashboard/app.py .
USER app
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true", "--server.maxUploadSize=10", "--browser.gatherUsageStats=false"]
