"""FastAPI entry point for the local ModelForge stack."""
from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
from threading import RLock
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictFloat, StrictInt, StrictStr
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from starlette.concurrency import run_in_threadpool

from modelforge.platform.artifacts import load_cached, predict_rows
from modelforge.platform.monitoring import observe, service_metrics, snapshot
from modelforge.platform.state import Store
from modelforge.platform.tabular import (
    MAX_PREDICTION_ROWS, MAX_UPLOAD_BYTES, InvalidData, csv_reader, normalize_rows, prediction_csv,
    read_dataset, stratified_splits,
)
from modelforge.utils.common import config

LOG = logging.getLogger(__name__)


class TrainingRequest(BaseModel):
    dataset_id: str
    trials: int = Field(default=10, ge=1, le=15)
    retrain_of: str | None = None


class PredictionRequest(BaseModel):
    rows: list[dict[str, StrictStr | StrictInt | StrictFloat | None]] = Field(
        min_length=1, max_length=MAX_PREDICTION_ROWS,
    )


async def csv_upload(request: Request) -> bytes:
    if request.headers.get('content-type', '').split(';', 1)[0].strip() != 'text/csv':
        raise HTTPException(415, 'Send the CSV as text/csv.')
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'CSV uploads are limited to 10 MiB.')
        content.extend(chunk)
    return bytes(content)


def compatible(dataset: dict, prior: dict) -> bool:
    return prior['series_id'] == dataset['series_id'] and prior['schema'] == dataset['schema']


class ActiveModel:
    def __init__(self, store: Store):
        self.store = store
        self.lock = RLock()
        self.loaded = None

    def current(self):
        with self.lock:
            active = self.store.active()
            if active is None:
                return None
            if self.loaded is None or self.loaded[0]['activation_id'] != active['activation_id']:
                model, reference = load_cached(self.store, active)
                self.loaded = (active, model, reference)
            return self.loaded

    def activate(self, candidate: dict):
        with self.lock:
            model, reference = load_cached(self.store, candidate)
            self.store.activate(candidate['id'])
            active = self.store.active()
            self.loaded = (active, model, reference)
            return active


def create_app(state_dir: Path | None = None, cfg: dict | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Store((state_dir or Path(os.environ.get('MODELFORGE_STATE_DIR', '.modelforge'))).resolve())
        app.state.models = ActiveModel(app.state.store)
        app.state.cfg = cfg or config()
        yield

    app = FastAPI(title='ModelForge', lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', 'api', 'testserver'])
    registry = CollectorRegistry()
    requests = Counter('modelforge_http_requests', 'HTTP requests by route and status', ['route', 'status'],
                       registry=registry)
    latency = Histogram('modelforge_http_duration_seconds', 'HTTP request latency', ['route'], registry=registry)
    rows_scored = Counter('modelforge_prediction_rows', 'Successfully scored rows', registry=registry)

    @app.middleware('http')
    async def instrument(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get('route'), 'path', 'unmatched')
            requests.labels(route, str(status)).inc()
            latency.labels(route).observe(time.perf_counter() - start)

    def ready_model():
        try:
            loaded = app.state.models.current()
        except Exception as exc:
            LOG.error('Active artifact could not be loaded: %s', type(exc).__name__)
            raise HTTPException(503, 'The active model could not be loaded. Try activating a verified version.') from exc
        if loaded is None:
            item = app.state.store.one("SELECT value FROM system WHERE name='bootstrap_error'")
            detail = item['value'] if item else 'Waiting for a verified model to be activated.'
            raise HTTPException(503, detail)
        return loaded

    @app.get('/live')
    def live():
        return {'status': 'up'}

    @app.get('/health')
    def health():
        try:
            active, _, _ = ready_model()
        except HTTPException as exc:
            return JSONResponse({'status': 'unready', 'detail': exc.detail}, status_code=503)
        return {'status': 'ready', 'model_id': active['id'], 'model_uri': active['uri']}

    @app.get('/metrics')
    def metrics():
        return Response(generate_latest(registry), headers={'Content-Type': CONTENT_TYPE_LATEST})

    @app.get('/monitoring')
    def monitoring():
        store = app.state.store
        active = store.active()
        retraining = None
        if active and active['job_id']:
            job = job_status(active['job_id'])
            original = store.one('SELECT * FROM datasets WHERE id=?', job['dataset_id'])
            revisions = store.all("SELECT * FROM datasets WHERE status='ready' AND series_id=? ORDER BY rowid DESC",
                                  original['series_id'])
            retraining = {'job_id': job['id'], 'trials': job['trials'],
                          'datasets': [revision for revision in revisions if compatible(revision, original)]}
        return {'model_id': active['id'] if active else None,
                'model_uri': active['uri'] if active else None, 'retraining': retraining,
                'service': service_metrics(), **snapshot(store, active['activation_id'] if active else None)}

    @app.get('/datasets')
    def datasets():
        return app.state.store.all('SELECT * FROM datasets ORDER BY rowid DESC')

    @app.post('/datasets/inspect')
    async def inspect_dataset(request: Request):
        content = await csv_upload(request)
        try:
            columns, _ = await run_in_threadpool(csv_reader, content)
        except InvalidData as exc:
            raise HTTPException(422, str(exc)) from exc
        return {'columns': columns}

    @app.post('/datasets', status_code=202)
    async def upload(request: Request, target: str, name: str = 'Dataset',
                     existing_dataset_id: str | None = None):
        content = await csv_upload(request)
        return await run_in_threadpool(
            save_dataset, content, target, name, existing_dataset_id, request.query_params.getlist('ignore'),
        )

    def save_dataset(content: bytes, target: str, name: str, existing_id: str | None, ignored: list[str]):
        store = app.state.store
        try:
            frame, schema = read_dataset(content, target, ignored)
            cfg = app.state.cfg
            stratified_splits(frame[target].to_numpy(), cfg['project']['seed'],
                              cfg['split']['test_fraction'], cfg['split']['validation_fraction'])
        except InvalidData as exc:
            raise HTTPException(422, str(exc)) from exc
        prior = None
        if existing_id:
            prior = store.one('SELECT * FROM datasets WHERE id=?', existing_id)
            if not prior:
                raise HTTPException(404, 'Dataset revision not found.')
        dataset_id = uuid4().hex
        series_id = prior['series_id'] if prior else dataset_id
        staged = store.root / 'uploads' / f'{dataset_id}.csv'
        staged.write_bytes(content)
        try:
            store.write('INSERT INTO datasets (id, series_id, name, status, sha256, schema, ignored, rows) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?, ?)', dataset_id, series_id, name.strip()[:100] or 'Dataset',
                        'pending', hashlib.sha256(content).hexdigest(), json.dumps(schema), json.dumps(ignored),
                        len(frame))
        except Exception:
            staged.unlink(missing_ok=True)
            raise
        return store.one('SELECT * FROM datasets WHERE id=?', dataset_id)

    @app.post('/datasets/{dataset_id}/retry', status_code=202)
    def retry_dataset(dataset_id: str):
        store = app.state.store
        changed = store.write("UPDATE datasets SET status='pending', error=NULL WHERE status='failed' AND id=?",
                              dataset_id)
        if not changed:
            raise HTTPException(409, 'Only a failed dataset revision can be retried.')
        return store.one('SELECT * FROM datasets WHERE id=?', dataset_id)

    @app.get('/datasets/{dataset_id}/retraining-jobs')
    def retraining_jobs(dataset_id: str):
        store = app.state.store
        dataset = store.one('SELECT * FROM datasets WHERE id=?', dataset_id)
        if dataset is None:
            raise HTTPException(404, 'Dataset revision not found.')
        candidates = store.all('SELECT jobs.*, datasets.series_id, datasets.schema FROM jobs JOIN datasets '
                               'ON jobs.dataset_id=datasets.id WHERE jobs.status=? AND datasets.series_id=? '
                               'ORDER BY jobs.rowid DESC', 'succeeded', dataset['series_id'])
        return [job for job in candidates if compatible(dataset, job)]

    @app.get('/jobs')
    def jobs():
        return app.state.store.all('SELECT * FROM jobs ORDER BY rowid DESC')

    @app.get('/jobs/{job_id}')
    def job_status(job_id: str):
        row = app.state.store.one('SELECT * FROM jobs WHERE id=?', job_id)
        if row is None:
            raise HTTPException(404, 'Job not found.')
        return row

    @app.post('/jobs', status_code=202)
    def queue(body: TrainingRequest):
        store = app.state.store
        dataset = store.one('SELECT * FROM datasets WHERE id=?', body.dataset_id)
        if dataset is None:
            raise HTTPException(404, 'Dataset revision not found.')
        if dataset['status'] != 'ready':
            raise HTTPException(409, 'Wait for DVC versioning to complete before training.')
        if body.retrain_of:
            prior = store.one('SELECT datasets.series_id, datasets.schema FROM jobs JOIN datasets '
                              'ON jobs.dataset_id=datasets.id WHERE jobs.id=? AND jobs.status=?',
                              body.retrain_of, 'succeeded')
            if prior is None or not compatible(dataset, prior):
                raise HTTPException(409, 'Retraining needs a completed job and a matching schema in the same dataset series.')
        job_id = uuid4().hex
        store.write('INSERT INTO jobs (id, dataset_id, status, trials, retrain_of) VALUES (?, ?, ?, ?, ?)',
                    job_id, dataset['id'], 'queued', body.trials, body.retrain_of)
        return job_status(job_id)

    @app.get('/models')
    def models():
        return app.state.store.all('SELECT * FROM models ORDER BY rowid DESC')

    @app.get('/models/active')
    def active_model():
        active, _, _ = ready_model()
        return active

    def activate_verified(candidate: dict):
        try:
            return app.state.models.activate(candidate)
        except Exception as exc:
            LOG.error('Activation of %s failed: %s', candidate['id'], type(exc).__name__)
            raise HTTPException(503, 'The verified artifact could not be activated.') from exc

    @app.post('/models/{model_id}/activate')
    def activate(model_id: str):
        candidate = app.state.store.one('SELECT * FROM models WHERE id=?', model_id)
        if candidate is None:
            raise HTTPException(404, 'Verified model not found.')
        return activate_verified(candidate)

    @app.post('/models/rollback')
    def rollback():
        with app.state.models.lock:
            active = app.state.store.active()
            if active is None:
                raise HTTPException(409, 'There is no active model to roll back.')
            previous = app.state.store.one('SELECT models.* FROM activations '
                                           'JOIN models ON models.id=activations.model_id '
                                           'WHERE activations.id < ? AND activations.model_id != ? '
                                           'ORDER BY activations.id DESC LIMIT 1', active['activation_id'], active['id'])
            if previous is None:
                raise HTTPException(409, 'No previous verified version is available.')
            return activate_verified(previous)

    @app.post('/predict')
    def predict(body: PredictionRequest):
        return score_prediction(ready_model(), body.rows)

    @app.post('/predict/csv')
    async def predict_csv(request: Request):
        content = await csv_upload(request)
        return await run_in_threadpool(score_csv, content)

    def score_csv(content: bytes):
        active = ready_model()
        try:
            rows = prediction_csv(content, active[0]['schema'])
        except InvalidData as exc:
            raise HTTPException(422, str(exc)) from exc
        return score_prediction(active, rows)

    def score_prediction(loaded, rows: list[dict]):
        active, model, reference = loaded
        try:
            frame = normalize_rows(rows, active['schema'])
            probabilities = predict_rows(model, frame, active)
        except InvalidData as exc:
            raise HTTPException(422, str(exc)) from exc
        classes = active['schema']['classes']
        labels = [classes[index] for index in probabilities.argmax(axis=1)]
        observe(app.state.store, active['activation_id'], reference, frame, labels)
        rows_scored.inc(len(frame))
        return {'model_id': active['id'], 'model_uri': active['uri'], 'predictions': [
            {'label': label, 'probabilities': dict(zip(classes, values.tolist(), strict=True))}
            for label, values in zip(labels, probabilities, strict=True)
        ]}

    return app


app = create_app()
