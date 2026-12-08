import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

from fastapi.testclient import TestClient
import mlflow
import numpy as np
import pytest

from modelforge.platform import worker
from modelforge.platform.api import create_app
from modelforge.platform.tabular import InvalidData, prepare, read_dataset
from modelforge.platform.worker import process_one
from modelforge.utils.common import config

REPO = Path(__file__).resolve().parents[1]


def fixture_csv(offset=0):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['id', 'amount', 'color', 'target'])
    for index in range(90):
        label = index % 3
        writer.writerow([index, '' if index % 17 == 0 else offset + 10 * label + index / 90,
                         ['red', 'blue', 'green'][label], ['a', 'b', 'c'][label]])
    return buffer.getvalue().encode()


@pytest.fixture
def small_config():
    cfg = config()
    cfg['training'].update(max_epochs=2, patience=2)
    cfg['evaluation'].update(latency_warmups=1, latency_repeats=2)
    return cfg


def test_csv_validation_and_preprocessing(tmp_path, small_config):
    with pytest.raises(InvalidData, match='unique'):
        read_dataset(b'x,x,label\n1,1,a', 'label', [])
    with pytest.raises(InvalidData, match='Malformed'):
        read_dataset(b'x,label\n1,a,extra', 'label', [])
    frame, schema = read_dataset(fixture_csv(), 'target', ['id'])
    assert schema == {'target': 'target', 'classes': ['a', 'b', 'c'],
                      'features': [{'name': 'amount', 'type': 'number'}, {'name': 'color', 'type': 'category'}]}
    splits, width = prepare(frame, schema, small_config, tmp_path)
    assert width == 4
    assert sorted(np.concatenate(list(splits.values())).tolist()) == list(range(90))
    for name in splits:
        with np.load(tmp_path / f'{name}.npz') as data:
            assert set(data['y']) == {0, 1, 2}
            assert np.isfinite(data['X']).all()
            if name == 'train':
                assert data['X'][:, 0].mean() == pytest.approx(0.0, abs=1e-6)


def submit(client, data, **extra):
    return client.post('/datasets', content=data, headers={'Content-Type': 'text/csv'},
                       params={'target': 'target', 'name': 'Test data', 'ignore': 'id', **extra})


def test_worker_finishes_current_job_on_sigterm(tmp_path, monkeypatch, small_config):
    handlers = {}
    calls = []
    monkeypatch.setenv('MODELFORGE_STATE_DIR', str(tmp_path))
    monkeypatch.setenv('MODELFORGE_BOOTSTRAP', '0')
    monkeypatch.setattr(worker, 'config', lambda: small_config)
    monkeypatch.setattr(worker.signal, 'signal', handlers.__setitem__)

    def process_job(*_args):
        assert not calls
        handlers[worker.signal.SIGTERM](worker.signal.SIGTERM, None)
        calls.append('finished')
        return True

    monkeypatch.setattr(worker, 'process_one', process_job)
    worker.main()
    assert calls == ['finished']


def test_platform_workflow(tmp_path, monkeypatch, small_config):
    # The real DVC and MLflow clients use temporary local stores in this test.
    remote = tmp_path / 'remote'
    remote.mkdir()
    uri = f'sqlite:///{tmp_path / "tracking.db"}'
    monkeypatch.setenv('MODELFORGE_DVC_URL', str(remote))
    monkeypatch.setenv('MLFLOW_TRACKING_URI', uri)
    monkeypatch.delenv('MODELFORGE_DAGSHUB_TOKEN', raising=False)
    service = {'requests': 4.0, 'error_rate': 0.25, 'p95_latency_ms': 30.0}
    monkeypatch.setattr('modelforge.platform.api.service_metrics', lambda: service)
    previous_tracking = mlflow.get_tracking_uri()
    previous_registry = mlflow.get_registry_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment('ModelForge-Deliverable-2', artifact_location=(tmp_path / 'artifacts').as_uri())
    app = create_app(tmp_path / 'state', small_config)
    try:
        with TestClient(app) as client:
            assert client.get('/live').status_code == 200
            assert client.get('/health').status_code == 503
            assert client.post('/predict/csv', content=b'amount,color\n1,red',
                               headers={'Content-Type': 'text/csv'}).status_code == 503
            assert submit(client, b'id,x,target\n1,1,a\n2,2,b').status_code == 422
            result = submit(client, fixture_csv())
            assert result.status_code == 202, result.text
            dataset_id = result.json()['id']
            assert client.post('/jobs', json={'dataset_id': dataset_id}).status_code == 409
            assert process_one(app.state.store, REPO, small_config)
            version = client.get('/datasets').json()[0]
            assert version['status'] == 'ready', version
            assert version['dvc_hash']
            workspace = app.state.store.root / 'dvc'
            raw_file = workspace / 'datasets' / f'{dataset_id}.csv'
            # An empty cache and missing working file require a real restore from the DVC remote.
            raw_file.unlink()
            shutil.rmtree(workspace / '.dvc/cache')
            queued = client.post('/jobs', json={'dataset_id': dataset_id, 'trials': 2})
            assert queued.status_code == 202
            job = queued.json()['id']
            second_job = client.post('/jobs', json={'dataset_id': dataset_id, 'trials': 1}).json()['id']
            assert process_one(app.state.store, REPO, small_config)
            done = client.get(f'/jobs/{job}').json()
            assert done['status'] == 'succeeded', done
            assert client.get(f'/jobs/{second_job}').json()['status'] == 'queued'
            assert raw_file.read_bytes() == fixture_csv()
            models = {model['role']: model for model in client.get('/models').json()}
            assert set(models) == {'baseline', 'nas'}
            for candidate in models.values():
                assert candidate['uri'].startswith('models:/')
                assert len(candidate['metrics']['confusion_matrix']) == 3
            assert client.get('/health').status_code == 503
            baseline = models['baseline']['id']
            main = models['nas']['id']
            response = client.post(f'/models/{baseline}/activate')
            assert response.status_code == 200, response.text
            assert client.post('/predict', json={'rows': [{'amount': 'invalid', 'color': 'red'}]}).status_code == 422
            result = client.post('/predict', json={'rows': [{'amount': None, 'color': None}]})
            assert result.status_code == 200, result.text
            assert set(result.json()['predictions'][0]['probabilities']) == {'a', 'b', 'c'}
            result = client.post('/predict', json={'rows': [{'amount': 9999, 'color': 'unknown'}] * 200})
            assert result.status_code == 200, result.text
            assert len(result.json()['predictions']) == 200
            drift = client.get('/monitoring').json()
            assert any(item['name'] == 'amount' and item['alert'] for item in drift['results'])
            assert drift['service'] == service
            assert drift['retraining']['job_id'] == job
            metrics = client.get('/metrics').text
            assert 'modelforge_prediction_rows_total 201.0' in metrics
            assert 'route="/predict",status="422"' in metrics
            batch = client.post('/predict/csv', content=b'color,amount\nred,8\n,',
                                headers={'Content-Type': 'text/csv'})
            assert batch.status_code == 200, batch.text
            assert len(batch.json()['predictions']) == 2
            invalid = client.post('/predict/csv', content=b'amount,color\ninf,red',
                                  headers={'Content-Type': 'text/csv'})
            assert invalid.status_code == 422
            assert client.post(f'/models/{main}/activate').status_code == 200
            assert client.get('/monitoring').json()['results'] is None
            assert client.post('/models/rollback').json()['id'] == baseline

            cached = app.state.store.root / 'bundles' / main
            cached.rename(cached.with_name('unavailable'))
            assert client.post(f'/models/{main}/activate').status_code == 503
            assert client.get('/health').json()['model_id'] == baseline
            revision = submit(client, fixture_csv(100), existing_dataset_id=dataset_id).json()['id']
            assert process_one(app.state.store, REPO, small_config)
            assert [row['id'] for row in client.get(f'/datasets/{revision}/retraining-jobs').json()] == [job]
            assert revision in {row['id'] for row in client.get('/monitoring').json()['retraining']['datasets']}
            retrain = client.post('/jobs', json={'dataset_id': revision, 'trials': 1, 'retrain_of': job})
            assert retrain.status_code == 202
            # Simulate a worker interruption before processing the next queued item.
            assert app.state.store.claim()[1]['id'] == second_job
            app.state.store.recover()
            assert client.get(f'/jobs/{second_job}').json()['status'] == 'failed'
            assert client.get(f'/jobs/{retrain.json()["id"]}').json()['status'] == 'queued'
        with TestClient(create_app(tmp_path / 'state', small_config)) as restarted:
            assert restarted.get('/health').json()['model_id'] == baseline
    finally:
        mlflow.set_tracking_uri(previous_tracking)
        mlflow.set_registry_uri(previous_registry)


def test_dataset_header_inspection_is_read_only(tmp_path, small_config):
    with TestClient(create_app(tmp_path, small_config)) as client:
        response = client.post('/datasets/inspect', content=b'\xef\xbb\xbfid,"name, suffix",target\n1,x,a',
                               headers={'Content-Type': 'text/csv'})
        assert response.status_code == 200
        assert response.json() == {'columns': ['id', 'name, suffix', 'target']}
        assert client.post('/datasets/inspect', content=b'id,id\n1,2',
                           headers={'Content-Type': 'text/csv'}).status_code == 422
        assert client.get('/datasets').json() == []


def test_platform_docker_configuration():
    if shutil.which('docker') is None:
        pytest.skip('Docker Compose is not installed.')
    if subprocess.run(['docker', 'compose', 'version'], capture_output=True).returncode:
        pytest.skip('Docker Compose is not installed.')
    subprocess.run(['docker', 'compose', 'config', '--quiet'], cwd=REPO, check=True)
    subprocess.run(['docker', 'compose', '-f', 'docker-compose.yml', '-f', 'docker-compose.host.yml',
                    'config', '--quiet'], cwd=REPO, check=True)
    revision = '0' * 40
    output = subprocess.check_output(
        ['docker', 'compose', '-f', 'docker-compose.yml', '-f', 'infra/aws/compose.images.yml',
         'config', '--format', 'json'],
        cwd=REPO, env={**os.environ, 'DOCKERHUB_USERNAME': 'example', 'MODELFORGE_IMAGE_REVISION': revision},
    )
    services = json.loads(output)['services']
    for service, image in (('api', 'backend'), ('worker', 'backend'), ('frontend', 'frontend')):
        assert services[service]['image'] == f'docker.io/example/modelforge:{image}-sha-{revision}'
        assert 'build' not in services[service]
