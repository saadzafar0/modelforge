"""Sequential CPU training and registry verification, outside the HTTP process."""
from __future__ import annotations

import fcntl
import json
import logging
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory
import time

import mlflow
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from modelforge.models.mlp import load_checkpoint
from modelforge.platform.artifacts import (
    ArtifactError, configure_mlflow, dataset_file, dvc_workspace, model_cache, predict_rows,
    run_dvc, version_dataset,
)
from modelforge.platform.monitoring import build_reference
from modelforge.platform.state import Store
from modelforge.platform.tabular import CSVClassifier, InvalidData, prepare, read_dataset, score
from modelforge.training.runner import create_study, log_history, sample_architecture, select_trial, train_one
from modelforge.utils.common import config, read_json, write_json

LOG = logging.getLogger(__name__)


def verify(model, frame, expected, metadata):
    predictions = predict_rows(model, frame, metadata)
    if predictions.shape != expected.shape or not np.allclose(predictions, expected, rtol=1e-5, atol=1e-6):
        raise ArtifactError('Registry predictions differ from the locally evaluated artifact.')


def benchmark(store: Store, repo: Path, cfg: dict):
    if store.active():
        return
    configure_mlflow(cfg, track=False)
    root = store.root / 'benchmark'
    dvc_workspace(root, repo)
    for name in ('dvc.yaml', 'dvc.lock'):
        shutil.copyfile(repo / name, root / name)
    run_dvc(root, 'pull', 'data/raw', 'data/processed', 'models/nas')
    saved = read_json(repo / 'reports/tracking/registry.json')
    features = read_json(root / 'data/processed/features.json')
    metadata = {
        'id': 'wdbc-v1', 'job_id': None, 'role': 'benchmark', 'uri': saved['model_uri'],
        'metrics': read_json(repo / 'reports/metrics/nas.json'),
        'schema': {'target': 'diagnosis', 'classes': ['benign', 'malignant'],
                   'features': [{'name': name, 'type': 'number'} for name in features]},
    }
    raw = pd.read_csv(root / 'data/raw/dataset.csv', dtype={'id': str}).set_index('id')
    with np.load(root / 'data/processed/train.npz') as train:
        training_rows = raw.loc[train['ids'], features]
        checkpoint, _ = load_checkpoint(root / 'models/nas/checkpoint.pt')
        distributions = score(checkpoint, train['X'])
    labels = [metadata['schema']['classes'][index] for index in distributions.argmax(axis=1)]
    reference = build_reference(training_rows, labels, metadata['schema'])
    test = pd.read_csv(root / 'data/processed/test_features.csv')
    with np.load(root / 'data/processed/test.npz') as data:
        expected = score(checkpoint, data['X'])
        targets = data['y']
    if accuracy_score(targets, expected.argmax(axis=1)) != metadata['metrics']['test_accuracy']:
        raise ArtifactError('Benchmark checkpoint failed its recorded accuracy check.')
    model_cache(store, metadata, reference, lambda model: verify(model, test, expected, metadata))
    with store.connect() as conn:
        store.insert_model(conn, metadata)
    store.activate(metadata['id'], initial=True)


def progress(store: Store, job: dict, stage: str, **extra):
    store.write('UPDATE jobs SET progress=? WHERE id=?', json.dumps({'stage': stage, **extra}), job['id'])


def fit(cfg: dict, work: Path, path: Path, architecture: dict, trial=None) -> dict:
    history = []
    try:
        result = train_one(architecture, path, history, trial, settings_override=cfg, data_dir=work)
    except optuna.TrialPruned:
        log_history(mlflow.active_run().info.run_id, history)
        mlflow.set_tag('trial_state', 'PRUNED')
        raise
    log_history(mlflow.active_run().info.run_id, history)
    mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, (int, float))})
    mlflow.set_tag('trial_state', 'COMPLETE')
    return result


def evaluate_and_register(store, dataset, job, cfg, work, checkpoint, summary, frames, schema, role):
    model, _ = load_checkpoint(checkpoint)
    classes = schema['classes']
    with np.load(work / 'test.npz') as test:
        inputs = test['X']
        target = test['y']
    expected = score(model, inputs)
    chosen = expected.argmax(axis=1)
    sample = inputs[:1]
    for _ in range(cfg['evaluation']['latency_warmups']):
        score(model, sample)
    timings = []
    for _ in range(cfg['evaluation']['latency_repeats']):
        start = time.perf_counter_ns()
        score(model, sample)
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
    metrics = {
        'test_accuracy': float(accuracy_score(target, chosen)),
        'test_macro_f1': float(f1_score(target, chosen, average='macro', zero_division=0)),
        'validation_macro_f1': summary['validation_macro_f1'],
        'parameter_count': summary['parameter_count'],
        'checkpoint_size_bytes': checkpoint.stat().st_size,
        'inference_latency_median_ms': float(np.median(timings)),
        'test_rows': len(target),
        'confusion_matrix': confusion_matrix(target, chosen, labels=range(len(classes))).tolist(),
    }
    mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    mlflow.log_dict(metrics, 'evaluation/metrics.json')
    report = classification_report(target, chosen, labels=range(len(classes)), output_dict=True, zero_division=0)
    mlflow.log_dict({'classes': classes, 'metrics': report}, 'evaluation/classification.json')
    signature = ModelSignature(
        inputs=Schema([ColSpec('double' if field['type'] == 'number' else 'string', field['name'])
                       for field in schema['features']]),
        outputs=Schema([ColSpec('float', f'probability_{index}') for index in range(len(classes))]),
    )
    package = Path(__file__).resolve().parents[1]
    logged = mlflow.pyfunc.log_model(
        'model', python_model=CSVClassifier(), signature=signature,
        artifacts={'checkpoint': str(checkpoint), 'preprocessor': str(work / 'preprocessor.joblib'),
                   'schema': str(work / 'schema.json')},
        code_paths=[str(package)],
        pip_requirements=['--extra-index-url https://download.pytorch.org/whl/cpu', 'torch==2.5.1+cpu',
                          'scikit-learn==1.6.1', 'numpy==1.26.4', 'pandas==2.2.3', 'mlflow==2.22.0'],
    )
    registered = mlflow.register_model(logged.model_uri, f'ModelForge-CSV-{dataset["series_id"]}-{role}')
    metadata = {'id': f'{job["id"]}-{role}', 'job_id': job['id'], 'schema': schema, 'role': role,
                'metrics': metrics, 'uri': f'models:/{registered.name}/{registered.version}'}
    with np.load(work / 'train.npz') as train:
        train_predictions = score(model, train['X']).argmax(axis=1)
    reference = build_reference(frames['train'], [classes[index] for index in train_predictions], schema)
    model_cache(store, metadata, reference, lambda candidate: verify(candidate, frames['test'], expected, metadata))
    return metadata


def train_job(store: Store, job: dict, cfg: dict):
    dataset = store.one('SELECT * FROM datasets WHERE id=?', job['dataset_id'])
    frame, schema = read_dataset(dataset_file(store, dataset).read_bytes(),
                                 dataset['schema']['target'], dataset['ignored'])
    configure_mlflow(cfg)
    cfg = {**cfg, 'search': {**cfg['search'], 'trials': job['trials']}}
    with TemporaryDirectory(prefix=f'job-{job["id"]}-', dir=store.root / 'work') as temporary:
        work = Path(temporary)
        progress(store, job, 'preprocessing')
        splits, input_size = prepare(frame, schema, cfg, work)
        write_json(work / 'schema.json', schema)
        features = [field['name'] for field in schema['features']]
        frames = {key: frame.iloc[indexes][features] for key, indexes in splits.items()}
        shape = {'input_size': input_size, 'output_size': len(schema['classes'])}
        tags = {'dataset_id': dataset['id'], 'dataset_sha256': dataset['sha256'],
                'dvc_hash': dataset['dvc_hash'], 'job_id': job['id']}
        models = []
        for role in ('baseline', 'nas'):
            progress(store, job, role)
            with mlflow.start_run(run_name=f'{job["id"]}-{role}', tags={**tags, 'role': role}):
                mlflow.log_dict({key: cfg[key] for key in ('project', 'split', 'baseline', 'training', 'search', 'evaluation')},
                                'reproduction/config.json')
                mlflow.log_dict({key: index.tolist() for key, index in splits.items()}, 'reproduction/splits.json')
                mlflow.log_artifact(str(store.root / 'dvc/datasets' / f'{dataset["id"]}.csv.dvc'),
                                    artifact_path='reproduction')
                if role == 'baseline':
                    checkpoint = work / 'baseline.pt'
                    architecture = {**shape, **cfg['baseline']}
                    mlflow.log_dict(architecture, 'architecture.json')
                    summary = fit(cfg, work, checkpoint, architecture)
                else:
                    checkpoint, summary = search(store, job, cfg, work, shape, tags)
                progress(store, job, f'verifying {role}')
                models.append(evaluate_and_register(store, dataset, job, cfg, work, checkpoint, summary,
                                                    frames, schema, role))
        recommended = min(models, key=lambda model: (-model['metrics']['validation_macro_f1'],
                                                      model['metrics']['parameter_count'], model['role']))
        store.finish_training(job['id'], models, recommended['id'])


def search(store, job, cfg, work, shape, tags):
    study = create_study(cfg)
    results = []

    def objective(trial):
        progress(store, job, 'nas', trial=trial.number + 1, trials=job['trials'])
        architecture = sample_architecture(trial, cfg['search'], shape['input_size'])
        architecture['output_size'] = shape['output_size']
        with mlflow.start_run(run_name=f'trial-{trial.number:02d}', nested=True, tags=tags):
            mlflow.log_params(trial.params)
            mlflow.log_dict(architecture, 'architecture.json')
            result = fit(cfg, work, work / f'trial-{trial.number}.pt', architecture, trial)
            results.append({**result, 'trial': trial.number})
            return result['validation_macro_f1']

    study.optimize(objective, n_trials=job['trials'], n_jobs=1)
    selected = select_trial(results)
    mlflow.log_dict(selected, 'selected_trial.json')
    mlflow.log_dict({'trials': [{'number': t.number, 'state': t.state.name, 'score': t.value}
                               for t in study.trials]}, 'trials.json')
    return work / f'trial-{selected["trial"]}.pt', selected


def failure_message(exc: Exception) -> str:
    if isinstance(exc, (ArtifactError, InvalidData)):
        return str(exc)
    return f'{type(exc).__name__} while processing the work item. Check DagsHub access and the worker logs.'


def process_one(store: Store, repo: Path, cfg: dict) -> bool:
    claimed = store.claim()
    if claimed is None:
        return False
    table, item = claimed
    try:
        if table == 'datasets':
            digest = version_dataset(store, repo, item)
            store.write("UPDATE datasets SET status='ready', dvc_hash=?, error=NULL WHERE id=?", digest, item['id'])
            try:
                (store.root / 'uploads' / f'{item["id"]}.csv').unlink(missing_ok=True)
            except OSError:
                LOG.warning('Could not remove the staging copy of dataset %s.', item['id'])
        else:
            train_job(store, item, cfg)
    except Exception as exc:
        LOG.error('%s %s failed: %s', table, item['id'], failure_message(exc))
        store.write(f"UPDATE {table} SET status='failed', error=? WHERE id=?", failure_message(exc), item['id'])
    return True


def main():
    logging.basicConfig(level=logging.INFO)
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    store = Store(Path(os.environ.get('MODELFORGE_STATE_DIR', '.modelforge')).resolve())
    repo = Path.cwd()
    cfg = config()
    with (store.root / 'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store.recover()
        if os.environ.get('MODELFORGE_BOOTSTRAP', '1') == '1':
            try:
                benchmark(store, repo, cfg)
                store.write("DELETE FROM system WHERE name='bootstrap_error'")
            except Exception as exc:
                reason = failure_message(exc)
                LOG.error('Benchmark initialization failed: %s', reason)
                store.write("INSERT OR REPLACE INTO system VALUES ('bootstrap_error', ?)", reason)
        while not stopping:
            if not process_one(store, repo, cfg):
                time.sleep(1)


if __name__ == '__main__':
    main()
