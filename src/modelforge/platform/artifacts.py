"""DVC dataset revisions and the local cache of verified registry artifacts."""
from __future__ import annotations

import configparser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
import yaml

from modelforge.platform.tabular import decode_output, normalize_rows
from modelforge.utils.common import sha256, write_json


class ArtifactError(RuntimeError):
    pass


def run_dvc(root: Path, *args: str):
    env = {**os.environ, 'DVC_NO_ANALYTICS': '1'}
    try:
        subprocess.run([sys.executable, '-m', 'dvc', *args], cwd=root, env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ArtifactError(f'DVC {args[0]} failed. Check the configured remote, access, and network.') from exc


def dvc_workspace(root: Path, repo: Path):
    root.mkdir(parents=True, exist_ok=True)
    if not (root / '.dvc').exists():
        run_dvc(root, 'init', '--no-scm')
    settings = configparser.ConfigParser()
    settings.read(repo / '.dvc/config')
    settings['core']['no_scm'] = 'true'
    section = 'remote "origin"'
    if url := os.environ.get('MODELFORGE_DVC_URL'):
        settings[section] = {'url': url}
    with (root / '.dvc/config').open('w') as stream:
        settings.write(stream)
    token = os.environ.get('MODELFORGE_DAGSHUB_TOKEN')
    local = configparser.ConfigParser()
    if token and settings[section]['url'].startswith('s3://'):
        local[section] = {'access_key_id': token, 'secret_access_key': token}
    local_config = root / '.dvc/config.local'
    local_config.touch(mode=0o600, exist_ok=True)
    local_config.chmod(0o600)
    with local_config.open('w') as stream:
        local.write(stream)


def version_dataset(store, repo: Path, dataset: dict) -> str:
    root = store.root / 'dvc'
    dvc_workspace(root, repo)
    relative = Path('datasets') / f'{dataset["id"]}.csv'
    source = store.root / 'uploads' / relative.name
    target = root / relative
    target.parent.mkdir(exist_ok=True)
    if not target.exists() or sha256(target) != dataset['sha256']:
        staged = target.with_suffix('.part')
        shutil.copyfile(source, staged)
        staged.replace(target)
    if sha256(target) != dataset['sha256']:
        raise ArtifactError('The saved CSV checksum does not match the submitted revision.')
    run_dvc(root, 'add', str(relative))
    pointer = relative.with_suffix('.csv.dvc')
    run_dvc(root, 'push', str(pointer))
    return yaml.safe_load((root / pointer).read_text())['outs'][0]['md5']


def dataset_file(store, dataset: dict) -> Path:
    relative = Path('datasets') / f'{dataset["id"]}.csv'
    root = store.root / 'dvc'
    path = root / relative
    if not path.exists():
        run_dvc(root, 'pull', str(relative.with_suffix('.csv.dvc')))
    if sha256(path) != dataset['sha256']:
        raise ArtifactError('The restored CSV checksum differs from its dataset revision.')
    return path


def configure_mlflow(cfg: dict, *, track: bool = True):
    token = os.environ.get('MODELFORGE_DAGSHUB_TOKEN')
    uri = os.environ.get('MLFLOW_TRACKING_URI', cfg['tracking']['uri'])
    if not os.environ.get('MLFLOW_TRACKING_URI') and not (token or os.environ.get('MLFLOW_TRACKING_PASSWORD')):
        raise ArtifactError('Configure MODELFORGE_DAGSHUB_TOKEN before using the DagsHub registry.')
    if token:
        os.environ['MLFLOW_TRACKING_PASSWORD'] = token
    os.environ.setdefault('MLFLOW_TRACKING_USERNAME', cfg['tracking']['username'])
    os.environ.setdefault('MLFLOW_HTTP_REQUEST_TIMEOUT', '30')
    os.environ.setdefault('MLFLOW_HTTP_REQUEST_MAX_RETRIES', '2')
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if track:
        mlflow.set_experiment('ModelForge-Deliverable-2')


def model_cache(store, metadata: dict, reference: dict, check):
    destination = store.root / 'bundles' / metadata['id']
    if destination.is_dir():
        model, _ = load_cached(store, metadata)
        check(model)
        return
    with TemporaryDirectory(prefix='artifact-', dir=store.root / 'work') as work:
        workdir = Path(work)
        download = workdir / 'download'
        download.mkdir()
        src = Path(mlflow.artifacts.download_artifacts(artifact_uri=metadata['uri'], dst_path=str(download)))
        model = mlflow.pyfunc.load_model(str(src))
        check(model)
        bundle = workdir / 'verified'
        bundle.mkdir()
        src.rename(bundle / 'model')
        write_json(bundle / 'reference.json', reference)
        bundle.rename(destination)


def load_cached(store, metadata: dict):
    bundle = store.root / 'bundles' / metadata['id']
    model = mlflow.pyfunc.load_model(str(bundle / 'model'))
    reference = json.loads((bundle / 'reference.json').read_text())
    sample = normalize_rows([{field['name']: None for field in metadata['schema']['features']}],
                            metadata['schema'])
    legacy = metadata['role'] == 'benchmark'
    if legacy:
        sample = sample.fillna(0.0)
    decoded = decode_output(model.predict(sample), metadata['schema'], legacy)
    if decoded.shape != (1, len(metadata['schema']['classes'])):
        raise ArtifactError('The cached model did not pass its activation probe.')
    return model, reference


def predict_rows(model, frame: pd.DataFrame, metadata: dict):
    return decode_output(model.predict(frame), metadata['schema'], metadata['role'] == 'benchmark')
