"""Local dashboard for the ModelForge REST API."""
from __future__ import annotations

import csv
import io
import math
import os

import requests
import streamlit as st

API = os.environ.get('MODELFORGE_API_URL', 'http://127.0.0.1:8000')
PROMETHEUS = os.environ.get('MODELFORGE_PROMETHEUS_URL', 'http://127.0.0.1:9090')
st.set_page_config(page_title='ModelForge', layout='wide')


def api(method, path, *, show_error=True, **kwargs):
    try:
        response = requests.request(method, f'{API}{path}', timeout=45, **kwargs)
        result = response.json()
        if response.ok:
            return result
        if show_error:
            st.error(result.get('detail', f'API request failed ({response.status_code}).'))
    except (requests.RequestException, ValueError):
        if show_error:
            st.error('The ModelForge API is unavailable. Check the local services.')
    return None


def revision_name(item):
    return f'{item["name"]} · {item["id"][:8]}'


def upload_tab():
    st.header('Dataset versions')
    datasets = api('GET', '/datasets') or []
    upload = st.file_uploader('Labeled CSV', type='csv')
    if upload is not None and upload.size > 10 * 1024 * 1024:
        st.error('CSV uploads are limited to 10 MiB.')
    elif upload is not None:
        try:
            headers = next(csv.reader(io.StringIO(upload.getvalue().decode('utf-8-sig'))), [])
        except (UnicodeDecodeError, csv.Error):
            headers = []
        if headers and len(headers) == len(set(headers)):
            with st.form('dataset'):
                name = st.text_input('Dataset name', value=upload.name.removesuffix('.csv'))
                target = st.selectbox('Target column', headers)
                ignored = st.multiselect('Exclude columns such as record IDs', headers)
                prior = st.selectbox('Add a version to an existing dataset', [None, *datasets],
                                     format_func=lambda value: revision_name(value) if value else 'Create a dataset')
                st.caption('The selected CSV will be versioned in the configured DagsHub repository.')
                if st.form_submit_button('Validate and upload', type='primary'):
                    query = [('target', target), ('name', name), *[('ignore', field) for field in ignored]]
                    if prior:
                        query.append(('existing_dataset_id', prior['id']))
                    if api('POST', '/datasets', data=upload.getvalue(), params=query,
                           headers={'Content-Type': 'text/csv'}):
                        st.rerun()
        else:
            st.error('Choose a UTF-8 CSV with unique column headers.')
    dataset_status()


@st.fragment(run_every='5s')
def dataset_status():
    versions = api('GET', '/datasets') or []
    if versions:
        st.dataframe([{'Dataset': row['name'], 'Revision': row['id'][:8], 'Status': row['status'],
                       'Rows': row['rows'], 'DVC hash': row['dvc_hash'], 'Error': row['error']} for row in versions],
                     hide_index=True, width='stretch')
        for row in versions:
            if row['status'] == 'failed' and st.button(f'Retry {revision_name(row)}', key=f'retry-{row["id"]}'):
                if api('POST', f'/datasets/{row["id"]}/retry'):
                    st.rerun()


def matching_revisions(original, revisions):
    return [item for item in revisions if item['status'] == 'ready' and
            item['series_id'] == original['series_id'] and item['schema'] == original['schema']]


@st.fragment(run_every='5s')
def training_tab():
    st.header('Training jobs')
    versions = api('GET', '/datasets') or []
    jobs = api('GET', '/jobs') or []
    ready = {row['id']: row for row in versions if row['status'] == 'ready'}
    if ready:
        revision = st.selectbox('Dataset revision', list(ready), format_func=lambda key: revision_name(ready[key]))
        compatible = {item['id'] for item in matching_revisions(ready[revision], versions)}
        prior = st.selectbox('Training mode', [None, *[job['id'] for job in jobs if job['status'] == 'succeeded'
                                                       and job['dataset_id'] in compatible]],
                             format_func=lambda key: f'Retrain job {key[:8]}' if key else 'New training run')
        trials = st.number_input('NAS trials', min_value=1, max_value=15, value=10)
        if st.button('Queue training', type='primary') and api(
            'POST', '/jobs', json={'dataset_id': revision, 'trials': trials, 'retrain_of': prior},
        ):
            st.rerun()
    else:
        st.info('Upload a dataset and wait for DVC versioning before training.')
    if jobs:
        names = {item['id']: item['name'] for item in versions}
        st.dataframe([{'Job': row['id'][:8], 'Dataset': names.get(row['dataset_id'], row['dataset_id']),
                       'Status': row['status'], 'Stage': row['progress'].get('stage', ''),
                       'Trial': row['progress'].get('trial'), 'Trials': row['trials'], 'Error': row['error']}
                      for row in jobs], hide_index=True, width='stretch')


def models_tab():
    st.header('Model comparison')
    models = api('GET', '/models') or []
    jobs = api('GET', '/jobs') or []
    active = api('GET', '/models/active', show_error=False)
    if active:
        st.write(f'Active model {active["uri"]}')
        if st.button('Restore previous model') and api('POST', '/models/rollback'):
            st.rerun()
    else:
        st.info('Waiting for a verified model.')
    if not models:
        return
    recommended = {job['recommended_model'] for job in jobs}
    runs = list(dict.fromkeys(model['job_id'] for model in models))
    run = st.selectbox('Compare models from', runs,
                       format_func=lambda key: f'Training job {key[:8]}' if key else 'Wisconsin benchmark')
    candidates = {model['id']: model for model in models if model['job_id'] == run}
    st.dataframe([{'Model': model['role'], 'Recommended': model['id'] in recommended,
                   'Validation macro F1': model['metrics'].get('validation_macro_f1'),
                   'Test macro F1': model['metrics']['test_macro_f1'],
                   'Test accuracy': model['metrics']['test_accuracy'],
                   'Latency (ms)': model['metrics']['inference_latency_median_ms'],
                   'Parameters': model['metrics']['parameter_count'],
                   'Checkpoint (bytes)': model['metrics']['checkpoint_size_bytes']}
                  for model in candidates.values()], hide_index=True, width='stretch')
    choice = st.selectbox('Inspect a registered model', list(candidates), format_func=lambda key: candidates[key]['uri'])
    model = candidates[choice]
    if matrix := model['metrics'].get('confusion_matrix'):
        labels = model['schema']['classes']
        with st.expander('Confusion matrix'):
            st.caption('Rows are actual classes and columns are predicted classes.')
            st.dataframe(matrix, hide_index=True, column_config={str(i): label for i, label in enumerate(labels)})
            st.write('Class order', ', '.join(labels))
    if (not active or active['id'] != choice) and st.button('Activate this model', type='primary'):
        if api('POST', f'/models/{choice}/activate'):
            st.rerun()


def prediction_csv(content, fields):
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
    expected = {field['name'] for field in fields}
    if not reader.fieldnames or set(reader.fieldnames) != expected or len(reader.fieldnames) != len(expected):
        raise ValueError('CSV headers must match the active model’s features.')
    rows = []
    for item in reader:
        if len(rows) == 1000 or None in item or any(value is None for value in item.values()):
            raise ValueError('Use up to 1,000 complete CSV rows.')
        row = {}
        for field in fields:
            name = field['name']
            value = item[name].strip()
            row[name] = (float(value) if field['type'] == 'number' else value) if value else None
            if isinstance(row[name], float) and not math.isfinite(row[name]):
                raise ValueError(f'Use a finite value for {name}.')
        rows.append(row)
    return rows


def prediction_tab():
    st.header('Predictions')
    active = api('GET', '/models/active', show_error=False)
    if not active:
        api('GET', '/health')
        return
    st.caption(active['uri'])
    fields = active['schema']['features']
    single, batch = st.tabs(['Single row', 'CSV batch'])
    with single, st.form(f'prediction-{active["id"]}'):
        columns = st.columns(3)
        row = {}
        for index, field in enumerate(fields):
            name = field['name']
            key = f'predict-{active["id"]}-{index}'
            with columns[index % 3]:
                row[name] = (st.number_input(name, value=None, key=key) if field['type'] == 'number'
                             else st.text_input(name, key=key) or None)
        if st.form_submit_button('Predict', type='primary'):
            result = api('POST', '/predict', json={'rows': [row]})
            if result:
                predicted = result['predictions'][0]
                st.subheader(predicted['label'])
                st.bar_chart(predicted['probabilities'])
    with batch:
        upload = st.file_uploader('Prediction CSV', type='csv', key='prediction-csv')
        if upload is not None and st.button('Predict CSV rows'):
            try:
                rows = prediction_csv(upload.getvalue(), fields)
            except (ValueError, csv.Error) as exc:
                st.error(str(exc))
            else:
                result = api('POST', '/predict', json={'rows': rows})
                if result:
                    st.dataframe([{'Prediction': entry['label'], **entry['probabilities']} for entry in result['predictions']],
                                 hide_index=True, width='stretch')


def prometheus(query):
    try:
        response = requests.get(f'{PROMETHEUS}/api/v1/query', params={'query': query}, timeout=5)
        response.raise_for_status()
        results = response.json()['data']['result']
        if results:
            value = float(results[0]['value'][1])
            return value if math.isfinite(value) else None
    except (requests.RequestException, KeyError, ValueError):
        return None
    return None


@st.fragment(run_every='10s')
def monitoring_tab():
    st.header('Monitoring')
    health = api('GET', '/health', show_error=False)
    st.write(f'Serving {health["model_uri"]}' if health else 'Prediction service is unready.')
    count = prometheus('sum(increase(modelforge_http_requests_total{route="/predict"}[5m]))')
    errors = prometheus('sum(increase(modelforge_http_requests_total{route="/predict",status=~"[45].."}[5m]))')
    p95 = prometheus('histogram_quantile(0.95, sum by (le) (rate(modelforge_http_duration_seconds_bucket{route="/predict"}[5m])))')
    cols = st.columns(3)
    cols[0].metric('Requests · 5 min', '—' if count is None else f'{count:.0f}')
    cols[1].metric('Error rate · 5 min', '—' if not count else f'{(errors or 0) / count:.1%}')
    cols[2].metric('p95 latency · 5 min', '—' if p95 is None else f'{p95 * 1000:.1f} ms')
    drift = api('GET', '/monitoring')
    if drift and drift['model_id']:
        st.subheader('Prediction and feature drift')
        st.caption(f'{drift["collected"]} of {drift["window_rows"]} predictions in the current window.')
        if drift['results']:
            st.dataframe(drift['results'], hide_index=True, width='stretch')
            if any(result['alert'] for result in drift['results']):
                st.warning('Drift detected. Upload current labeled data and queue a retraining job.')
                active = api('GET', '/models/active', show_error=False)
                completed = api('GET', '/jobs', show_error=False) or []
                previous = next((item for item in completed if active and item['id'] == active['job_id']), None)
                revisions = api('GET', '/datasets', show_error=False) or []
                original = next((item for item in revisions if previous and item['id'] == previous['dataset_id']), None)
                eligible = matching_revisions(original, revisions) if original else []
                if eligible:
                    selected = st.selectbox('Labeled revision for retraining', eligible, format_func=revision_name)
                    if st.button('Queue retraining', type='primary'):
                        if api('POST', '/jobs', json={'dataset_id': selected['id'], 'trials': previous['trials'],
                                                     'retrain_of': previous['id']}):
                            st.success('Retraining queued. Progress is available under Training.')


st.title('ModelForge')
st.navigation([
    st.Page(upload_tab, title='Datasets'),
    st.Page(training_tab, title='Training'),
    st.Page(models_tab, title='Models'),
    st.Page(prediction_tab, title='Predictions'),
    st.Page(monitoring_tab, title='Monitoring'),
]).run()
