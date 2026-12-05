"""Versioned drift windows using aggregate buckets only."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import requests

WINDOW_ROWS = 200
DRIFT_THRESHOLD = 0.20


def service_metrics() -> dict:
    prometheus = os.environ.get('MODELFORGE_PROMETHEUS_URL', 'http://127.0.0.1:9090').rstrip('/')
    route = 'route=~"/predict(/csv)?"'
    queries = {
        'requests': f'sum(increase(modelforge_http_requests_total{{{route}}}[5m]))',
        'errors': f'sum(increase(modelforge_http_requests_total{{{route},status=~"[45].."}}[5m]))',
        'p95': f'histogram_quantile(0.95, sum by (le)'
               f' (rate(modelforge_http_duration_seconds_bucket{{{route}}}[5m])))',
    }
    values = dict.fromkeys(queries)
    with requests.Session() as client:
        for name, query in queries.items():
            try:
                response = client.get(f'{prometheus}/api/v1/query', params={'query': query}, timeout=1)
                response.raise_for_status()
                series = response.json()['data']['result']
                if series:
                    value = float(series[0]['value'][1])
                    values[name] = value if math.isfinite(value) else None
            except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
                break
    count = values['requests']
    p95 = values['p95']
    return {'requests': count, 'error_rate': (values['errors'] or 0) / count if count else None,
            'p95_latency_ms': p95 * 1000 if p95 is not None else None}


def bucket_index(item: dict, value) -> int:
    if pd.isna(value):
        return item['size'] - 1
    if item['type'] == 'number':
        return int(np.searchsorted(item['buckets'], value, side='right'))
    return item['lookup'].get(value, item['size'] - 2)


def distribution(item: dict, values) -> list[int]:
    counts = [0] * item['size']
    for value in values:
        counts[bucket_index(item, value)] += 1
    return counts


def build_reference(frame: pd.DataFrame, labels: list[str], schema: dict) -> dict:
    items = []
    for field in schema['features']:
        values = frame[field['name']]
        observed = values.dropna()
        if field['type'] == 'number':
            buckets = sorted(set(float(value) for value in observed.quantile(np.arange(1, 10) / 10).dropna()))
        else:
            buckets = observed.value_counts().head(20).index.tolist()
        items.append({'name': field['name'], 'feature': True, 'type': field['type'], 'buckets': buckets,
                      'size': len(buckets) + 2})
    items.append({'name': 'Predicted class', 'feature': False, 'type': 'category', 'buckets': schema['classes'],
                  'size': len(schema['classes']) + 2})
    for item in items:
        item['lookup'] = {value: index for index, value in enumerate(item['buckets'])} if item['type'] == 'category' else {}
        values = frame[item['name']] if item['feature'] else labels
        item['counts'] = distribution(item, values)
    return {'rows': len(frame), 'items': items}


def observe(store, activation_id: int, reference: dict, frame: pd.DataFrame, labels: list[str]) -> None:
    items = reference['items']
    with store.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        saved = conn.execute('SELECT * FROM drift WHERE activation_id=?', (activation_id,)).fetchone()
        rows = saved['rows'] if saved else 0
        partial = json.loads(saved['partial']) if saved else [[0] * item['size'] for item in items]
        completed = saved['completed'] if saved else None
        offset = 0
        while offset < len(frame):
            length = min(WINDOW_ROWS - rows, len(frame) - offset)
            for item, counts in zip(items, partial, strict=True):
                values = frame[item['name']].iloc[offset:offset + length] if item['feature'] else labels[offset:offset + length]
                for index, count in enumerate(distribution(item, values)):
                    counts[index] += count
            rows += length
            offset += length
            if rows == WINDOW_ROWS:
                results = []
                for item, counts in zip(items, partial, strict=True):
                    distance = sum(abs(current / rows - original / reference['rows'])
                                   for current, original in zip(counts, item['counts'], strict=True)) / 2
                    results.append({'name': item['name'], 'kind': 'feature' if item['feature'] else 'prediction',
                                    'distance': round(distance, 4), 'alert': bool(distance >= DRIFT_THRESHOLD)})
                completed = json.dumps(results)
                rows = 0
                partial = [[0] * item['size'] for item in items]
        conn.execute('INSERT INTO drift VALUES (?, ?, ?, ?) ON CONFLICT(activation_id) DO UPDATE '
                     'SET rows=excluded.rows, partial=excluded.partial, completed=excluded.completed',
                     (activation_id, rows, json.dumps(partial), completed))


def snapshot(store, activation_id: int | None) -> dict:
    saved = store.one('SELECT * FROM drift WHERE activation_id=?', activation_id)
    return {'window_rows': WINDOW_ROWS, 'threshold': DRIFT_THRESHOLD,
            'collected': saved['rows'] if saved else 0, 'results': saved['completed'] if saved else None}
