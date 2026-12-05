"""Durable jobs, immutable model records, and the local activation history."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3

JSON_COLUMNS = {'schema', 'ignored', 'metrics', 'progress', 'partial', 'completed'}

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY, series_id TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL,
    sha256 TEXT NOT NULL, schema TEXT NOT NULL, ignored TEXT NOT NULL, rows INTEGER NOT NULL,
    dvc_hash TEXT, error TEXT, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id),
    status TEXT NOT NULL, trials INTEGER NOT NULL, retrain_of TEXT REFERENCES jobs(id),
    progress TEXT NOT NULL DEFAULT '{}', recommended_model TEXT, error TEXT,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY, job_id TEXT REFERENCES jobs(id), role TEXT NOT NULL, uri TEXT NOT NULL,
    schema TEXT NOT NULL, metrics TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS activations (
    id INTEGER PRIMARY KEY, model_id TEXT NOT NULL REFERENCES models(id),
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS drift (
    activation_id INTEGER PRIMARY KEY REFERENCES activations(id), rows INTEGER NOT NULL,
    partial TEXT NOT NULL, completed TEXT
);
CREATE TABLE IF NOT EXISTS system (
    name TEXT PRIMARY KEY, value TEXT
);
"""


def decode(row):
    if row is None:
        return None
    return {key: json.loads(value) if key in JSON_COLUMNS and value is not None else value
            for key, value in dict(row).items()}


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        for folder in ('uploads', 'bundles', 'work'):
            (self.root / folder).mkdir(exist_ok=True)
        with self.connect() as conn:
            conn.execute('PRAGMA journal_mode=WAL')
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.root / 'platform.sqlite', timeout=15)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA foreign_keys=ON')
            with conn:
                yield conn

    def one(self, sql: str, *args):
        with self.connect() as conn:
            return decode(conn.execute(sql, args).fetchone())

    def all(self, sql: str, *args):
        with self.connect() as conn:
            return [decode(row) for row in conn.execute(sql, args)]

    def write(self, sql: str, *args) -> int:
        with self.connect() as conn:
            return conn.execute(sql, args).rowcount

    def active(self):
        return self.one('SELECT models.*, activations.id AS activation_id FROM activations '
                        'JOIN models ON models.id = activations.model_id ORDER BY activations.id DESC LIMIT 1')

    def activate(self, model_id: str, *, initial: bool = False):
        with self.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            prior = conn.execute('SELECT model_id FROM activations ORDER BY id DESC LIMIT 1').fetchone()
            if prior is None or (not initial and prior['model_id'] != model_id):
                conn.execute('INSERT INTO activations (model_id) VALUES (?)', (model_id,))

    def claim(self):
        with self.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            for table, waiting, running in (('datasets', 'pending', 'versioning'), ('jobs', 'queued', 'running')):
                row = conn.execute(f'SELECT * FROM {table} WHERE status = ? ORDER BY rowid LIMIT 1',
                                   (waiting,)).fetchone()
                if row:
                    conn.execute(f'UPDATE {table} SET status = ? WHERE id = ?', (running, row['id']))
                    return table, decode(row)
        return None

    def recover(self):
        message = 'Worker stopped before completion. Retry to start a new attempt.'
        self.write("UPDATE jobs SET status='failed', error=? WHERE status='running'", message)
        self.write("UPDATE datasets SET status='failed', error=? WHERE status='versioning'", message)

    def finish_training(self, job_id: str, models: list[dict], recommended: str):
        with self.connect() as conn:
            for model in models:
                self.insert_model(conn, model)
            conn.execute("UPDATE jobs SET status='succeeded', progress=?, recommended_model=? WHERE id=?",
                         (json.dumps({'stage': 'complete'}), recommended, job_id))

    @staticmethod
    def insert_model(conn, model: dict):
        conn.execute('INSERT OR IGNORE INTO models (id, job_id, role, uri, schema, metrics) VALUES (?, ?, ?, ?, ?, ?)',
                     (model['id'], model['job_id'], model['role'], model['uri'],
                      json.dumps(model['schema'], allow_nan=False), json.dumps(model['metrics'], allow_nan=False)))
