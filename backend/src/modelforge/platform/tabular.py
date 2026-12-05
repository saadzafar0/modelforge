"""CSV validation, train-only preprocessing, and the portable model contract."""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelforge.models.mlp import load_checkpoint

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_ROWS = 10_000
MAX_FEATURES = 30
MAX_PREDICTION_ROWS = 1_000


class InvalidData(ValueError):
    pass


def csv_reader(content: bytes):
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise InvalidData('Upload a nonempty UTF-8 CSV of at most 10 MiB.')
    try:
        reader = csv.reader(io.StringIO(content.decode('utf-8-sig'), newline=''), strict=True)
        columns = next(reader, [])
    except (UnicodeDecodeError, csv.Error) as exc:
        raise InvalidData('The file must be a well-formed UTF-8 CSV.') from exc
    if not columns or any(not name.strip() or '\x00' in name for name in columns):
        raise InvalidData('All CSV headers must have names.')
    if len(columns) != len(set(columns)):
        raise InvalidData('CSV headers must be unique.')
    return columns, reader


def csv_rows(reader, width: int, limit: int):
    try:
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != width or any('\x00' in value for value in row):
                raise InvalidData(f'Malformed CSV row at line {reader.line_num}.')
            if len(rows) == limit:
                raise InvalidData(f'This CSV supports at most {limit:,} rows.')
            rows.append(row)
    except csv.Error as exc:
        raise InvalidData('The file must be a well-formed UTF-8 CSV.') from exc
    if not rows:
        raise InvalidData('The CSV has no records.')
    return rows


def read_dataset(content: bytes, target: str, ignored: list[str]) -> tuple[pd.DataFrame, dict]:
    columns, reader = csv_reader(content)
    if target not in columns or target in ignored or set(ignored) - set(columns):
        raise InvalidData('Choose an existing target and valid feature exclusions.')
    features = [name for name in columns if name != target and name not in ignored]
    if not 1 <= len(features) <= MAX_FEATURES:
        raise InvalidData('Include between 1 and 30 features after excluding the target and IDs.')
    rows = csv_rows(reader, len(columns), MAX_ROWS)

    frame = pd.DataFrame(rows, columns=columns)
    labels = frame[target].str.strip()
    if labels.eq('').any():
        raise InvalidData('Every row must have a target label.')
    classes = sorted(labels.unique().tolist())
    if len(classes) < 2:
        raise InvalidData('The target must contain at least two classes.')
    frame[target] = labels
    fields = []
    for name in features:
        series = frame[name].str.strip().replace('', np.nan)
        observed = series.dropna()
        if observed.empty:
            raise InvalidData(f'Feature {name!r} has no values.')
        converted = pd.to_numeric(observed, errors='coerce')
        if converted.notna().all():
            if not np.isfinite(converted.to_numpy(dtype=np.float64)).all():
                raise InvalidData(f'Feature {name!r} has a non-finite value.')
            frame[name] = pd.to_numeric(series).astype(np.float64)
            kind = 'number'
        else:
            frame[name] = series
            kind = 'category'
        fields.append({'name': name, 'type': kind})
    schema = {'target': target, 'features': fields, 'classes': classes}
    return frame, schema


def stratified_splits(labels: np.ndarray, seed: int, test: float, validation: float) -> dict:
    rows = np.arange(len(labels))
    try:
        rest, holdout = train_test_split(rows, test_size=test, random_state=seed, stratify=labels)
        train, val = train_test_split(rest, test_size=validation / (1 - test),
                                      random_state=seed, stratify=labels[rest])
    except ValueError as exc:
        raise InvalidData('Every class needs enough rows for stratified train, validation, and test splits.') from exc
    splits = {'train': train, 'validation': val, 'test': holdout}
    if any(set(labels[indexes]) != set(labels) for indexes in splits.values()):
        raise InvalidData('Every class needs examples in all three splits.')
    return splits


def prepare(frame: pd.DataFrame, schema: dict, cfg: dict, output: Path):
    names = [field['name'] for field in schema['features']]
    labels = frame[schema['target']].map({label: i for i, label in enumerate(schema['classes'])}).to_numpy(np.int64)
    splits = stratified_splits(labels, cfg['project']['seed'],
                               cfg['split']['test_fraction'], cfg['split']['validation_fraction'])
    columns = []
    numeric = [field['name'] for field in schema['features'] if field['type'] == 'number']
    categories = [field['name'] for field in schema['features'] if field['type'] == 'category']
    if numeric:
        columns.append(('numbers', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                                  StandardScaler()), numeric))
    if categories:
        columns.append(('categories', make_pipeline(
            SimpleImputer(strategy='constant', fill_value='', keep_empty_features=True),
            OneHotEncoder(handle_unknown='ignore', max_categories=32, sparse_output=False),
        ), categories))
    transform = ColumnTransformer(columns).fit(frame.iloc[splits['train']][names])
    for name, indexes in splits.items():
        matrix = transform.transform(frame.iloc[indexes][names]).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise InvalidData('Feature magnitudes exceed the numeric range supported by training.')
        np.savez_compressed(output / f'{name}.npz', X=matrix, y=labels[indexes], rows=indexes)
    joblib.dump(transform, output / 'preprocessor.joblib')
    return splits, transform.transform(frame.iloc[splits['train'][:1]][names]).shape[1]


def prediction_csv(content: bytes, schema: dict) -> list[dict]:
    columns, reader = csv_reader(content)
    fields = {field['name']: field['type'] for field in schema['features']}
    if set(columns) != set(fields):
        raise InvalidData('CSV headers must match the active model’s features.')
    rows = []
    for index, values in enumerate(csv_rows(reader, len(columns), MAX_PREDICTION_ROWS), start=1):
        row = {}
        for name, raw in zip(columns, values, strict=True):
            value = raw.strip()
            try:
                row[name] = (float(value) if fields[name] == 'number' else value) if value else None
            except ValueError as exc:
                raise InvalidData(f'Row {index}, {name!r} needs a finite number or an empty cell.') from exc
        rows.append(row)
    return rows


def normalize_rows(rows: list[dict], schema: dict) -> pd.DataFrame:
    fields = schema['features']
    names = [field['name'] for field in fields]
    expected = set(names)
    normalized = []
    for index, row in enumerate(rows, start=1):
        if set(row) != expected:
            raise InvalidData(f'Row {index} has missing or extra feature names.')
        values = {}
        for field in fields:
            name = field['name']
            value = row[name]
            if value is None:
                values[name] = np.nan
            elif field['type'] == 'number':
                try:
                    valid = type(value) in (int, float) and math.isfinite(float(value))
                except OverflowError:
                    valid = False
                if not valid:
                    raise InvalidData(f'Row {index}, {name!r} needs a finite number or null.')
                values[name] = float(value)
            elif isinstance(value, str):
                values[name] = value.strip() or np.nan
            else:
                raise InvalidData(f'Row {index}, {name!r} needs text or null.')
        normalized.append(values)
    frame = pd.DataFrame(normalized, columns=names)
    for field in fields:
        if field['type'] == 'category':
            frame[field['name']] = frame[field['name']].astype(object)
    return frame


def score(model, matrix: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        result = torch.softmax(model(torch.from_numpy(matrix.astype(np.float32, copy=False))), dim=1).numpy()
    if not np.isfinite(result).all():
        raise InvalidData('These values cannot be scored in the model’s numeric range.')
    return result


def decode_output(output: pd.DataFrame, schema: dict, legacy: bool) -> np.ndarray:
    if legacy:
        positive = output['probability_malignant'].to_numpy()
        matrix = np.column_stack((1 - positive, positive))
    else:
        matrix = output[[f'probability_{i}' for i in range(len(schema['classes']))]].to_numpy()
    if not np.isfinite(matrix).all() or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError('The model returned invalid probabilities.')
    return matrix


class CSVClassifier(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        torch.set_num_threads(1)
        self.model, _ = load_checkpoint(context.artifacts['checkpoint'])
        self.transform = joblib.load(context.artifacts['preprocessor'])

    def predict(self, context, model_input, params=None):
        matrix = score(self.model, self.transform.transform(model_input))
        return pd.DataFrame(matrix, columns=[f'probability_{i}' for i in range(matrix.shape[1])])
