"""Prediction logic shared by the Streamlit app and the test suite.

The functions here contain no Streamlit code so that preprocessing, validation,
configuration loading, artifact loading and prediction can each be tested on
their own. Behaviour matches the Stage 2 app: John's AutoML path lowercases and
collapses whitespace before the saved TF-IDF vectorizer's ``transform()``; the
Hugging Face path passes the raw message to the pinned pipeline.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / 'model_config.json'
BASELINE_DIR = ROOT / 'john_baseline'
MODEL_FILE = 'emotion_automl_model.joblib'
VECTORIZER_FILE = 'tfidf_vectorizer.joblib'
MAPPING_FILE = 'label_mapping.json'
MAX_INPUT_CHARS = 5000
REQUIRED_CONFIG_KEYS = ('model_id', 'revision', 'labels')


class PredictionError(Exception):
    """Base class; ``str(exc)`` is written to be shown to the app user."""


class InvalidInputError(PredictionError, ValueError):
    pass


class ConfigError(PredictionError):
    pass


class ArtifactError(PredictionError):
    pass


class ModelLoadError(PredictionError):
    pass


class UnexpectedOutputError(PredictionError):
    pass


def clean_text(text: str) -> str:
    """Lowercase and collapse whitespace (unchanged from the Stage 2 app)."""
    return re.sub(r'\s+', ' ', text.lower()).strip()


def validate_text(text: Any, max_chars: int = MAX_INPUT_CHARS) -> str:
    """Return ``text`` unchanged if it is usable input, otherwise raise InvalidInputError."""
    if not isinstance(text, str):
        raise InvalidInputError(f'Input must be text, not {type(text).__name__}.')
    if not text.strip():
        raise InvalidInputError('Please enter a message first.')
    if len(text) > max_chars:
        raise InvalidInputError(f'Message is too long ({len(text):,} characters; limit {max_chars:,}).')
    return text


def load_config(path: Path | None = None) -> dict:
    """Load and validate model_config.json."""
    path = Path(path or CONFIG_PATH)
    try:
        config = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise ConfigError(f'Model configuration file is missing: {path.name}') from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f'Model configuration file {path.name} is not valid JSON: {exc.msg} (line {exc.lineno}).') from None
    if not isinstance(config, dict):
        raise ConfigError(f'Model configuration file {path.name} must contain a JSON object.')
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ConfigError(f'Model configuration is missing required keys: {", ".join(missing)}')
    if not isinstance(config['model_id'], str) or not config['model_id'].strip():
        raise ConfigError('Model configuration "model_id" must be a non-empty string.')
    # The revision must be a full commit hash so the Hugging Face weights cannot change silently.
    if not isinstance(config['revision'], str) or not re.fullmatch(r'[0-9a-f]{40}', config['revision']):
        raise ConfigError('Model configuration "revision" must be a 40-character commit hash.')
    labels = config['labels']
    if (not isinstance(labels, list) or not labels or
            not all(isinstance(l, str) and l.strip() for l in labels) or len(set(labels)) != len(labels)):
        raise ConfigError('Model configuration "labels" must be a non-empty list of unique label names.')
    return config


def load_automl_artifacts(baseline_dir: Path | None = None, labels: list[str] | None = None):
    """Load John's model, fitted vectorizer and label mapping, checking each one."""
    import joblib

    baseline_dir = Path(baseline_dir or BASELINE_DIR)
    for name in (MODEL_FILE, VECTORIZER_FILE, MAPPING_FILE):
        if not (baseline_dir / name).is_file():
            raise ArtifactError(f'A required model file is missing: {name}')
    loaded = {}
    for name in (MODEL_FILE, VECTORIZER_FILE):
        try:
            loaded[name] = joblib.load(baseline_dir / name)
        except Exception as exc:
            raise ArtifactError(f'Could not load {name}; the file may be corrupted or was saved with '
                                f'incompatible library versions ({type(exc).__name__}: {exc}).') from exc
    model, vectorizer = loaded[MODEL_FILE], loaded[VECTORIZER_FILE]
    if not callable(getattr(model, 'predict', None)):
        raise ArtifactError(f'{MODEL_FILE} does not contain a model with a predict() method.')
    if not callable(getattr(vectorizer, 'transform', None)) or not hasattr(vectorizer, 'vocabulary_'):
        raise ArtifactError(f'{VECTORIZER_FILE} does not contain a fitted vectorizer.')
    try:
        mapping = json.loads((baseline_dir / MAPPING_FILE).read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f'{MAPPING_FILE} is not valid JSON: {exc.msg}.') from None
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(v, str) for v in mapping.values()):
        raise ArtifactError(f'{MAPPING_FILE} must map label IDs to label names.')
    if labels is not None and {v.lower() for v in mapping.values()} != set(labels):
        raise ArtifactError(f'{MAPPING_FILE} labels do not match the labels in model_config.json.')
    return model, vectorizer, mapping


def predict_automl(text: Any, model, vectorizer, mapping: dict, labels: list[str]) -> dict:
    """Predict with John's AutoML model using the existing fitted vectorizer."""
    validate_text(text)
    features = vectorizer.transform([clean_text(text)])
    raw = model.predict(features)
    try:
        pred = int(raw[0])
    except (TypeError, ValueError, IndexError) as exc:
        raise UnexpectedOutputError(f'The AutoML model returned an unexpected prediction: {raw!r}') from exc
    if str(pred) not in mapping:
        raise UnexpectedOutputError(f'The AutoML model predicted unknown label ID {pred}.')
    label = mapping[str(pred)].lower()
    if label not in labels:
        raise UnexpectedOutputError(f'The AutoML model predicted unsupported label "{label}".')
    return {'label': label, 'score': None}


def load_hf_classifier(config: dict, pipeline_factory: Callable | None = None):
    """Create the pinned Hugging Face pipeline; failures become ModelLoadError."""
    if pipeline_factory is None:
        from transformers import pipeline as pipeline_factory
    try:
        return pipeline_factory('text-classification', model=config['model_id'], revision=config['revision'])
    except Exception as exc:
        raise ModelLoadError(f'Could not load Hugging Face model {config["model_id"]} at revision '
                             f'{config["revision"][:7]}. Check the internet connection or the local '
                             f'Hugging Face cache ({type(exc).__name__}: {exc}).') from exc


def parse_hf_output(output: Any, labels: list[str]) -> dict:
    """Validate a text-classification pipeline result and return {'label', 'score'}."""
    if not isinstance(output, list) or not output or not isinstance(output[0], dict):
        raise UnexpectedOutputError(f'The Hugging Face model returned an unexpected result: {output!r}')
    first = output[0]
    if 'label' not in first or 'score' not in first:
        raise UnexpectedOutputError(f'The Hugging Face result is missing "label" or "score": {first!r}')
    label = str(first['label']).strip().lower()
    if label not in labels:
        raise UnexpectedOutputError(f'The Hugging Face model predicted unsupported label "{label}".')
    try:
        score = float(first['score'])
    except (TypeError, ValueError):
        raise UnexpectedOutputError(f'The Hugging Face score is not a number: {first["score"]!r}') from None
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise UnexpectedOutputError(f'The Hugging Face score {score} is outside the range 0 to 1.')
    return {'label': label, 'score': score}


def predict_hf(text: Any, classifier, labels: list[str]) -> dict:
    """Predict with the Hugging Face pipeline on the raw message."""
    validate_text(text)
    return parse_hf_output(classifier(text, truncation=True), labels)
