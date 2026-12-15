"""Shared fixtures.

Unit tests use the ``tiny_artifacts`` and ``fake_hf`` fixtures below. They are stand-ins that make
the code paths fast and deterministic; they say nothing about the quality of the real models.
Tests that use John's real artifacts are marked ``integration``; tests that use the real Hugging
Face model are marked ``hf``.
"""
import json
import warnings
from pathlib import Path

import joblib
import pytest

import predictor

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
VALID_CONFIG = {
    'model_id': 'example/emotion-model',
    'revision': 'f2b363b0bcfa07a37d153d2483475c6850b653b6',
    'labels': LABELS,
}


@pytest.fixture
def labels():
    return list(LABELS)


@pytest.fixture
def write_config(tmp_path):
    def _write(content):
        path = tmp_path / 'model_config.json'
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding='utf-8')
        return path
    return _write


@pytest.fixture
def tiny_artifacts(tmp_path):
    """A small TF-IDF + logistic regression saved in John's file layout (NOT John's model)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = ['i feel so sad and lonely', 'i am happy and cheerful', 'i love my dear friend',
             'i am angry and furious', 'i am scared and afraid', 'i am amazed and surprised']
    vectorizer = TfidfVectorizer().fit(texts)
    with warnings.catch_warnings():
        # scikit-learn 1.6.1 passes a solver option newer SciPy ignores; only affects this toy fit.
        warnings.simplefilter('ignore')
        model = LogisticRegression(max_iter=1000).fit(vectorizer.transform(texts), list(range(6)))
    directory = tmp_path / 'baseline'
    directory.mkdir()
    joblib.dump(model, directory / predictor.MODEL_FILE)
    joblib.dump(vectorizer, directory / predictor.VECTORIZER_FILE)
    (directory / predictor.MAPPING_FILE).write_text(
        json.dumps({str(i): label for i, label in enumerate(LABELS)}), encoding='utf-8')
    return directory


class FakeHFClassifier:
    """Records calls and returns a canned pipeline-style result."""

    def __init__(self, output=None):
        self.output = output if output is not None else [{'label': 'joy', 'score': 0.975}]
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return self.output


@pytest.fixture
def fake_hf():
    return FakeHFClassifier
