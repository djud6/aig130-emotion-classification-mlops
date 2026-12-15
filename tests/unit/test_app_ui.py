"""Streamlit interface tests with mocked model loaders (no real inference).

AppTest runs app.py in this process, so replacing functions on the ``predictor`` module controls
what the app's cached loaders return.
"""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import predictor
from conftest import ROOT

APP = str(ROOT / 'app.py')
REAL_LOAD_HF = predictor.load_hf_classifier


class StubModel:
    def predict(self, features):
        return [1]  # joy


class StubVectorizer:
    vocabulary_ = {}

    def __init__(self):
        self.seen = []

    def transform(self, texts):
        self.seen.extend(texts)
        return texts


@pytest.fixture
def loaders(monkeypatch, fake_hf):
    st.cache_resource.clear()
    calls = {'automl': 0, 'hf': 0}
    vectorizer, classifier = StubVectorizer(), fake_hf([{'label': 'joy', 'score': 0.975}])

    def load_automl(baseline_dir=None, labels=None):
        calls['automl'] += 1
        return StubModel(), vectorizer, {str(i): l for i, l in enumerate(labels)}

    def load_hf(config, pipeline_factory=None):
        calls['hf'] += 1
        return classifier

    monkeypatch.setattr(predictor, 'load_automl_artifacts', load_automl)
    monkeypatch.setattr(predictor, 'load_hf_classifier', load_hf)
    yield {'calls': calls, 'vectorizer': vectorizer, 'classifier': classifier}
    st.cache_resource.clear()


def submit(text, choice):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].input(text)
    at.selectbox[0].select(choice)
    at.button[0].click()
    return at.run()


def test_app_starts_with_expected_widgets(loaders):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == 'Feedback Emotion Classifier'
    assert 'Educational prototype' in at.caption[0].value
    assert at.text_area[0].label == 'Enter a feedback message'
    assert at.selectbox[0].options == ['John AutoML', 'Hugging Face']
    assert at.selectbox[0].value == 'John AutoML'
    assert at.button[0].label == 'Predict emotion'
    assert loaders['calls'] == {'automl': 0, 'hf': 0}  # models load lazily, on first prediction


@pytest.mark.parametrize('choice', ['John AutoML', 'Hugging Face'])
@pytest.mark.parametrize('text', ['', '    ', '\n\t'])
def test_blank_input_warns_and_loads_nothing(loaders, choice, text):
    at = submit(text, choice)
    assert [w.value for w in at.warning] == ['Please enter a message first.']
    assert not at.success and not at.error and not at.exception
    assert loaders['calls'] == {'automl': 0, 'hf': 0}


def test_automl_prediction_displayed(loaders):
    at = submit('I am   HAPPY with the result', 'John AutoML')
    assert not at.exception and not at.error
    assert at.success[0].value == 'Predicted emotion: joy'
    assert 'Model used: John AutoML' in [c.value for c in at.caption]
    assert loaders['vectorizer'].seen == ['i am happy with the result']


def test_hf_prediction_and_score_displayed(loaders):
    at = submit('I am happy with the result', 'Hugging Face')
    assert not at.exception and not at.error
    assert at.success[0].value == 'Predicted emotion: joy'
    assert 'Model score: 97.5%' in [m.value for m in at.markdown]
    assert 'Model used: Hugging Face' in [c.value for c in at.caption]
    assert loaders['classifier'].calls == [('I am happy with the result', {'truncation': True})]


def test_too_long_input_reported(loaders):
    at = submit('a' * (predictor.MAX_INPUT_CHARS + 1), 'John AutoML')
    assert 'too long' in at.error[0].value
    assert not at.success and not at.exception


def test_missing_artifact_shows_friendly_error(loaders, monkeypatch):
    def broken(baseline_dir=None, labels=None):
        raise predictor.ArtifactError('A required model file is missing: tfidf_vectorizer.joblib')
    monkeypatch.setattr(predictor, 'load_automl_artifacts', broken)
    at = submit('hello', 'John AutoML')
    assert [e.value for e in at.error] == ['A required model file is missing: tfidf_vectorizer.joblib']
    assert not at.exception


def test_hf_load_failure_shows_friendly_error(loaders, monkeypatch):
    def offline_factory(task, **kwargs):
        raise OSError('no network')
    # Real error handling in load_hf_classifier, with a pipeline factory that fails like an offline download.
    monkeypatch.setattr(predictor, 'load_hf_classifier',
                        lambda config, pipeline_factory=None: REAL_LOAD_HF(config, offline_factory))
    at = submit('hello', 'Hugging Face')
    assert 'Could not load Hugging Face model' in at.error[0].value
    assert 'internet connection' in at.error[0].value
    assert not at.exception


def test_unexpected_hf_output_shows_error(loaders):
    loaders['classifier'].output = [{'label': 'LABEL_1', 'score': 0.9}]
    at = submit('hello', 'Hugging Face')
    assert 'unsupported label' in at.error[0].value
    assert not at.success and not at.exception


def test_unexpected_exception_is_still_caught(loaders, monkeypatch):
    def crash(baseline_dir=None, labels=None):
        raise MemoryError('out of memory')
    monkeypatch.setattr(predictor, 'load_automl_artifacts', crash)
    at = submit('hello', 'John AutoML')
    assert at.error[0].value == 'The prediction could not be completed: out of memory'
    assert not at.exception


@pytest.mark.parametrize('content, message', [
    (None, 'Model configuration file is missing'),
    ('{not json', 'not valid JSON'),
    ('{"model_id": "x", "revision": "main", "labels": ["joy"]}', '40-character commit hash'),
])
def test_bad_config_shows_error_instead_of_crashing(loaders, monkeypatch, tmp_path, content, message):
    path = tmp_path / 'model_config.json'
    if content is not None:
        path.write_text(content, encoding='utf-8')
    monkeypatch.setattr(predictor, 'CONFIG_PATH', path)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert message in at.error[0].value
    assert len(at.button) == 0  # the app stops before showing the prediction controls
