"""Hugging Face loading and output validation, using a fake pipeline (no downloads)."""
import math

import pytest

import predictor
from conftest import VALID_CONFIG


def test_pipeline_created_with_pinned_revision():
    calls = []
    def factory(task, **kwargs):
        calls.append((task, kwargs))
        return 'CLASSIFIER'
    assert predictor.load_hf_classifier(VALID_CONFIG, pipeline_factory=factory) == 'CLASSIFIER'
    assert calls == [('text-classification', {'model': VALID_CONFIG['model_id'], 'revision': VALID_CONFIG['revision']})]


@pytest.mark.parametrize('exc', [OSError('offline'), ValueError('Unrecognized model'), RuntimeError('boom')])
def test_load_failure_becomes_model_load_error(exc):
    def factory(task, **kwargs):
        raise exc
    with pytest.raises(predictor.ModelLoadError, match='internet connection') as info:
        predictor.load_hf_classifier(VALID_CONFIG, pipeline_factory=factory)
    assert VALID_CONFIG['revision'][:7] in str(info.value)
    assert info.value.__cause__ is exc


def test_predict_passes_raw_text_with_truncation(fake_hf, labels):
    classifier = fake_hf()
    result = predictor.predict_hf('I am Happy!', classifier, labels)
    assert classifier.calls == [('I am Happy!', {'truncation': True})]
    assert result == {'label': 'joy', 'score': 0.975}


@pytest.mark.parametrize('bad', ['', '  ', None])
def test_invalid_input_never_reaches_pipeline(fake_hf, labels, bad):
    classifier = fake_hf()
    with pytest.raises(predictor.InvalidInputError):
        predictor.predict_hf(bad, classifier, labels)
    assert classifier.calls == []


@pytest.mark.parametrize('output, expected', [
    ([{'label': 'joy', 'score': 0.9}], ('joy', 0.9)),
    ([{'label': 'ANGER', 'score': 1}], ('anger', 1.0)),
    ([{'label': ' fear ', 'score': '0.25'}], ('fear', 0.25)),
    ([{'label': 'sadness', 'score': 0.0}], ('sadness', 0.0)),
    ([{'label': 'love', 'score': 0.6}, {'label': 'joy', 'score': 0.4}], ('love', 0.6)),
])
def test_valid_outputs(labels, output, expected):
    result = predictor.parse_hf_output(output, labels)
    assert (result['label'], result['score']) == expected
    assert set(result) == {'label', 'score'}


@pytest.mark.parametrize('output, message', [
    ([], 'unexpected result'),
    ({'label': 'joy', 'score': 0.9}, 'unexpected result'),
    (None, 'unexpected result'),
    (['joy'], 'unexpected result'),
    ([{'score': 0.9}], 'missing "label" or "score"'),
    ([{'label': 'joy'}], 'missing "label" or "score"'),
    # A model whose config lost id2label returns generic names such as LABEL_1.
    ([{'label': 'LABEL_1', 'score': 0.9}], 'unsupported label "label_1"'),
    ([{'label': 'boredom', 'score': 0.9}], 'unsupported label'),
    ([{'label': 'joy', 'score': 'high'}], 'not a number'),
    ([{'label': 'joy', 'score': None}], 'not a number'),
    ([{'label': 'joy', 'score': 1.2}], 'outside the range'),
    ([{'label': 'joy', 'score': -0.1}], 'outside the range'),
    ([{'label': 'joy', 'score': math.nan}], 'outside the range'),
    ([{'label': 'joy', 'score': math.inf}], 'outside the range'),
])
def test_invalid_outputs(labels, output, message):
    with pytest.raises(predictor.UnexpectedOutputError, match=message):
        predictor.parse_hf_output(output, labels)
