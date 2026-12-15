"""AutoML artifact loading and inference logic, using stand-in artifacts and mocks."""
import json
from unittest.mock import Mock

import joblib
import numpy as np
import pytest

import predictor

MAPPING = {'0': 'sadness', '1': 'joy', '2': 'love', '3': 'anger', '4': 'fear', '5': 'surprise'}


# ---- artifact loading -------------------------------------------------------------------------

def test_loads_valid_artifacts(tiny_artifacts, labels):
    model, vectorizer, mapping = predictor.load_automl_artifacts(tiny_artifacts, labels=labels)
    assert callable(model.predict) and hasattr(vectorizer, 'vocabulary_')
    assert mapping == MAPPING


@pytest.mark.parametrize('name', [predictor.MODEL_FILE, predictor.VECTORIZER_FILE, predictor.MAPPING_FILE])
def test_missing_artifact_named_in_error(tiny_artifacts, name):
    (tiny_artifacts / name).unlink()
    with pytest.raises(predictor.ArtifactError, match=f'missing: {name}'):
        predictor.load_automl_artifacts(tiny_artifacts)


@pytest.mark.parametrize('name', [predictor.MODEL_FILE, predictor.VECTORIZER_FILE])
@pytest.mark.parametrize('content', [b'not a pickle', b''])
def test_corrupted_artifact(tiny_artifacts, name, content):
    (tiny_artifacts / name).write_bytes(content)
    with pytest.raises(predictor.ArtifactError, match=f'Could not load {name}.*corrupted'):
        predictor.load_automl_artifacts(tiny_artifacts)


def test_unfitted_vectorizer_rejected(tiny_artifacts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    joblib.dump(TfidfVectorizer(), tiny_artifacts / predictor.VECTORIZER_FILE)
    with pytest.raises(predictor.ArtifactError, match='fitted vectorizer'):
        predictor.load_automl_artifacts(tiny_artifacts)


def test_model_file_without_predict_rejected(tiny_artifacts):
    joblib.dump({'not': 'a model'}, tiny_artifacts / predictor.MODEL_FILE)
    with pytest.raises(predictor.ArtifactError, match='predict'):
        predictor.load_automl_artifacts(tiny_artifacts)


@pytest.mark.parametrize('content', ['{broken', '[]', '{}', '{"0": 1}'])
def test_invalid_label_mapping(tiny_artifacts, content):
    (tiny_artifacts / predictor.MAPPING_FILE).write_text(content, encoding='utf-8')
    with pytest.raises(predictor.ArtifactError, match=predictor.MAPPING_FILE):
        predictor.load_automl_artifacts(tiny_artifacts)


def test_label_mapping_must_match_config(tiny_artifacts, labels):
    (tiny_artifacts / predictor.MAPPING_FILE).write_text(json.dumps({'0': 'sadness'}), encoding='utf-8')
    with pytest.raises(predictor.ArtifactError, match='do not match'):
        predictor.load_automl_artifacts(tiny_artifacts, labels=labels)


# ---- inference --------------------------------------------------------------------------------

def make_vectorizer():
    # spec limits the mock to transform(): calling fit()/fit_transform() would raise AttributeError.
    vectorizer = Mock(spec=['transform'])
    vectorizer.transform.return_value = 'FEATURES'
    return vectorizer


def make_model(output):
    model = Mock(spec=['predict'])
    model.predict.return_value = output
    return model


def test_uses_existing_vectorizer_transform_on_cleaned_text(labels):
    vectorizer, model = make_vectorizer(), make_model(np.array([1]))
    result = predictor.predict_automl('  I am   VERY happy\n', model, vectorizer, MAPPING, labels)
    vectorizer.transform.assert_called_once_with(['i am very happy'])
    model.predict.assert_called_once_with('FEATURES')
    assert result == {'label': 'joy', 'score': None}


def test_real_vectorizer_is_not_refitted(tiny_artifacts, labels):
    model, vectorizer, mapping = predictor.load_automl_artifacts(tiny_artifacts, labels=labels)
    vocabulary, idf = dict(vectorizer.vocabulary_), vectorizer.idf_.copy()
    predictor.predict_automl('A brand new unseen sentence with novel words', model, vectorizer, mapping, labels)
    assert vectorizer.vocabulary_ == vocabulary
    assert np.array_equal(vectorizer.idf_, idf)


@pytest.mark.parametrize('output, expected', [
    (np.array([0]), 'sadness'), (np.array([5]), 'surprise'), ([np.int64(3)], 'anger'), (['2'], 'love'),
])
def test_prediction_mapped_to_label(labels, output, expected):
    result = predictor.predict_automl('text', make_model(output), make_vectorizer(), MAPPING, labels)
    assert result['label'] == expected and result['label'] in labels


def test_mapping_label_case_normalised(labels):
    mapping = {**MAPPING, '1': 'JOY'}
    assert predictor.predict_automl('text', make_model([1]), make_vectorizer(), mapping, labels)['label'] == 'joy'


@pytest.mark.parametrize('output', [np.array([9]), np.array([-1])])
def test_unknown_label_id(labels, output):
    with pytest.raises(predictor.UnexpectedOutputError, match='unknown label ID'):
        predictor.predict_automl('text', make_model(output), make_vectorizer(), MAPPING, labels)


@pytest.mark.parametrize('output', [np.array([]), ['joy'], None, [None]])
def test_malformed_model_output(labels, output):
    with pytest.raises(predictor.UnexpectedOutputError, match='unexpected prediction'):
        predictor.predict_automl('text', make_model(output), make_vectorizer(), MAPPING, labels)


def test_mapped_label_outside_config_labels(labels):
    mapping = {**MAPPING, '1': 'boredom'}
    with pytest.raises(predictor.UnexpectedOutputError, match='unsupported label "boredom"'):
        predictor.predict_automl('text', make_model([1]), make_vectorizer(), mapping, labels)


@pytest.mark.parametrize('bad', ['', '   ', None, 7])
def test_invalid_input_never_reaches_model(labels, bad):
    vectorizer, model = make_vectorizer(), make_model([1])
    with pytest.raises(predictor.InvalidInputError):
        predictor.predict_automl(bad, model, vectorizer, MAPPING, labels)
    vectorizer.transform.assert_not_called()
    model.predict.assert_not_called()
