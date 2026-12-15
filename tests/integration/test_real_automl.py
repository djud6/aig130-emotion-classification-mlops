"""Real inference with John's saved AutoML model and fitted vectorizer (local files, no network)."""
import csv
import warnings

import numpy as np
import pytest

import predictor
from conftest import ROOT

pytestmark = pytest.mark.integration


@pytest.fixture(scope='module')
def config():
    return predictor.load_config()


@pytest.fixture(scope='module')
def artifacts(config):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        loaded = predictor.load_automl_artifacts(labels=config['labels'])
    return loaded, [w for w in caught if 'InconsistentVersion' in w.category.__name__]


@pytest.fixture(scope='module')
def saved_rows():
    with (ROOT / 'john_baseline' / 'test_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def test_artifacts_load_without_version_warnings(artifacts):
    (model, vectorizer, mapping), version_warnings = artifacts
    assert version_warnings == [], [str(w.message) for w in version_warnings]
    assert type(model).__name__ == 'LRL1Classifier'
    assert type(vectorizer).__name__ == 'TfidfVectorizer'
    assert len(vectorizer.vocabulary_) == 10000


def test_installed_scikit_learn_matches_pickles():
    import sklearn
    assert sklearn.__version__ == '1.6.1'


def test_label_mapping_matches_config(artifacts, config):
    (_, _, mapping), _ = artifacts
    assert [mapping[str(i)] for i in range(6)] == config['labels']


@pytest.mark.parametrize('text, expected', [
    # The example used in Stage 2's manual app check.
    ('i am happy with the result.', 'joy'),
    ('I am HAPPY with the result!!!', 'joy'),
    ('I am so angry about the delay', 'anger'),
])
def test_known_examples(artifacts, config, text, expected):
    (model, vectorizer, mapping), _ = artifacts
    assert predictor.predict_automl(text, model, vectorizer, mapping, config['labels'])['label'] == expected


@pytest.mark.parametrize('text, expected', [
    # John's sample predictions in the group report, Section 11.11, including its known error (love -> anger).
    ('I am so happy and excited about my results.', 'joy'),
    ('I feel very sad and disappointed today.', 'sadness'),
    ('I am angry because nobody listened to me.', 'anger'),
    ('I am afraid about what will happen next.', 'fear'),
    ('I love spending time with my friends.', 'anger'),
    ('I was surprised by the unexpected news.', 'surprise'),
])
def test_reproduces_report_section_11_11_samples(artifacts, config, text, expected):
    (model, vectorizer, mapping), _ = artifacts
    assert predictor.predict_automl(text, model, vectorizer, mapping, config['labels'])['label'] == expected


@pytest.mark.parametrize('text', ['zzzz qqqq xxxx', '12345', 'ñandú café', 'a', '!!!', 'word ' * 900])
def test_unusual_text_still_returns_valid_label(artifacts, config, text):
    (model, vectorizer, mapping), _ = artifacts
    result = predictor.predict_automl(text, model, vectorizer, mapping, config['labels'])
    assert result['label'] in config['labels'] and result['score'] is None


def test_reproduces_all_saved_test_predictions(artifacts, config, saved_rows):
    """Regression: the app's code path must reproduce John's 2,000 saved predictions exactly."""
    (model, vectorizer, mapping), _ = artifacts
    vocabulary, idf = dict(vectorizer.vocabulary_), vectorizer.idf_.copy()
    predicted = [predictor.predict_automl(r['text'], model, vectorizer, mapping, config['labels'])['label']
                 for r in saved_rows]
    saved = [r['predicted_emotion'].strip().lower() for r in saved_rows]
    mismatches = [i for i, (p, s) in enumerate(zip(predicted, saved)) if p != s]
    assert len(saved_rows) == 2000
    assert mismatches == []
    # The fitted vectorizer was only used through transform(): nothing was refitted.
    assert vectorizer.vocabulary_ == vocabulary and np.array_equal(vectorizer.idf_, idf)
