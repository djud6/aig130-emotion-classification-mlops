"""Real inference with the pinned Hugging Face model.

Marked ``hf``: excluded by default (pytest.ini) because the first run downloads ~270 MB of weights.
Run with:  python -m pytest -m hf
"""
import csv

import pytest

import predictor
from conftest import ROOT

pytestmark = pytest.mark.hf
REGRESSION_ROWS = 100


@pytest.fixture(scope='module')
def config():
    return predictor.load_config()


@pytest.fixture(scope='module')
def classifier(config):
    return predictor.load_hf_classifier(config)


def test_model_label_set_matches_config(classifier, config):
    assert set(l.lower() for l in classifier.model.config.id2label.values()) == set(config['labels'])


def test_stage2_manual_example(classifier, config):
    # Stage 2 screenshots showed joy at 97.5% for this sentence.
    result = predictor.predict_hf('i am happy with the result.', classifier, config['labels'])
    assert result['label'] == 'joy'
    assert result['score'] == pytest.approx(0.975, abs=0.001)


@pytest.mark.parametrize('text', ['I am so angry about the delay', 'zzzz qqqq', 'word ' * 900, 'ñandú café'])
def test_outputs_are_valid(classifier, config, text):
    result = predictor.predict_hf(text, classifier, config['labels'])
    assert result['label'] in config['labels'] and 0.0 <= result['score'] <= 1.0


def test_reproduces_saved_stage2_predictions(classifier, config):
    """Regression against Christian's saved outputs for the first REGRESSION_ROWS test rows."""
    with (ROOT / 'results' / 'test_predictions_comparison.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))[:REGRESSION_ROWS]
    for i, row in enumerate(rows):
        result = predictor.predict_hf(row['text'], classifier, config['labels'])
        assert result['label'] == row['huggingface_prediction'], f'row {i}'
        assert result['score'] == pytest.approx(float(row['huggingface_score']), abs=1e-3), f'row {i}'
