"""Consistency of the saved Stage 1/2 evaluation outputs (no models loaded).

Metrics are recomputed with scikit-learn, independently of the hand-written metric code in
run_comparison.py, and compared with every place the numbers were recorded.
"""
import csv
import hashlib
import json
import sqlite3

import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import predictor
from conftest import ROOT

pytestmark = pytest.mark.integration
LABELS = predictor.load_config()['labels']
TOL = 1e-9

# SHA-256 of the files received from John and Christian (evidence/00_original_artifact_checksums.txt).
ORIGINAL_SHA256 = {
    'john_baseline/emotion_automl_model.joblib': '93c687e9062979453c0a9d3c7ac004d329614aecb76b192cc941eb39e9b1bd28',
    'john_baseline/tfidf_vectorizer.joblib': '5d54867fea8b65dffc5d42166d0bd44d95bf05ce2f0643b99ae6233166c8fdf0',
    'john_baseline/label_mapping.json': '9232ee76cfaba0d583cbf988ce5f796956bbc9496c98b8acadc35564e58d9460',
    'john_baseline/evaluation_metrics.json': '3dbb61c4303b76baa6dfc48dba0bbbc14b327617b1c10ee55c7768b385feec0e',
    'john_baseline/test_predictions.csv': '10535b4c61a33d870f084457ae555d654be16dd89839fc35940aeffa7f9a23b5',
    'results/comparison_metrics.json': 'a8c87b52d6f9c2f1475fca61048a5bcae844681b36ff986c330a6e5c646bc6fb',
    'results/test_predictions_comparison.csv': '601a6fa0667ea6025b4820e9cbfccc99cb1572e65d94408a19d1603af3744dda',
    'results/metrics_comparison.csv': 'a8805e6935587be32a1520778f993f79cdce88749cf399024bb4d2882b7c1fef',
}


def read_csv(relative):
    with (ROOT / relative).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def scores(actual, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, average=None, zero_division=0)
    return {'accuracy': accuracy_score(actual, predicted), 'macro_precision': precision.mean(),
            'macro_recall': recall.mean(), 'macro_f1': f1.mean(),
            'per_class': {l: (precision[i], recall[i], f1[i], support[i]) for i, l in enumerate(LABELS)}}


@pytest.fixture(scope='module')
def john_rows():
    return read_csv('john_baseline/test_predictions.csv')


@pytest.fixture(scope='module')
def comparison_rows():
    return read_csv('results/test_predictions_comparison.csv')


@pytest.mark.parametrize('relative, expected', ORIGINAL_SHA256.items())
def test_original_artifacts_unchanged(relative, expected):
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected


def test_john_predictions_file_structure(john_rows):
    assert len(john_rows) == 2000
    assert set(john_rows[0]) == {'text', 'actual_emotion', 'predicted_emotion'}
    assert all(r['text'].strip() for r in john_rows)
    assert {r['actual_emotion'] for r in john_rows} == set(LABELS)
    assert {r['predicted_emotion'] for r in john_rows} <= set(LABELS)


def test_john_metrics_match_his_saved_predictions(john_rows):
    saved = read_json('john_baseline/evaluation_metrics.json')
    m = scores([r['actual_emotion'] for r in john_rows], [r['predicted_emotion'] for r in john_rows])
    assert saved['testing_records'] == len(john_rows)
    assert saved['emotion_labels'] == LABELS
    for key in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']:
        assert m[key] == pytest.approx(saved['test_' + key], abs=TOL), key


def test_comparison_rows_align_with_john_rows(john_rows, comparison_rows):
    assert len(comparison_rows) == len(john_rows) == 2000
    for j, c in zip(john_rows, comparison_rows):
        assert (c['text'], c['actual_emotion'], c['automl_prediction']) == \
               (j['text'], j['actual_emotion'], j['predicted_emotion'])


def test_hf_saved_predictions_are_valid(comparison_rows):
    assert {r['huggingface_prediction'] for r in comparison_rows} <= set(LABELS)
    assert all(0.0 <= float(r['huggingface_score']) <= 1.0 for r in comparison_rows)


@pytest.mark.parametrize('model, column, json_key', [
    ('John AutoML, saved predictions', 'automl_prediction', 'automl_recomputed_from_saved_predictions'),
    ('Hugging Face, same test rows', 'huggingface_prediction', 'huggingface_metrics'),
])
def test_comparison_metrics_match_saved_predictions(comparison_rows, model, column, json_key):
    m = scores([r['actual_emotion'] for r in comparison_rows], [r[column] for r in comparison_rows])
    summary = read_json('results/comparison_metrics.json')[json_key]
    table = {r['model']: r for r in read_csv('results/metrics_comparison.csv')}[model]
    for key in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']:
        assert m[key] == pytest.approx(summary[key], abs=TOL), key
        assert m[key] == pytest.approx(float(table[key]), abs=TOL), key


def test_hf_classification_report_and_confusion_matrix(comparison_rows):
    actual = [r['actual_emotion'] for r in comparison_rows]
    hf = [r['huggingface_prediction'] for r in comparison_rows]
    m = scores(actual, hf)
    for row in read_csv('results/huggingface_classification_report.csv'):
        precision, recall, f1, support = m['per_class'][row['label']]
        assert (float(row['precision']), float(row['recall']), float(row['f1']), int(row['support'])) == \
               pytest.approx((precision, recall, f1, support), abs=TOL)
    matrix = confusion_matrix(actual, hf, labels=LABELS)
    saved = read_csv('results/huggingface_confusion_matrix.csv')
    assert [r['actual'] for r in saved] == LABELS
    assert [[int(r[l]) for l in LABELS] for r in saved] == matrix.tolist()
    assert matrix.sum() == 2000


def test_results_used_the_currently_pinned_model():
    config, summary = predictor.load_config(), read_json('results/comparison_metrics.json')
    assert summary['huggingface_model_id'] == config['model_id']
    assert summary['huggingface_revision'] == config['revision']
    assert summary['labels'] == config['labels'] and summary['test_rows'] == 2000


def test_mlflow_record_matches_results():
    run = read_json('results/mlflow_run.json')
    summary = read_json('results/comparison_metrics.json')
    db = sqlite3.connect(f"file:{(ROOT / 'mlflow.db').as_posix()}?mode=ro", uri=True)
    try:
        metrics = dict(db.execute('SELECT key, value FROM metrics WHERE run_uuid = ?', (run['run_id'],)))
        params = dict(db.execute('SELECT key, value FROM params WHERE run_uuid = ?', (run['run_id'],)))
    finally:
        db.close()
    for key, value in summary['automl_recomputed_from_saved_predictions'].items():
        assert metrics['automl_' + key] == pytest.approx(value, abs=TOL)
    for key, value in summary['huggingface_metrics'].items():
        assert metrics['huggingface_' + key] == pytest.approx(value, abs=TOL)
    assert params['hf_revision'] == predictor.load_config()['revision']
    assert params['test_rows'] == '2000'
