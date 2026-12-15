"""Write per-class and confusion tables for Stage 4 (evaluation review) from the saved predictions.

Read-only: uses results/test_predictions_comparison.csv (same 2,000 rows and labels as John's
test_predictions.csv) and runs no model. Output goes to analysis_inputs/. Run from the project root:
    python scripts/export_stage4_inputs.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis_inputs'
LABELS = json.loads((ROOT / 'model_config.json').read_text(encoding='utf-8'))['labels']
MODELS = {'automl': 'automl_prediction', 'huggingface': 'huggingface_prediction'}


def write(name, header, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print('wrote', (OUT / name).relative_to(ROOT))


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / 'results' / 'test_predictions_comparison.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    actual = [r['actual_emotion'] for r in rows]
    for model, column in MODELS.items():
        predicted = [r[column] for r in rows]
        p, r, f1, support = precision_recall_fscore_support(actual, predicted, labels=LABELS, zero_division=0)
        write(f'{model}_per_class.csv', ['label', 'precision', 'recall', 'f1', 'support'],
              [[l, f'{p[i]:.4f}', f'{r[i]:.4f}', f'{f1[i]:.4f}', int(support[i])] for i, l in enumerate(LABELS)])
        matrix = confusion_matrix(actual, predicted, labels=LABELS)
        write(f'{model}_confusion_matrix.csv', ['actual \\ predicted'] + LABELS,
              [[l] + matrix[i].tolist() for i, l in enumerate(LABELS)])
        errors = Counter((a, b) for a, b in zip(actual, predicted) if a != b)
        write(f'{model}_top_confusions.csv', ['actual', 'predicted', 'count', 'share_of_actual_class'],
              [[a, b, n, f'{n / actual.count(a):.4f}'] for (a, b), n in errors.most_common(10)])
    both = Counter((r['automl_prediction'] == r['actual_emotion'], r['huggingface_prediction'] == r['actual_emotion'])
                   for r in rows)
    write('model_agreement.csv', ['automl_correct', 'huggingface_correct', 'rows'],
          [[a, h, both[(a, h)]] for a, h in [(True, True), (True, False), (False, True), (False, False)]])
    scores = [float(r['huggingface_score']) for r in rows]
    bands = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0001)]
    write('huggingface_score_bands.csv', ['score_from', 'score_to', 'rows', 'accuracy_in_band'],
          [[lo, min(hi, 1.0), len(idx), f'{sum(rows[i]["huggingface_prediction"] == actual[i] for i in idx) / len(idx):.4f}' if idx else '']
           for lo, hi in bands for idx in [[i for i, s in enumerate(scores) if lo <= s < hi]]])


if __name__ == '__main__':
    main()
