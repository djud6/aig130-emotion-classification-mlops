"""Reload John's saved AutoML artifacts and re-predict the 2,000 saved test rows.

Read-only: nothing in john_baseline/ is modified. Run from the project root:
    python scripts/verify_automl_baseline.py
"""
import csv, json, platform, re, sys, warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'john_baseline'

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    import joblib, numpy, sklearn, flaml
    model = joblib.load(BASE / 'emotion_automl_model.joblib')
    vectorizer = joblib.load(BASE / 'tfidf_vectorizer.joblib')
print('python', platform.python_version(), '| sklearn', sklearn.__version__, '| numpy', numpy.__version__, '| flaml', flaml.__version__)
print('model type:', type(model).__module__, type(model).__name__, '| inner:', type(getattr(model, '_model', None)).__name__)
print('vectorizer type:', type(vectorizer).__name__, '| vocabulary size:', len(vectorizer.vocabulary_))
print('load warnings:', [f'{w.category.__name__}: {str(w.message)[:120]}' for w in caught] or 'none')

mapping = json.loads((BASE / 'label_mapping.json').read_text(encoding='utf-8'))
with (BASE / 'test_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
clean = lambda t: re.sub(r'\s+', ' ', t.lower()).strip()  # identical to the Stage 2 app
preds = [mapping[str(int(p))].lower() for p in model.predict(vectorizer.transform([clean(r['text']) for r in rows]))]
saved = [r['predicted_emotion'].strip().lower() for r in rows]
actual = [r['actual_emotion'].strip().lower() for r in rows]
agree = sum(p == s for p, s in zip(preds, saved))
print(f'rows: {len(rows)} | rerun predictions matching John\'s saved predictions: {agree}/{len(rows)}')
print(f'rerun accuracy vs actual labels: {sum(p == a for p, a in zip(preds, actual)) / len(rows):.4f} (John saved: 0.9050)')
print('mismatches:', [(i, saved[i], preds[i]) for i in range(len(rows)) if preds[i] != saved[i]][:10])
digit_terms = [t for t in vectorizer.vocabulary_ if any(c.isdigit() for c in t)]
print('vocabulary terms containing digits:', len(digit_terms), '| test texts with chars outside [a-z ]:', sum(bool(re.search(r'[^a-z ]', r['text'])) for r in rows))
for s in ['i am happy with the result.', 'I am happy with the result.', 'I am   HAPPY   with the result!!!']:
    x = vectorizer.transform([clean(s)])
    print(repr(s), '->', mapping[str(int(model.predict(x)[0]))], '| nonzero features:', x.nnz)
sys.exit(0 if agree == len(rows) else 1)
