# Stage 3 — Initial audit of the Stage 2 package

Audit date: 2026-12-15. Host: Windows 11 Pro, VS Code. Performed **before** any Stage 3 code change;
the untouched package is preserved as the first local git commit ("Baseline: Christian's Stage 2
integration package as received"). SHA-256 checksums of every original artifact are in
`evidence/00_original_artifact_checksums.txt`.

## 1. What exists and works

| Component | Owner | Status found |
|---|---|---|
| `john_baseline/` — FLAML AutoML model (`LRL1Classifier` wrapping scikit-learn `LogisticRegression`), fitted `TfidfVectorizer` (10,000 terms), label mapping, metrics, 2,000 saved test predictions, confusion matrix | John | Present; loads and runs (see §3) |
| `run_comparison.py` — HF inference on the same 2,000 rows, metric recomputation, MLflow logging | Christian | Present; not re-run (expensive and would overwrite `results/` and add an MLflow run) |
| `results/` — comparison outputs | Christian | Present; internally consistent (verified by tests) |
| `mlflow.db`, `mlartifacts/` — one MLflow run `0c193e4f…` with 8 metrics | Christian | Present; readable |
| `app.py` — Streamlit UI, two model choices, blank-input warning, HF score | Christian | Works with real models (evidence/05) |
| `model_config.json` — HF model ID, pinned 40-char revision, labels | Christian | Valid |

## 2. Environment findings

- Both `.joblib` files record `_sklearn_version = 1.6.1` and reference `numpy._core` (NumPy 2.x), i.e. they were produced on Google Colab-style Python 3.12 with scikit-learn 1.6.1.
- `requirements.txt` was unpinned (`scikit-learn>=1.3`) and stated no Python version. The machine's default `python` is 3.14, for which scikit-learn 1.6.1 has no wheel.
- **Working configuration:** Python 3.12.14, scikit-learn 1.6.1, NumPy 2.5.5, FLAML 2.8.0, xgboost 3.4.1, torch 2.15.0+cpu, transformers 5.27.1, streamlit 1.68.0 (full list: `evidence/02_pip_freeze.txt`).

## 3. The documented "scikit-learn native extension" problem

Stage 2 reported that Windows blocked a scikit-learn native component, so John's model was never
reloaded. Investigation (`evidence/03`, `evidence/04`):

1. In the Python 3.12 + scikit-learn 1.6.1 `.venv`, the model and vectorizer load **without warnings** and re-predict **2,000/2,000** of John's saved test predictions (accuracy 0.9050 = John's figure). The original problem does not occur in a correctly versioned environment. No retraining was needed.
2. With unpinned, newer scikit-learn (1.10.0) on Python 3.12 or 3.14, loading emits `InconsistentVersionWarning` for all three estimators. Predictions currently still match, but scikit-learn does not support cross-version unpickling, so this could break on any upgrade. → **Pin scikit-learn 1.6.1 and Python 3.12.**
3. Two hidden runtime requirements of the AutoML path were found: `flaml.automl.model` imports **xgboost** at unpickle time, and FLAML's `predict()` raises `TypeError: isinstance() arg 2 must be a type` when **pandas** is absent.
4. This PC has `LongPathsEnabled = 0`. A first probe venv created under a very long temp directory failed with import errors for files that existed (path > 260 characters). Christian's original workspace path was also very long (`C:/Users/ccugw/Documents/Codex/2026-12-09/topic-launching-…`), so path length is a **plausible but unconfirmed** cause of the original error. → Keep the project in a short path or enable Windows long paths.

## 4. Defects found in the original code (demonstrated in `evidence/06_original_app_failure_modes.log`)

| ID | Defect | Original behaviour | Severity |
|---|---|---|---|
| D1 | Unpinned dependencies; no Python version | Model loads with version warnings or not at all (§3) | High (reproducibility) |
| D2 | `model_config.json` read at import with no handling | Missing or invalid JSON → uncaught traceback; UI never renders | Medium |
| D3 | Config keys not validated | Missing `revision` → "could not be completed: 'revision'" | Low |
| D4 | Corrupted artifact errors not explained | "The prediction could not be completed: 110" | Medium |
| D5 | Label-ID lookup not validated | Mapping lacking an ID → "could not be completed: '1'" | Low |
| D6 | HF load failure not distinguished | Offline/uncached → misleading "Unrecognized model … model_type" | Medium |
| D7 | Prediction logic embedded in the Streamlit script | Not unit-testable; no automated tests existed | Medium (maintainability) |
| D8 | HF output not validated | Any label/score from the pipeline is displayed unchecked | Low |
| D9 | MLflow record stores absolute paths from Christian's PC | Metrics and params display; artifact links in the MLflow UI do not resolve on other machines | Low (documented, not changed) |

## 5. Preprocessing check

John's handoff requires "the same clean_text preprocessing" but his notebook was not supplied. The
app lowercases and collapses whitespace. Evidence that this is consistent with his pipeline: the saved
test texts contain only `[a-z ]`, the vectorizer has no digit-containing terms, its default
`token_pattern` already discards punctuation, and re-running the app's preprocessing on the 2,000 rows
reproduces his predictions exactly. Residual risk: text containing digits or accented letters may
tokenise slightly differently from John's (unseen) function; unknown tokens are ignored by
`transform()`, so the effect is limited to those tokens.

**Resolved later:** the group report (Section 11.5) shows John's function: `str(text).lower()`, then
`re.sub(r"\s+", " ", text)`, then `strip()`. That is the same as the app's `clean_text` for text input, so the
residual risk above does not apply. His six sample predictions (report Section 11.11) are now a regression test.

## 6. Not changed

John's artifacts, Christian's results, the MLflow record, the model choice, the pinned HF revision and
the user-facing app interface.
