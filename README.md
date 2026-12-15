# AIG130 Project 3 — Emotion classification with AutoML, Hugging Face and MLOps

An emotion classifier for short feedback messages (six labels: sadness, joy, love, anger, fear,
surprise) trained on the Hugging Face `dair-ai/emotion` dataset.

| Stage | Owner | Contribution |
|---|---|---|
| 1 | John | Data preprocessing, TF-IDF features, FLAML AutoML (selected L1-regularised logistic regression), evaluation, saved artifacts in `john_baseline/` |
| 2 | Christian | Pinned Hugging Face DistilBERT classifier, comparison on the same 2,000 test rows, MLflow tracking, Streamlit app |
| 3 | Jabed | Reproducible environment, input/config/artifact validation, pytest suite, GitHub Actions CI, smoke tests, evidence |

## Reproducible setup (Windows, PowerShell)

Requirements: **Python 3.12** (64-bit) and Git. Keep the project in a short path such as
`C:\Projects\aig130` — Windows' 260-character path limit can break packages installed deep inside
`.venv` (or enable long paths in Windows).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch -c constraints.txt --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -c constraints.txt
```

- `requirements.txt` lists runtime dependencies; `requirements-dev.txt` adds pytest.
- `constraints.txt` fixes the exact versions verified in Stage 3 (full list in `evidence/02_pip_freeze.txt`).
- The CPU-only PyTorch index avoids a multi-gigabyte CUDA download. The app does not need a GPU.
- If `py -3.12` is not found, install Python 3.12 from python.org, or with `uv python install 3.12`.
- On macOS/Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

**Why Python 3.12 and scikit-learn 1.6.1?** John's model and vectorizer were saved with
scikit-learn 1.6.1 (recorded inside the `.joblib` files). scikit-learn does not support loading
models saved by a different version, and 1.6.1 has no Python 3.13+/3.14 build for Windows. With
these versions John's model reloads without warnings and reproduces all 2,000 of his saved test
predictions. Loading also needs `xgboost` and `pandas` (FLAML imports them) even though the
selected estimator is logistic regression.

## Run the app

```powershell
streamlit run app.py
```

Choose **John AutoML** or **Hugging Face**, type a message and press **Predict emotion**. The app
rejects blank input, names the model used and shows the Hugging Face score. The first Hugging Face
prediction downloads the pinned model weights (about 270 MB) into the Hugging Face cache.

## Run the tests

```powershell
python -m pytest                 # unit + local-artifact integration tests (~1 minute, offline)
python -m pytest -m hf           # real Hugging Face model tests (downloads weights on first run)
python -m pytest tests/unit      # mocked unit tests only (fast)
python scripts/smoke_test_server.py   # starts the real Streamlit server and checks it responds
```

| Test group | Location | Models used |
|---|---|---|
| Unit | `tests/unit/` | Mocks and a tiny stand-in model — **not** evidence of real model behaviour |
| Integration | `tests/integration/` marked `integration` | John's real artifacts and saved result files |
| Hugging Face | `tests/integration/` marked `hf` | The real pinned DistilBERT model |

See `TEST_REPORT.md` for results, `CHANGELOG_STAGE3.md` for changes and `evidence/` for the logs.

## Continuous integration

[![CI](https://github.com/djud6/aig130-emotion-classification-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/djud6/aig130-emotion-classification-mlops/actions/workflows/ci.yml)

`.github/workflows/ci.yml` runs on every push and pull request: it builds a clean Python 3.12
environment on Ubuntu, installs the constrained dependencies, runs `pytest -m "not hf"`, runs the
Streamlit server smoke test, writes a pass/fail summary on the run page and uploads JUnit XML as
the `test-results` artifact. The real Hugging Face tests run in a separate job only when the
workflow is started manually (Actions → CI → Run workflow → tick *run_hf*).

## Code layout

- `app.py` — Streamlit interface (same controls and messages as Stage 2).
- `predictor.py` — preprocessing, validation, configuration and artifact loading, both prediction paths.
- `model_config.json` — Hugging Face model ID, pinned 40-character revision, labels.
- `run_comparison.py` — Christian's evaluation and MLflow logging script (unchanged).
- `john_baseline/` — John's original artifacts (unchanged; checksums verified by tests).
- `results/`, `mlflow.db`, `mlartifacts/` — Christian's saved comparison outputs and MLflow run (unchanged).
- `tests/`, `scripts/`, `.github/workflows/` — Stage 3 tests, helper scripts and CI.
- `docs/STAGE3_AUDIT.md` — initial audit; `docs/CONTINUOUS_DEPLOYMENT.md` — proposed CD extension.
- `HANDOFF_Stage3_to_Stage4.md` — handoff to Stage 4/5; `analysis_inputs/` — per-class and confusion tables for both models (`scripts/export_stage4_inputs.py`).

## Model details

- Hugging Face model: `shivvamm/emotion-distilbert-finetuned`, revision
  `f2b363b0bcfa07a37d153d2483475c6850b653b6`, MIT licence listed on the model card
  (https://huggingface.co/shivvamm/emotion-distilbert-finetuned).
- AutoML model: FLAML `LRL1Classifier` (scikit-learn `LogisticRegression`, L1, C ≈ 2) on 10,000 TF-IDF features.

## Observed comparison (Stage 2, same 2,000 test rows)

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| John AutoML | 90.50% | 85.93% |
| Hugging Face (pinned revision) | 62.85% | 48.57% |

Details: `RESULTS.md` and `results/`. Stage 3 re-verified these numbers from the saved predictions
with an independent implementation (scikit-learn metrics) and confirmed they match the JSON, CSV
and MLflow records. Stage 3 did not re-run the full evaluation.

## Compare models again (optional, slow)

`python run_comparison.py` re-runs Hugging Face inference on all 2,000 rows, **overwrites** the
files in `results/` and adds a new MLflow run. It is not needed to use or test the app. To browse
the existing MLflow run: `mlflow ui --backend-store-uri sqlite:///./mlflow.db`. Metrics and
parameters display normally; artifact links do not open on other computers because MLflow stored
absolute paths from Christian's machine (the same files are in `mlartifacts/`).

## Known limitations

- Educational prototype. Predictions can be wrong for sarcasm, mixed emotions or context-dependent
  writing; the Hugging Face score is not calibrated certainty. Not for high-stakes decisions.
- Messages longer than 5,000 characters are rejected; Hugging Face input is truncated to the model's
  maximum length.
- Continuous deployment is proposed, not implemented (`docs/CONTINUOUS_DEPLOYMENT.md`).
