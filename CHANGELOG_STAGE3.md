# Changelog — Stage 3 (Jabed): testing, validation and CI

All changes are on top of the local git commit "Baseline: Christian's Stage 2 integration package as
received" (`git diff 3b6fc7b` shows every change).

## Not changed (preserved)

- `john_baseline/` — John's model, vectorizer, label mapping, metrics, predictions, confusion matrix.
- `results/`, `mlflow.db`, `mlartifacts/` — Christian's comparison outputs and MLflow run.
- `run_comparison.py`, `model_config.json`, `RESULTS.md`.
- The app's controls, labels, messages, model choices and the pinned Hugging Face revision.
- No model was retrained, replaced or added; the full evaluation was not re-run.

A test (`test_original_artifacts_unchanged`) checks the SHA-256 of eight original files on every CI run.

## Added

- `predictor.py` — prediction logic moved out of `app.py` so it can be tested without Streamlit:
  `clean_text`, `validate_text`, `load_config`, `load_automl_artifacts`, `predict_automl`,
  `load_hf_classifier`, `parse_hf_output`, `predict_hf`, and user-readable error types
  (`InvalidInputError`, `ConfigError`, `ArtifactError`, `ModelLoadError`, `UnexpectedOutputError`).
- `tests/` — 167 pytest tests: 122 mocked unit tests, 37 integration tests on John's real artifacts and
  the saved results, 8 tests on the real Hugging Face model (`-m hf`).
- `.github/workflows/ci.yml` — CI on push/pull request; optional manual real-model job. Published to
  https://github.com/djud6/aig130-emotion-classification-mlops; runs are listed in `TEST_REPORT.md` §4.4. After
  the first run warned about Node.js 20, `upload-artifact` was updated to v7 and `cache` to v6.
- `scripts/smoke_test_server.py` — starts the real Streamlit server and checks it responds.
- `scripts/verify_automl_baseline.py` — reloads John's model and re-predicts his 2,000 saved rows.
- `constraints.txt`, `requirements-dev.txt`, `pytest.ini`, `.gitignore`, `.gitattributes`.
- `TEST_REPORT.md`, `docs/STAGE3_AUDIT.md`, `docs/CONTINUOUS_DEPLOYMENT.md`, `docs/DEMO_PLAN.md`, `evidence/`.

## Changed

- `requirements.txt` — scikit-learn pinned to 1.6.1 (the version the pickles were saved with); comments
  explain the Python 3.12 requirement and why xgboost and pandas are needed. **(Fixes D1)**
- `app.py` — now calls `predictor.py`. Behaviour changes, all for failure cases only:
  - Missing or invalid `model_config.json` shows an error message instead of crashing. **(D2, D3)**
  - Corrupted/incompatible artifacts, a label mapping that disagrees with the config, an unknown
    predicted label ID and invalid Hugging Face output show specific messages instead of
    "could not be completed: 110" or "'1'". **(D4, D5, D8)**
  - Hugging Face download/load failures say to check the internet connection or cache. **(D6)**
  - Messages longer than 5,000 characters are rejected with a message (new limit).
  - The revision in `model_config.json` must be a 40-character commit hash, so the model cannot drift.
- `README.md` — rewritten with reproducible setup, test, CI and limitation sections; Christian's model
  details and results retained.

## Defect summary

See `docs/STAGE3_AUDIT.md` §4 and `TEST_REPORT.md` §5. D9 (absolute paths in the MLflow record) is
documented, not changed, to preserve Christian's tracking record.
