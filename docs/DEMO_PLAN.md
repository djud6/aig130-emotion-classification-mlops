# Stage 3 demonstration plan (about 4–5 minutes of the group video)

Prepare beforehand: activate `.venv`, run `python -m pytest -m hf` once so weights are cached, and
have VS Code open on the project. Show real runs, not the saved logs, wherever time allows.

| # | Time | Show | Say |
|---|---|---|---|
| 1 | 0:30 | `docs/STAGE3_AUDIT.md` §3–4 | "Stage 3 asked: can someone else reproduce this, does it handle bad conditions, and will we notice regressions? The audit found the AutoML model could not be reloaded and the app crashed on a missing config." |
| 2 | 0:45 | Terminal: `python scripts/verify_automl_baseline.py` | "John's pickles record scikit-learn 1.6.1. In a pinned Python 3.12 environment the model reloads without warnings and reproduces all 2,000 of his saved predictions — no retraining." |
| 3 | 0:45 | `predictor.py`, then `app.py` side by side | "Prediction logic moved out of the UI so it can be tested. The UI is unchanged; errors are now explained instead of crashing." |
| 4 | 1:00 | Terminal: `python -m pytest` (~1 min) while showing `tests/` | "Unit tests use mocks to check validation and error handling quickly. Integration tests use John's real artifacts: they re-predict the 2,000 rows and recompute every saved metric independently. Mocked tests are not evidence of model quality." |
| 5 | 0:30 | `evidence/08_mutation_checks.log` | "To prove the tests are meaningful we deliberately broke the code six ways — for example refitting the vectorizer — and every change made tests fail." |
| 6 | 0:45 | `streamlit run app.py`: AutoML and Hugging Face predictions on "i am happy with the result.", then blank input | "Real end-to-end check: both models predict joy, Hugging Face at 97.5%, blank input is rejected." |
| 7 | 0:45 | `.github/workflows/ci.yml`, then the run page at github.com/djud6/aig130-emotion-classification-mlops/actions | "Every push runs the tests in a clean Ubuntu environment and publishes JUnit results. The real Hugging Face tests are a separate manual job to keep routine CI fast." |
| 8 | 0:30 | `docs/CONTINUOUS_DEPLOYMENT.md` diagram | "Continuous deployment is proposed, not implemented: a gated release to Streamlit Cloud after CI, a post-deploy smoke test and drift monitoring." |

Key distinction to state clearly: **functional validation** (does the software behave correctly?) is
what Stage 3 tests; **statistical model performance** (90.5% vs 62.85% accuracy) was measured in
Stages 1–2 and is only checked here for consistency.
