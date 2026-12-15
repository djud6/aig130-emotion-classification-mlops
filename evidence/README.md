# Evidence index

Unedited output captured on 2026-12-15 on Windows 11 Pro (Python 3.12.14 `.venv`) while doing Stage 3.
Some logs have Streamlit "missing ScriptRunContext" and MLflow hint lines filtered out with `grep -v`;
nothing else was removed. Number 07 is unused.

| File | What it shows |
|---|---|
| `00_original_artifact_checksums.txt` | SHA-256 of every received artifact, taken before any change |
| `01_pip_install_*.log` | Dependency installation into the new `.venv` |
| `02_pip_freeze.txt` | Exact installed versions of the working environment |
| `03_automl_baseline_reload.log` | John's model reloaded with no warnings; 2,000/2,000 saved predictions reproduced |
| `04_unpinned_sklearn_probe.log` | Throwaway environments with newer scikit-learn: missing xgboost → import error; missing pandas → `TypeError` in predict; with both, `InconsistentVersionWarning` on load |
| `05_original_app_baseline_apptest.log` | **Original** `app.py` with real models: both predict joy; HF 97.5%; blank input warned |
| `06_original_app_failure_modes.log` | **Original** `app.py` on temporary broken copies: crashes and unclear errors (defects D2–D6) |
| `08_mutation_checks.log` | Six deliberately injected defects; the default test suite failed for every one |
| `09_fresh_clone_reproducibility.log` | New clone + new `.venv` from the README commands only, then the test suite |
| `10_pytest_default.log`, `junit/pytest_default.xml` | Final default run: unit + local-artifact integration tests |
| `11_pytest_hf_real_model.log`, `junit/pytest_hf.xml` | Real Hugging Face model tests (`pytest -m hf`) |
| `12_streamlit_server_smoke.log` | Real `streamlit run` server: health check and page load |
| `ci/run-<id>.log`, `ci/run-<id>/` | GitHub Actions logs and downloaded `test-results` artifacts (JUnit XML, environment, server smoke) for the first push run and the first real-HF run; all run links are in `TEST_REPORT.md` §4.4 |
| `13_pytest_default_final.log`, `junit/pytest_default_final.xml` | Default run after adding the report §11.11 samples test: 159 passed |
