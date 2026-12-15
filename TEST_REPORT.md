# Stage 3 Test Report — Testing, Validation and Continuous Integration

AIG130 Project 3 · Emotion classification with AutoML, Hugging Face and MLOps · Stage 3 (Jabed)
Execution date: 2026-12-15 · Host: Windows 11 Pro · Python 3.12.14 · scikit-learn 1.6.1 ·
torch 2.15.0+cpu · transformers 5.27.1 · FLAML 2.8.0 · streamlit 1.68.0 · pytest 9.2.0
(full list: `evidence/02_pip_freeze.txt`)

## 1. Objectives

1. **Reproducibility**: can another developer build the environment and run the app?
2. **Correctness under normal and unexpected conditions**: valid predictions, and clear messages for bad input,
   bad configuration, missing/corrupted artifacts, download failures and unexpected model output.
3. **Regression protection**: will automated checks catch changes that break existing behaviour or saved results?

**Scope.** This is *functional software validation*: whether the pipeline code behaves as specified. It is
not *statistical model evaluation*. Model accuracy (John 90.50%, Hugging Face 62.85% on 2,000 test rows) was
measured in Stages 1–2. Stage 3 only checks that those numbers are consistent with the saved predictions and
that the real models still reproduce them.

## 2. Method

- **Audit first** (`docs/STAGE3_AUDIT.md`). The received package was committed unchanged and its files were
  checksummed. The original app was run with real models, and its failure behaviour was recorded, before any
  code changed.
- **Refactor for testability.** Prediction logic moved into `predictor.py`; `app.py` keeps the same interface.
- **Three test tiers**, chosen with pytest markers:

| Tier | Marker / location | Uses | Runs | Count |
|---|---|---|---|---:|
| Unit | `tests/unit/` | Mocks, fakes, and a tiny scikit-learn stand-in model fitted on 6 sentences | Default and CI | 122 |
| Integration | `integration`, `tests/integration/` | **John's real artifacts**, the saved results and the MLflow DB; no network | Default and CI | 37 |
| Hugging Face | `hf`, `tests/integration/` | **The real pinned DistilBERT model** (download about 270 MB) | `pytest -m hf` and the manual CI job | 8 |

**Unit tests are not evidence of real model inference.** They verify logic and error handling. Real inference
evidence comes only from the integration and `hf` tiers and from the app smoke tests.

- **Streamlit testing**: `streamlit.testing.v1.AppTest` drives `app.py` (typing text, choosing a model,
  clicking the button) with mocked loaders (unit) and real models (integration and hf).
  `scripts/smoke_test_server.py` starts the real `streamlit run` server.
- **Independent metric check**: saved metrics are recomputed with `sklearn.metrics`, a different implementation
  from the hand-written code in `run_comparison.py`.
- **Test-effectiveness check (mutation testing)**: six defects were injected deliberately to confirm that the
  suite fails (§4.3).

## 3. Test cases

Status values are from the executions in §4. "Mock" means no real model was used.

### 3.1 Preprocessing and input validation (`test_input_and_preprocessing.py`, mock)

| Case | Expected | Actual | Status |
|---|---|---|---|
| Lowercase, trim, collapse spaces/tabs/newlines (6 cases); idempotent | Normalised text | As expected | Pass |
| Empty or whitespace-only input (3 cases) | `InvalidInputError` "Please enter a message first." | As expected | Pass |
| Non-text input: None, int, float, bytes, list, dict | `InvalidInputError` "Input must be text" | As expected | Pass |
| 5,000 characters accepted; 5,001 rejected | Boundary respected | As expected | Pass |

### 3.2 Configuration (`test_config.py`, no model)

| Case | Expected | Actual | Status |
|---|---|---|---|
| Project `model_config.json` | Loads; pinned revision `f2b363b…` and 6 labels | As expected | Pass |
| Missing file / invalid JSON / not an object | `ConfigError` naming the problem | As expected | Pass |
| Each required key missing; empty or non-string `model_id` | `ConfigError` naming the key | As expected | Pass |
| Revision `main`, short hash, uppercase, empty, None | Rejected: must be a 40-character commit hash | As expected | Pass |
| Labels empty, a string, duplicated, blank, or non-string | `ConfigError` | As expected | Pass |

### 3.3 AutoML path (`test_automl_path.py`, mock and stand-in model)

| Case | Expected | Actual | Status |
|---|---|---|---|
| Valid artifacts in John's layout | Model, fitted vectorizer and mapping returned | As expected | Pass |
| Each of 3 files missing | `ArtifactError` naming the file | As expected | Pass |
| Model or vectorizer corrupted / empty (4 cases) | `ArtifactError` "Could not load … corrupted" | As expected | Pass |
| Unfitted vectorizer; object without `predict()` | Rejected | As expected | Pass |
| Mapping invalid / empty / wrong types; mapping ≠ config labels | `ArtifactError` | As expected | Pass |
| Inference preprocessing | `transform()` called once with cleaned text; `fit`/`fit_transform` unavailable on the mock | As expected | Pass |
| Vocabulary and IDF unchanged after predicting new words | Vectorizer not refitted | As expected | Pass |
| Model returns numpy int, `np.int64`, or `'2'` | Mapped to a valid label; `{'label', 'score': None}` | As expected | Pass |
| Unknown ID (9, -1); malformed output (empty, None, text); label outside config | `UnexpectedOutputError` | As expected | Pass |
| Invalid input | Rejected before `transform`/`predict` is called | As expected | Pass |

### 3.4 Hugging Face path (`test_hf_path.py`, fake pipeline)

| Case | Expected | Actual | Status |
|---|---|---|---|
| Pipeline creation | `text-classification` with the configured model ID **and pinned revision** | As expected | Pass |
| Loader raises OSError / ValueError / RuntimeError | `ModelLoadError` mentioning the internet connection and revision; original cause kept | As expected | Pass |
| Prediction call | Raw text passed with `truncation=True` | As expected | Pass |
| Valid outputs (case/whitespace in label, int or string score, multiple results) | Normalised `{label, score}` | As expected | Pass |
| 14 invalid outputs: empty, dict, None, missing keys, `LABEL_1`, unknown label, non-numeric score, score > 1, < 0, NaN, inf | `UnexpectedOutputError` | As expected | Pass |

### 3.5 Streamlit interface, mocked loaders (`test_app_ui.py`)

| Case | Expected | Actual | Status |
|---|---|---|---|
| Startup | Title, caption, text area, model options `[John AutoML, Hugging Face]`, button; no model loaded yet | As expected | Pass |
| Blank input × both models (6 cases) | Warning only; no model loaded | As expected | Pass |
| AutoML prediction | "Predicted emotion: joy", "Model used: John AutoML", cleaned text sent to vectorizer | As expected | Pass |
| HF prediction | Label, "Model score: 97.5%", raw text with truncation | As expected | Pass |
| Too-long input; missing artifact; HF offline; `LABEL_1` output; unexpected MemoryError | Readable error; no uncaught exception | As expected | Pass |
| Missing / invalid / unpinned config (3 cases) | Error shown, app stops before the controls, no traceback | As expected | Pass |

### 3.6 Real artifacts and saved results (`integration`)

| Case | Expected | Actual | Status |
|---|---|---|---|
| Load John's model and vectorizer | No `InconsistentVersionWarning`; `LRL1Classifier`; 10,000-term vocabulary | As expected | Pass |
| Installed scikit-learn | 1.6.1 | 1.6.1 | Pass |
| Mapping order equals config labels | Equal | Equal | Pass |
| Known examples, including "i am happy with the result." | joy / joy / anger | As expected | Pass |
| John's six sample messages from the group report §11.11 | joy, sadness, anger, fear, **anger** (his known error on a love message), surprise | Identical | Pass |
| Unusual text: nonsense, digits only, accents, one letter, punctuation only, 4,500 characters | A valid label | As expected | Pass |
| **Regression:** app code path on all 2,000 saved test rows | Identical to John's saved predictions; vectorizer not refitted | 2,000/2,000 identical | Pass |
| Original-file SHA-256 (8 files) | Unchanged | Unchanged | Pass |
| John's metrics recomputed from his predictions | Match `evaluation_metrics.json` (within 1e-9) | Match | Pass |
| Comparison CSV aligns row by row with John's CSV; HF labels and scores valid | Aligned; scores in [0, 1] | As expected | Pass |
| AutoML and HF metrics recomputed vs JSON and CSV summaries | Match within 1e-9 | Match | Pass |
| HF per-class report and confusion matrix recomputed | Match; matrix sums to 2,000 | Match | Pass |
| Results produced by the currently pinned model ID and revision | Equal | Equal | Pass |
| MLflow DB metrics and params vs results JSON | Match | Match | Pass |
| App with real AutoML model (AppTest) | "Predicted emotion: joy", no error | As expected | Pass |

### 3.7 Real Hugging Face model (`hf`)

| Case | Expected | Actual | Status |
|---|---|---|---|
| Model's `id2label` equals the config labels | Equal | Equal | Pass |
| Stage 2 example "i am happy with the result." | joy, score 0.975 ± 0.001 | joy, within tolerance | Pass |
| Varied inputs, including 4,500 characters (truncated) | Valid label; score in [0, 1] | As expected | Pass |
| **Regression:** first 100 rows of Christian's saved HF predictions | Same labels; scores within 1e-3 | 100/100 | Pass |
| App with real HF model (AppTest) | joy, "Model score: 97.5%" | As expected | Pass |

### 3.8 Server smoke test (`scripts/smoke_test_server.py`)

| Case | Expected | Actual | Status |
|---|---|---|---|
| `streamlit run app.py` headless | `/_stcore/health` returns `ok`; `/` returns 200 with the Streamlit page | 200 `ok`; 200, 7,863 bytes | Pass |

## 4. Execution summary (real runs)

### 4.1 Commands and outcomes

| Command | Outcome | Evidence |
|---|---|---|
| `python scripts/verify_automl_baseline.py` | 2,000/2,000 predictions reproduced; accuracy 0.9050 | `evidence/03` |
| Original `app.py` via AppTest, real models | Both models: joy; HF 97.5%; blank input warned | `evidence/05` |
| `python -m pytest -v --junitxml=…` | **153 passed, 8 deselected (hf), 57 s** | `evidence/10`, `junit/pytest_default.xml` |
| `python -m pytest -m hf -v --junitxml=…` | **8 passed, 153 deselected, 63 s** | `evidence/11`, `junit/pytest_hf.xml` |
| `python scripts/smoke_test_server.py` | Health `ok`; page 200; exit code 0 | `evidence/12` |
| `python -m pytest -v` after adding the report §11.11 samples test | **159 passed, 8 deselected, 30 s** | `evidence/13`, `junit/pytest_default_final.xml` |
| Fresh clone + new `.venv` + `python -m pytest` | See §4.2 | `evidence/09` |
| GitHub Actions, Ubuntu (push and manual runs) | See §4.4 | `evidence/ci/` |

All tests passed on Windows and on Ubuntu CI: 161 in the runs above, 167 after the report §11.11 samples test was added (§3.6). No tests were skipped or marked as expected failures.

### 4.2 Fresh-clone reproducibility

The repository was cloned into a new folder (`C:\Users\David\s3clean`). A new Python 3.12 `.venv` was built
using only the README commands (CPU torch with constraints, then `requirements-dev.txt` with constraints), and
`python -m pytest` was run: **153 passed, 8 deselected, 112 s**. The SHA-256 of John's artifacts in the clone
matched the originals, which confirms that `.gitattributes` prevents line-ending changes. Pip's own download
cache was shared with the first install. This proves the pinned versions resolve, not that every download
is still available from a cold cache. The first GitHub Actions run (§4.4) did that on a clean Ubuntu runner.

### 4.3 Mutation checks: do the tests detect regressions?

| Injected defect | Failing tests |
|---|---:|
| Vectorizer refitted on input (`fit_transform` instead of `transform`) | 26 |
| Lowercasing removed from `clean_text` | 4 |
| Revision-pin check removed | 5 |
| HF score range check removed | 4 |
| App blank-input check removed | 6 |
| AutoML label read from the wrong mapping key | 12 |

Every defect was detected (`evidence/08_mutation_checks.log`). Removing lowercasing is caught only by unit
tests, not by the 2,000-row regression test, because John's vectorizer lowercases internally. That change
would not alter real predictions.

### 4.4 GitHub Actions (continuous integration)

Repository: https://github.com/djud6/aig130-emotion-classification-mlops (public). Runner: `ubuntu-latest`,
Python 3.12.16, with the same package versions as the local environment (scikit-learn 1.6.1, torch 2.15.0+cpu,
transformers 5.27.1, FLAML 2.8.0; see `environment.txt` in each run folder).

| Run | Trigger | Jobs | Result |
|---|---|---|---|
| [49646456172](https://github.com/djud6/aig130-emotion-classification-mlops/actions/runs/49646456172) | push (first push) | Tests: **153 passed, 8 deselected, 6.95 s**; server smoke: health `ok`, page 200; whole run 119 s | Success |
| [49646919114](https://github.com/djud6/aig130-emotion-classification-mlops/actions/runs/49646919114) | manual, `run_hf=true` | Tests: 153 passed; **real HF job: 8 passed, 14.34 s** (weights downloaded fresh at the pinned revision) | Success |
| [49647815371](https://github.com/djud6/aig130-emotion-classification-mlops/actions/runs/49647815371) | push (action-version fix) | Tests: 153 passed, 6.25 s; server smoke passed; no warnings | Success |
| [49648223223](https://github.com/djud6/aig130-emotion-classification-mlops/actions/runs/49648223223) | manual, `run_hf=true` | Tests: 153 passed, 5.83 s; **real HF job: 8 passed, 10.03 s**, weights loaded from the `actions/cache` copy; no warnings | Success |
| [49651222631](https://github.com/djud6/aig130-emotion-classification-mlops/actions/runs/49651222631) | push (report §11.11 samples test) | Tests: **159 passed, 8 deselected**; server smoke passed | Success |

The first two runs gave a warning that `actions/upload-artifact@v4` targets the deprecated Node.js 20. The
workflow was moved to `upload-artifact@v7` and `cache@v6` (Node.js 24), and the later runs passed without the
warning. Logs and the downloaded `test-results` artifacts (JUnit XML, environment, server smoke output) for the
first two runs are in `evidence/ci/`.

## 5. Defects and resolutions

| ID | Defect (found in the audit) | Resolution | Verified by |
|---|---|---|---|
| D1 | Unpinned dependencies; no Python version. The pickles need scikit-learn 1.6.1; newer versions give `InconsistentVersionWarning`; xgboost and pandas are hidden requirements | Python 3.12; `scikit-learn==1.6.1`; `constraints.txt`; documented setup | Real-artifact tests, `evidence/03`, `evidence/04`, fresh clone |
| D2 | Missing or invalid config crashed the app before it rendered | `load_config` raises `ConfigError`; the app shows the error and stops | `test_bad_config_shows_error_instead_of_crashing`, config tests |
| D3 | Missing config keys gave "could not be completed: 'revision'" | Required keys and types validated; revision must be a commit hash | `test_config.py` |
| D4 | Corrupted artifact gave "could not be completed: 110" | `ArtifactError` names the file and the likely cause | `test_corrupted_artifact` |
| D5 | Unknown label ID gave "could not be completed: '1'" | Mapping checked against the config at load time; ID checked at prediction time | `test_label_mapping_must_match_config`, `test_unknown_label_id` |
| D6 | Offline HF load gave a misleading "Unrecognized model" | `ModelLoadError` mentions the connection, cache and revision | `test_load_failure_becomes_model_load_error`, UI test |
| D7 | Logic embedded in the UI; no tests | `predictor.py`; 167 tests; CI | This report |
| D8 | HF output not validated | `parse_hf_output` checks the structure, label set and score range | `test_invalid_outputs` |
| D9 | MLflow record stores absolute paths from Christian's PC | **Not fixed**, to preserve the original run. Documented in the README | `test_mlflow_record_matches_results` checks the contents |

**Original "Windows blocked a scikit-learn native component" problem.** It did not occur in the pinned
environment. Root cause unconfirmed: this PC has Windows long paths disabled, and an early probe in a very
long directory produced similar import errors, so path length is a plausible cause, but this was not proven.

## 6. Known limitations

- Tests ran on Windows (locally) and Ubuntu (CI). macOS was not tested.
- CI checks the code; it does not deploy anything (§8).
- The HF regression covers 100 of 2,000 rows to keep the run short. The full set is covered by
  `run_comparison.py`, which was not re-run because it overwrites results.
- Hugging Face tests depend on the Hugging Face Hub being reachable on first run.
- Mutation testing was manual (6 mutants), not a full mutation-testing tool.
- No load or performance testing; the app is a single-user prototype.

## 7. Testing, reproducibility and MLOps

MLOps treats a model as software that must be rebuilt, verified and released repeatedly, not just evaluated
once. The project shows why. John's model was correct but could not be reloaded until its environment was
pinned, so reproducibility is a precondition for every later stage. Pinning versions (`constraints.txt`, the
HF commit revision) makes runs repeatable. The integration tests show that the deployed code path reproduces
the recorded evaluation (2,000/2,000 AutoML, 100/100 HF), linking the app to the MLflow-tracked experiment. CI
runs these checks on every change in a clean environment, so a dependency upgrade or code edit that breaks
loading, preprocessing or labels is caught before a release, not by a user.

## 8. Implemented vs proposed

| Component | Status |
|---|---|
| Reproducible environment (Python 3.12, pins, constraints) | Implemented and verified (§4.2) |
| Input, config, artifact and output validation | Implemented and tested |
| Automated tests (unit, integration, real-model) | Implemented and executed |
| Streamlit AppTest and server smoke tests | Implemented and executed |
| GitHub Actions CI (`.github/workflows/ci.yml`) | Implemented and running on every push and pull request (§4.4) |
| Continuous deployment, monitoring and drift detection | **Proposed only**: `docs/CONTINUOUS_DEPLOYMENT.md` |

**Running the real-model CI job again:** on GitHub, open Actions → CI → *Run workflow*, tick *run_hf*, then run it.
