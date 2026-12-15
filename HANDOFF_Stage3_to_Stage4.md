# AIG130 Project 3 — Stage 3 handoff to Abasiubong David (Stage 4) and Josue (Stage 5)

From: Jabed (Stage 3: testing, validation and CI) · Date: 15 December 2026
Package: `Jabed_AIG130_Project3_Stage3_Tested_Handoff.zip`
Repository (public): https://github.com/djud6/aig130-emotion-classification-mlops

Stage 3 is complete. The project now installs reliably, explains its errors instead of crashing, and is
checked by 167 automated tests that GitHub Actions runs on every change. No model was retrained and none
of John's or Christian's results changed. You do not need to install anything to do Stage 4 or Stage 5:
every number you need is in this package as a file.

## 1. Project status

| Component | Owner | Status | Evidence |
|---|---|---|---|
| Dataset loading, TF-IDF, FLAML AutoML, evaluation | John | Implemented | `john_baseline/`, report Section 11 |
| Hugging Face model, comparison, MLflow, Streamlit app | Christian | Implemented | `results/`, `mlflow.db`, `app.py`, report Section 12 |
| Reproducible environment, error handling, 167 tests, GitHub Actions CI | Jabed | Implemented | `tests/`, `.github/workflows/ci.yml`, `TEST_REPORT.md`, `evidence/` |
| Continuous deployment | Jabed | **Proposed only** | `docs/CONTINUOUS_DEPLOYMENT.md` |
| Results interpretation, monitoring plan, ethics, limitations | Abasiubong David | **To do** | Section 3 below |
| Architecture diagram, report assembly, demo coordination | Josue | **To do** | Section 4 below |

Key numbers (all verified against the saved files by the tests):

| Model, same 2,000 test messages | Accuracy | Macro-F1 |
|---|---:|---:|
| John's FLAML AutoML (logistic regression, L1) | 90.50% | 85.93% |
| Christian's Hugging Face DistilBERT (pinned revision) | 62.85% | 48.57% |

## 2. What is in the ZIP

| Item | What it is | Who needs it |
|---|---|---|
| `HANDOFF_Stage3_to_Stage4.md` | This document | Both |
| `Report_Section13_Update.docx` | New report Section 13, corrections to report Sections 3.3, 5, 6, 9.10, 10 and 12.6, a figure list, and a suggested conclusion | Josue |
| `Stage3_Demo_Recording_Script.pdf` | Stage 3's demo segment: scenes, timing, what to say; full and 3-minute versions | Josue |
| `project/` | The complete tested project, identical to the GitHub repository | Both |
| `project/analysis_inputs/` | Per-class metrics, confusion matrices, top confusion pairs, model agreement and HF score bands for **both** models, as CSV | David |
| `project/john_baseline/` | John's original files, unchanged: metrics JSON, test predictions, confusion matrix image | David |
| `project/results/` | Christian's comparison outputs, unchanged | David |
| `project/TEST_REPORT.md` | Test cases, expected and actual results, CI runs, defects, limitations | Both |
| `project/evidence/` | Unedited logs of every run, including GitHub Actions logs and JUnit XML | Josue (evidence register) |
| `project/docs/` | Audit of the received package, CD proposal, short demo plan | Both |

## 3. Abasiubong David — Stage 4: what to do

Your tasks are steps 52–63 in the group guide. The table shows where the data for each step is already prepared.

| Guide step | Task | Use these files |
|---|---|---|
| 52 | Per-class precision, recall and F1 | `analysis_inputs/automl_per_class.csv`, `analysis_inputs/huggingface_per_class.csv` |
| 53 | Accuracy versus macro metrics on imbalanced data | Report Section 7.4 (training counts); the `support` column of the per-class files (test counts) |
| 54 | Most frequently confused emotion pairs | `analysis_inputs/*_confusion_matrix.csv`, `analysis_inputs/*_top_confusions.csv`, `john_baseline/confusion_matrix.png` |
| 55–56 | Compare the two models fairly | `results/comparison_metrics.json` (same rows, same six labels, same metric code); `analysis_inputs/model_agreement.csv` |
| 57 | Monitoring indicators | `analysis_inputs/huggingface_score_bands.csv` (how accuracy changes with the HF score); `docs/CONTINUOUS_DEPLOYMENT.md` step 4 |
| 58–61 | Ground-truth collection, privacy, fairness, human review | Your analysis; note that MLflow logged no message text (report Section 12.4) |
| 62–63 | Send interpretation, tables and captions to Josue | — |

Things to keep accurate:

- The comparison is like-for-like: both models were scored on the same 2,000 rows with the same six labels, and Stage 3 recomputed every metric independently.
- The Hugging Face model was used as published. It was not fine-tuned on this dataset, which is relevant when explaining why it scores lower.
- The monitoring plan is a proposal. Nothing is deployed and nothing is being monitored live.
- The "I love spending time with my friends" → anger error from report Section 11.11 is reproduced by the saved model and is now a regression test. You can cite it as a confirmed example.

## 4. Josue — Stage 5: what to take from Stage 3

1. **Report:** paste Section 13 from `Report_Section13_Update.docx` after Section 12. Apply the table of corrections at its start. Renumber if David's section goes first.
2. **Figures:** seven screenshots are listed under "Figures to capture" in the same document. Jabed captures them; the CI diagram is already in the document as an image.
3. **Demo:** Jabed's segment is about 4½ minutes in full or 3 minutes cut (`Stage3_Demo_Recording_Script.pdf`). The group guide's plan gives Stage 3 the 7:00–9:00 slot; use the 3-minute version to fit.
4. **Evidence register:** Stage 3's evidence is listed in `evidence/README.md`. GitHub Actions runs are linked in `TEST_REPORT.md` §4.4 and visible at https://github.com/djud6/aig130-emotion-classification-mlops/actions.
5. **References to add:** pytest (https://docs.pytest.org), GitHub Actions (https://docs.github.com/actions), Streamlit app testing (https://docs.streamlit.io/develop/api-reference/app-testing).
6. **Architecture diagram:** mark testing and CI as implemented, and continuous deployment and monitoring as proposed.

## 5. Setup (only needed to run the app or tests yourself)

**Option A, no install:** open the files in this ZIP, or browse the repository on GitHub.

**Option B, run it on Windows** (tested on Windows 11). You need Python 3.12 and about 2 GB of disk space.
Unzip `project/` to a **short path** such as `C:\aig130`; long paths break the install on some Windows computers.
Then, in PowerShell inside that folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch -c constraints.txt --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -c constraints.txt
streamlit run app.py          # the app opens in the browser
python -m pytest              # 159 tests, about 1 minute; "159 passed, 8 deselected" is expected
```

- If `py -3.12` is not found, install Python 3.12 from python.org first. Python 3.13 or 3.14 will **not** work: John's model needs scikit-learn 1.6.1.
- The first Hugging Face prediction downloads about 270 MB.
- On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. Linux is tested by CI; macOS has not been tested.

**Option C, get the latest version:** `git clone https://github.com/djud6/aig130-emotion-classification-mlops.git`.
The repository is public, so anyone can read and clone it. To push changes, ask the repository owner to add
you as a collaborator (GitHub → Settings → Collaborators).

## 6. Known issues

- The Hugging Face regression test checks 100 of 2,000 rows. The full comparison script was not re-run because it overwrites `results/`.
- Christian's MLflow record stores file paths from his computer. Metrics and parameters display in `mlflow ui`; artifact links do not open on other machines, but the same files are in `mlartifacts/`.
- The original Stage 2 "Windows blocked scikit-learn" error is fixed by the pinned environment. Its exact cause was not proven; a too-long folder path is the likely explanation.
- Messages over 5,000 characters are rejected by the app.
- Continuous deployment and live monitoring are not implemented.
