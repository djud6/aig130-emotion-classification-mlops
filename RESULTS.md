# Christian Stage 2 — Results and handoff

## What was completed

- Loaded and tested the selected Hugging Face classifier, `shivvamm/emotion-distilbert-finetuned`, pinned to revision `f2b363b0bcfa07a37d153d2483475c6850b653b6` (MIT license listed on its model card).
- Ran Hugging Face inference on the same 2,000 saved test examples used in John’s baseline results.
- Recomputed John’s metrics from his saved test prediction CSV. The recomputed metrics match the values in his `evaluation_metrics.json` (to rounding precision).
- Logged aggregate parameters, metrics and non-text summary artifacts in MLflow.
- Prepared a Streamlit app with both model choices, blank-input handling, model identification and a displayed Hugging Face score.

## Test-set comparison

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|
| John AutoML, saved predictions | 90.50% | 86.36% | 85.54% | 85.93% |
| Hugging Face, rerun on same rows | 62.85% | 58.77% | 46.11% | 48.57% |

On this test split, the Hugging Face model scored below John’s saved AutoML baseline. Its lowest class F1 scores were for surprise (23.26%) and love (26.67%). This comparison is evidence about these data and this model revision, not a guarantee about future feedback.

## Evidence files

- `results/test_predictions_comparison.csv`: text, actual label, both predictions, and Hugging Face score for all test rows.
- `results/metrics_comparison.csv`: side-by-side aggregate metrics.
- `results/huggingface_classification_report.csv`: Hugging Face per-class precision, recall, F1 and support.
- `results/huggingface_confusion_matrix.csv`: actual-versus-predicted counts.
- `results/comparison_metrics.json`: model revision, license, methods and results.
- `results/mlflow_run.json`, `mlflow.db`, and `mlartifacts/`: tracking record and logged summary artifacts.

## Verification limit

The model comparison used John’s saved AutoML predictions because this Windows runtime blocked a native scikit-learn component while loading the serialized estimator. The baseline metrics recomputed from those saved predictions match John’s metrics file, but the AutoML estimator was not freshly loaded and rerun here. Separately, the Streamlit app was manually verified on Windows using “i am happy with the result.” Both model choices predicted joy, and the Hugging Face choice displayed a 97.5% score. Successful screenshots are included in the group report. The earlier local HTTP health check could not connect from the sandbox; that sandbox check does not override the successful manual app screenshots.
