# Analysis inputs for Stage 4

Tables derived from the saved predictions in `results/test_predictions_comparison.csv` (the same 2,000 test
rows and labels as `john_baseline/test_predictions.csv`). No model was run to make them. Regenerate with
`python scripts/export_stage4_inputs.py`. These are raw counts for the evaluation review; they contain no
interpretation.

| File | Contents |
|---|---|
| `automl_per_class.csv`, `huggingface_per_class.csv` | Precision, recall, F1 and support per emotion |
| `automl_confusion_matrix.csv`, `huggingface_confusion_matrix.csv` | Actual (rows) × predicted (columns) counts |
| `automl_top_confusions.csv`, `huggingface_top_confusions.csv` | The 10 most frequent wrong (actual, predicted) pairs, with the share of that actual class |
| `model_agreement.csv` | Rows where each model was right or wrong (sums to 2,000) |
| `huggingface_score_bands.csv` | Hugging Face rows and accuracy by score band |

The AutoML confusion matrix matches John's `confusion_matrix.png`; the AutoML and Hugging Face per-class values
match `evaluation_metrics.json` and `results/huggingface_classification_report.csv`.
