# Christian — Stage 2 integration

This package adds a Hugging Face path beside John’s saved AutoML baseline, compares both models on the same saved 2,000-row test split, records aggregate metrics in MLflow, and provides a Streamlit demo.

## Model details
- Model ID: `shivvamm/emotion-distilbert-finetuned`
- Pinned revision: `f2b363b0bcfa07a37d153d2483475c6850b653b6`
- License listed on model card: MIT
- Labels: sadness, joy, love, anger, fear, surprise
- Hugging Face model page: https://huggingface.co/shivvamm/emotion-distilbert-finetuned

## Compare models
1. Install the packages in `requirements.txt` in a Python environment. A CPU-only PyTorch install is sufficient; the Hugging Face weights download the first time.
2. Run `python run_comparison.py` from this folder.
3. Open `results/metrics_comparison.csv`, `results/comparison_metrics.json`, the classification report, confusion matrix, and `results/mlflow_run.json`.
4. To view MLflow, run `mlflow ui --backend-store-uri sqlite:///./mlflow.db` and open the local URL printed in the terminal.

The script evaluates the Hugging Face model against John’s saved predictions on the same 2,000 test messages and actual labels. It recomputes John’s metrics from his prediction CSV and compares them with his metrics JSON; the recomputed values match. This Windows host blocked a scikit-learn native extension while loading John’s serialized model, so this run did not freshly reload or rerun his classifier. On a standard Python environment, the app’s AutoML path requires the included scikit-learn, FLAML, and XGBoost dependencies. Hugging Face uses its tokenizer on raw text with truncation. The script saves row-level predictions locally, but logs only aggregate metrics and summary artifacts to MLflow; it does not log feedback text.

## Observed comparison

Both models were compared on John’s same 2,000 saved test rows. John AutoML: accuracy 90.50%, macro-F1 85.93%. Hugging Face: accuracy 62.85%, macro-F1 48.57%. On this split, the Hugging Face model scored lower. See `RESULTS.md` and the per-class result files.

The AutoML test predictions were taken from John’s saved CSV because this Windows runtime blocked a native scikit-learn component during model loading. The saved-prediction metrics were recomputed and match John’s metrics file. The Streamlit app was manually verified on Windows using the example “i am happy with the result.” Both model choices predicted joy; the Hugging Face app displayed a 97.5% score. Screenshots of both successful predictions are included in the group report. The sandbox itself could not connect to the app through its local HTTP health check; that environment limitation is separate from the successful manual verification.

## Run the Streamlit demo
Run `streamlit run app.py` from this folder. The app supports both models, rejects blank input, names the model used, and reports the Hugging Face score. The first Hugging Face prediction downloads model weights if they are not cached.

## Package contents
- `app.py`: Streamlit UI.
- `run_comparison.py`: reproducible evaluation and MLflow logging.
- `model_config.json`: model ID, pinned revision, license note, labels.
- `john_baseline/`: John’s original model artifacts and README, copied from the supplied handoff ZIP.
- `RESULTS.md`: summary of what ran and the measured results.
- `results/`: actual comparison outputs from the 2,000-row evaluation.
- `mlflow.db` and `mlartifacts/`: local MLflow run record and non-text summary artifacts.

## Known limitations
This is an educational prototype. The model can misclassify sarcasm, mixed emotions, or context-dependent writing; its score is not calibrated certainty. The baseline’s existing test results are preserved. Review the model card and license before reuse beyond this coursework.
