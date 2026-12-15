
JOHN'S AIG130 PROJECT 3 - AUTOML HANDOFF

Project:
AI-Powered Student Feedback Emotion Classification System

Dataset:
Hugging Face dair-ai/emotion

Dataset splits:
Training: 16,000
Validation: 2,000
Testing: 2,000

Implementation:
- Text cleaning using Python regular expressions
- TF-IDF feature extraction
- FLAML AutoML classification
- Selected estimator: lrl1
- Six emotion categories

Saved files:
- emotion_automl_model.joblib
- tfidf_vectorizer.joblib
- evaluation_metrics.json
- test_predictions.csv
- confusion_matrix.png
- label_mapping.json

Important integration instructions:
1. Load emotion_automl_model.joblib using joblib.
2. Load tfidf_vectorizer.joblib using joblib.
3. Apply the same clean_text preprocessing function.
4. Transform incoming text using the fitted TF-IDF vectorizer.
5. Pass the transformed features to the saved model's predict method.
6. Convert predicted label IDs using label_mapping.json.

Do not fit a new TF-IDF vectorizer on incoming prediction data.

The original Colab notebook contains the full implementation and
should be shared separately with this package.

The model is a project prototype and has not been validated
for production or high-stakes decisions.
