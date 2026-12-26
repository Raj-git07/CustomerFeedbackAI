# CustomerFeedbackAI

An end-to-end AI-powered customer feedback analysis system that automatically identifies customer sentiment, complaint category and priority using natural language processing, traditional machine learning and deep learning.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

## Overview

CustomerFeedbackAI transforms unstructured customer feedback into actionable insights through three independent classification tasks:

- **Sentiment Analysis:** Positive, Neutral or Negative.
- **Complaint Classification:** Eight customer complaint categories.
- **Priority Prediction:** High, Medium or Low.

The system includes a reusable inference engine, an interactive Streamlit dashboard, REST API endpoints, batch CSV processing and experimental neural network predictions.

## Features

- Real-time customer feedback analysis
- Multi-task NLP classification
- TF-IDF feature extraction
- Group-aware dataset splitting
- Hyperparameter optimization using GridSearchCV
- Keras ANN with text and structured features
- Traditional ML versus deep learning comparison
- Batch CSV processing and downloadable predictions
- REST API with Swagger documentation
- Automated inference and API tests
- Reproducible dependency management using uv

## Dataset

The project uses a dataset containing 30,000 customer feedback records with nine attributes.

| Attribute | Description |
|---|---|
| feedback_id | Unique feedback identifier |
| feedback_text | Customer feedback message |
| sentiment | Sentiment label |
| complaint_type | Complaint category |
| priority | Priority label |
| channel | Communication channel |
| customer_type | Customer category |
| order_value | Order amount |
| days_as_customer | Customer tenure |

The dataset contains three sentiment classes, eight complaint categories and three priority classes.

## Architecture

```mermaid
flowchart TD
    A[Customer Feedback] --> B[Text Preprocessing]
    B --> C[TF-IDF Feature Extraction]
    C --> D[Sentiment Classifier]
    C --> E[Complaint Classifier]
    C --> F[Priority Classifier]
    C --> G[Experimental Keras ANN]
    H[Optional Customer Metadata] --> G
    D --> I[Unified Inference Engine]
    E --> I
    F --> I
    G --> I
    I --> J[Streamlit Dashboard]
    I --> K[FastAPI REST API]
```

## Machine Learning Workflow

1. Exploratory data analysis and data quality assessment.
2. Text normalization and preprocessing.
3. Group-based training, validation and test splitting.
4. Bag-of-Words and TF-IDF feature exploration.
5. Traditional machine learning model training.
6. Stratified group-aware cross-validation.
7. Hyperparameter optimization.
8. Keras ANN training with early stopping.
9. Validation-based model selection.
10. Held-out test evaluation.
11. Model serialization and application integration.

## Model Performance

### Deployed Models — Held-out Test Set

| Task | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Sentiment | Logistic Regression | 100.00% | 1.0000 |
| Complaint | Logistic Regression | 100.00% | 1.0000 |
| Priority | Multinomial Naive Bayes | 48.91% | 0.4593 |

### Priority Prediction Experiments

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 48.91% | 0.4593 |
| Combined Traditional ML | 48.88% | 0.4644 |
| Text-only ANN | 48.84% | 0.4491 |
| Combined ANN | 48.49% | 0.4542 |
| Dummy Classifier | 32.68% | 0.1642 |

The deployed priority classifier improved test accuracy over the majority-class baseline by 16.23 percentage points.

Model selection was performed using validation results rather than test performance.

### Model Comparison

![Priority Model Comparison](reports/figures/final_priority_comparison.png)

![Traditional ML vs ANN](reports/figures/ml_vs_ann.png)

## Neural Network Architecture

The experimental ANN uses:

- TF-IDF input features
- Optional one-hot encoded categorical features
- Standardized numerical features
- Dense layer with 128 neurons and ReLU activation
- Dropout of 0.3
- Dense layer with 64 neurons and ReLU activation
- Dropout of 0.2
- Softmax output layer
- Adam optimizer
- Sparse categorical cross-entropy loss
- Early stopping and learning rate scheduling

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| NLP | TF-IDF, Bag-of-Words |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Visualization | Matplotlib, Seaborn |
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| Testing | Pytest |
| Model Serialization | Joblib, Keras |
| Dependency Management | uv |

## Project Structure

```text
CustomerFeedbackAI/
├── data/
├── notebooks/
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── preprocessing.py
│   ├── train_ml.py
│   ├── tune_models.py
│   ├── train_ann.py
│   ├── inference.py
│   └── evaluate_models.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_inference.py
│   └── test_api.py
├── app.py
├── api.py
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Raj-git07/CustomerFeedbackAI.git
cd CustomerFeedbackAI
```

Install dependencies using uv:

```bash
uv sync
```

Alternatively, use pip in a Python 3.12 virtual environment:

```bash
pip install -r requirements.txt
```

If trained model artifacts are not included, obtain the original dataset from its authorized source and follow the training instructions below.

## Run the Streamlit Dashboard

```bash
uv run streamlit run app.py
```

Open http://localhost:8501

## Run the FastAPI Backend

```bash
uv run uvicorn api:app --port 8000
```

Swagger documentation:

http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Application information |
| GET | /health | Health check |
| GET | /v1/models | Model information |
| POST | /v1/analyze | Single feedback analysis |
| POST | /v1/analyze/batch | Batch feedback analysis |

### Example Request

```json
{
  "feedback": "My order arrived damaged and I want a refund.",
  "include_ann": true
}
```

The response contains sentiment, complaint type, priority, model probability scores where available, optional ANN predictions and inference latency.

## Reproduce Model Training

Place the authorized dataset at:

```text
data/customer_feedback.csv
```

Execute the notebooks in numerical order to perform exploratory analysis, preprocessing, group-based splitting and baseline training.

Then run:

```bash
uv run python -m src.tune_models
uv run python -m src.train_ann
uv run python -m src.evaluate_models
```

## Testing

After generating or obtaining the required model artifacts:

```bash
uv sync
uv run python -m pytest tests -v
```

The test suite covers preprocessing, model loading, prediction schemas, probability scores, batch processing, invalid inputs, ANN inference and REST API endpoints.

## Limitations

- The dataset contains only 2,154 unique feedback texts across 30,000 records.
- 2,093 unique feedback texts have conflicting priority labels.
- Identical cleaned texts are separated across training, validation and test sets, but near-duplicate patterns may remain.
- Perfect sentiment and complaint classification scores are dataset-specific and do not establish real-world accuracy.
- Priority predictions should support human decisions rather than automatically determine escalation.
- Model probability scores are not calibrated guarantees of correctness.
- The API is designed for local demonstration and does not include production authentication or rate limiting.

## Future Improvements

- Collect more diverse and consistently labeled feedback.
- Evaluate on independently collected real-world data.
- Explore semantic embeddings and transformer-based classifiers.
- Add probability calibration and uncertainty estimation.
- Implement model monitoring and data drift detection.
- Introduce asynchronous batch processing and production security.

## Author

**Raj Keshari**

B.Tech, Electrical Engineering — NIT Srinagar

GitHub: https://github.com/Raj-git07

Developed as an end-to-end AI Engineering Capstone Project.