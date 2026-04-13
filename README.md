# Credit Card Fraud Detection

End-to-end machine learning pipeline for real-time fraud detection on the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Problem

Binary classification on 284,807 transactions with severe class imbalance (0.17% fraud).  
Missing fraud costs ~$500 (bank absorbs loss). False alarms cost ~$10 (customer friction).  
**Primary metric: Recall. Business metric: Total cost = FN×$500 + FP×$10.**

## Approach

| Step | Detail |
|---|---|
| EDA | Class imbalance, amount distributions, correlation heatmap |
| Feature Engineering | `Amount_log` (reduces skew), `Hour` (time-of-day signal) |
| Preprocessing | StandardScaler on Amount/Time, stratified split, SMOTE on train only |
| Models | Logistic Regression → Random Forest → XGBoost → LightGBM → Tuned XGBoost |
| Imbalance handling | `class_weight='balanced'`, `scale_pos_weight`, SMOTE |
| Threshold tuning | Business cost minimization across thresholds (not F1) |
| Explainability | SHAP summary + waterfall plots, feature importance |
| Cross-validation | 5-fold stratified CV on PR-AUC to validate generalization |
| Calibration | Calibration curves to verify probability reliability |
| Deployment | FastAPI with `/predict` and `/predict/batch` endpoints |

## Key Results

- **Best model:** XGBoost (tuned, cost-optimal threshold)
- **Recall:** ~90%+ fraud cases caught
- **Cost savings vs no model:** ~$40,000+ on test set
- **PR-AUC:** significantly above 0.17% random baseline

> Run the pipeline to see exact numbers — they are printed at the end.

## Project Structure

```
├── api/
│   └── app.py               # FastAPI inference server
├── data/
│   └── creditcard.csv       # Raw dataset (not committed)
├── notebooks/
│   └── fraud_detection_pipeline.py   # Full training pipeline
├── outputs/                 # Saved models, scalers, plots (generated)
├── src/
│   ├── data_loader.py       # EDA and visualizations
│   ├── preprocessing.py     # Feature engineering, scaling, SMOTE
│   ├── models.py            # LR, RF, XGBoost, LightGBM, tuning
│   ├── evaluation.py        # Metrics, cost analysis, CV, calibration
│   └── explainability.py    # SHAP values and plots
├── tests/
│   ├── conftest.py          # Pytest fixtures
│   └── test_api.py          # API endpoint tests
├── .github/workflows/
│   └── ci.yml               # GitHub Actions CI
└── requirements.txt
```

## How to Run

**1. Install dependencies**
```bash
pip3 install -r requirements.txt
```

**2. Train models** (saves artifacts to `outputs/`)
```bash
python3 notebooks/fraud_detection_pipeline.py
```

**3. Start the API**
```bash
uvicorn api.app:app --reload --port 8000
```

**4. Run tests**
```bash
pytest tests/ -v
```

**5. API docs:** http://localhost:8000/docs

## Sample API Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"Time": 0, "Amount": 149.62, "V1": -1.36, "V2": -0.07, "V3": 2.54,
       "V4": 1.38, "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
       "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62, "V13": -0.99,
       "V14": -0.31, "V15": 1.47, "V16": -0.47, "V17": 0.21, "V18": 0.03,
       "V19": 0.40, "V20": 0.25, "V21": -0.02, "V22": 0.28, "V23": -0.11,
       "V24": 0.07, "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
       "threshold": 0.3}'
```

## Tech Stack

Python · scikit-learn · XGBoost · LightGBM · imbalanced-learn · SHAP · FastAPI · pytest
