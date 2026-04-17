# Credit Card Fraud Detection

End-to-end machine learning system for scoring credit card transactions, catching fraud early, and minimizing business loss on the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The project includes training, threshold optimization, explainability, monitoring ideas, and a FastAPI inference service.

## Problem

Fraud detection means deciding which transactions should be flagged for review before the bank absorbs a loss. In this dataset there are 284,807 transactions, but only 492 are fraud, so a naive model can look accurate while missing the cases that matter.

Missing fraud is expensive because the bank absorbs the chargeback and customer trust takes a hit. False alarms are cheaper, but too many create friction and block legitimate customers.

- Fraud rate: `0.1727%`
- False negative cost: `~$500`
- False positive cost: `~$10`
- Primary ML metric: `Recall`
- Business metric: `Total cost = FN x $500 + FP x $10`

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

- **Best model:** Tuned XGBoost
- **Deployment threshold:** `0.0496` (`~0.05`, chosen by cost minimization)
- **Recall:** `88.78%` (`87/98` fraud cases caught)
- **Precision:** `72.50%`
- **PR-AUC:** `0.8800`
- **Total business cost:** `$5,830`
- **Savings vs no model:** `$43,170` on the held-out test set

## Why It Matters

- A default `0.50` threshold would miss more fraud and cost more money.
- The tuned model at `0.05` cuts estimated loss from `$8,140` to `$5,830` compared with the same model at `0.50`.
- The system is deployable: it saves the trained model and scaler, exposes API endpoints, and includes monitoring guidance for drift and retraining.

## Explainability Highlights

- The strongest fraud signals were low values in anonymized PCA features such as `V14`, `V12`, and `V10`, which likely capture suspicious transaction behavior patterns.
- Amount and time-derived features add context, but the anonymized behavioral features drive most of the model lift.
- SHAP is included for both global explainability and single-transaction investigation.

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
The API loads `outputs/xgb_tuned.pkl` and `outputs/scaler.pkl` created by the training step.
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
       "threshold": 0.05}'
```

## Results

Built a fraud detection system with tuned XGBoost and cost-optimized thresholding, catching `88.78%` of fraud on the test set while reducing estimated fraud cost by `28.4%` versus the same model at a default `0.50` threshold.

<p align="center">
  <img src="docs/images/threshold_optimization.png" alt="Threshold optimization curve" width="48%" />
  <img src="docs/images/confusion_matrix.png" alt="Confusion matrix for tuned XGBoost" width="48%" />
</p>

<p align="center">
  <img src="docs/images/pr_curves.png" alt="Precision-recall curves for all models" width="48%" />
  <img src="docs/images/shap_summary.png" alt="SHAP summary plot for tuned XGBoost" width="48%" />
</p>

These visuals show the full story:

- The threshold optimization curve justifies deploying at `~0.05` instead of the default `0.50`.
- The confusion matrix makes the fraud-caught versus false-alarm tradeoff easy to explain.
- The precision-recall curve highlights why tuned XGBoost is the strongest model for an imbalanced fraud dataset.
- The SHAP summary adds explainability so the model is not just accurate, but interpretable.

## Tech Stack

Python · scikit-learn · XGBoost · LightGBM · imbalanced-learn · SHAP · FastAPI · pytest
