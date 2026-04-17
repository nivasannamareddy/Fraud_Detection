# notebooks/fraud_detection_pipeline.py
# ============================================================
# END-TO-END FRAUD DETECTION PIPELINE
# Dataset: Credit Card Fraud Detection (Kaggle)
# Author: [Your Name]
# ============================================================
# Run as: jupyter nbconvert --to notebook --execute this file
# Or convert to .ipynb with: jupytext --to notebook this file
# ============================================================

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import joblib
warnings.filterwarnings('ignore')

from src.data_loader import (
    load_data, plot_class_distribution, plot_amount_distribution,
    plot_correlation_heatmap, plot_top_feature_distributions
)
from src.preprocessing import prepare_features, split_data, apply_smote
from src.models import (
    train_logistic_regression, train_random_forest,
    train_xgboost, train_lightgbm, tune_xgboost, save_model
)
from src.evaluation import (
    evaluate_model, compare_models_table, compute_cost,
    cost_threshold_analysis, plot_confusion_matrix,
    plot_roc_curves, plot_precision_recall_curves,
    error_analysis, baseline_comparison,
    cross_validate_model, plot_calibration_curve
)
from src.explainability import (
    plot_feature_importance, compute_shap_values,
    plot_shap_summary, plot_shap_waterfall, summarize_shap_drivers
)
from src.drift import ks_drift_test, psi_report, plot_drift

OUTPUTS = "outputs"

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'creditcard.csv')
print(f"Using local dataset at: {DATA_PATH}")

# ============================================================
# SECTION 1: PROBLEM DEFINITION
# ============================================================
print("""
╔══════════════════════════════════════════════════════════╗
║         FRAUD DETECTION — PROBLEM DEFINITION             ║
╠══════════════════════════════════════════════════════════╣
║  Type:    Binary Classification (Fraud / Not Fraud)      ║
║  Challenge: Severe class imbalance (~0.17% fraud)        ║
╠══════════════════════════════════════════════════════════╣
║  FALSE NEGATIVE (missed fraud):                          ║
║    → Bank absorbs the financial loss (~$500/case)        ║
║    → Damages customer trust if fraud goes undetected     ║
║                                                          ║
║  FALSE POSITIVE (false alarm):                           ║
║    → Legitimate customer is blocked (~$10 friction cost) ║
║    → Frustrating but recoverable                         ║
╠══════════════════════════════════════════════════════════╣
║  PRIMARY METRIC: Recall (catch as much fraud as possible)║
║  SECONDARY:      Precision (avoid too many false alarms) ║
║  BUSINESS METRIC: Total cost = FN×$500 + FP×$10         ║
╚══════════════════════════════════════════════════════════╝
""")

# ============================================================
# SECTION 2: DATA LOADING & EDA
# ============================================================
print("\n" + "="*60)
print("SECTION 2: DATA LOADING & EDA")
print("="*60)

df = load_data(DATA_PATH)
print(f"\nFeatures: {df.columns.tolist()}")
print(f"\nBasic stats:\n{df.describe().T[['mean','std','min','max']].round(3)}")

plot_class_distribution(df, save_path=f"{OUTPUTS}/01_class_distribution.png")
plot_amount_distribution(df, save_path=f"{OUTPUTS}/02_amount_distribution.png")
top_features = plot_correlation_heatmap(df, save_path=f"{OUTPUTS}/03_correlation_heatmap.png")
plot_top_feature_distributions(df, top_features, save_path=f"{OUTPUTS}/04_feature_distributions.png")

print("""
EDA Business Insights:
  1. Fraud transactions tend to have LOWER amounts on average
     → Fraudsters test cards with small amounts before large purchases
  2. V14, V10, V12 show strongest negative correlation with fraud
     → These PCA components likely encode spending velocity or merchant type
  3. No missing values — dataset is clean (pre-processed by Kaggle)
  4. Time feature shows fraud occurs throughout the day — no clear time pattern
""")

# ============================================================
# SECTION 3: PREPROCESSING
# ============================================================
print("\n" + "="*60)
print("SECTION 3: PREPROCESSING")
print("="*60)

result = prepare_features(df)
X, y, scaler = result.X, result.y, result.scaler
X_train, X_test, y_train, y_test = split_data(X, y)

# Save scaler for API use
joblib.dump(scaler, f"{OUTPUTS}/scaler.pkl")
print("Scaler saved.")

# SMOTE version of training data
X_train_smote, y_train_smote = apply_smote(X_train, y_train)

# ============================================================
# SECTION 4: BASELINE MODEL — LOGISTIC REGRESSION
# ============================================================
print("\n" + "="*60)
print("SECTION 4: BASELINE — LOGISTIC REGRESSION")
print("="*60)

lr_model = train_logistic_regression(X_train, y_train)
lr_result = evaluate_model(lr_model, X_test, y_test, threshold=0.5, model_name="Logistic Regression")

# ============================================================
# SECTION 5: ADVANCED MODELS
# ============================================================
print("\n" + "="*60)
print("SECTION 5: ADVANCED MODELS")
print("="*60)

print("\n--- Random Forest (class_weight='balanced') ---")
rf_model = train_random_forest(X_train, y_train)
rf_result = evaluate_model(rf_model, X_test, y_test, threshold=0.5, model_name="Random Forest")

print("\n--- XGBoost (scale_pos_weight) ---")
xgb_model = train_xgboost(X_train, y_train)
xgb_result = evaluate_model(xgb_model, X_test, y_test, threshold=0.5, model_name="XGBoost")

print("\n--- XGBoost + SMOTE ---")
xgb_smote_model = train_xgboost(X_train_smote, y_train_smote, scale_pos_weight=1.0)
xgb_smote_result = evaluate_model(xgb_smote_model, X_test, y_test, threshold=0.5, model_name="XGBoost+SMOTE")

print("\n--- LightGBM ---")
lgbm_model = train_lightgbm(X_train, y_train)
lgbm_result = evaluate_model(lgbm_model, X_test, y_test, threshold=0.5, model_name="LightGBM")

# ============================================================
# SECTION 6: HYPERPARAMETER TUNING
# ============================================================
print("\n" + "="*60)
print("SECTION 6: HYPERPARAMETER TUNING — XGBoost")
print("="*60)

xgb_tuned = tune_xgboost(X_train, y_train, n_iter=20, cv=3)
xgb_tuned_result = evaluate_model(xgb_tuned, X_test, y_test, threshold=0.5, model_name="XGBoost Tuned")
save_model(xgb_tuned, f"{OUTPUTS}/xgb_tuned.pkl")

# ============================================================
# SECTION 7: THRESHOLD OPTIMIZATION
# ============================================================
print("\n" + "="*60)
print("SECTION 7: THRESHOLD OPTIMIZATION (BUSINESS-DRIVEN)")
print("="*60)

print("\nFinding cost-optimal threshold for XGBoost Tuned...")
optimal_threshold = cost_threshold_analysis(
    xgb_tuned_result['proba'], y_test,
    fn_cost=500, fp_cost=10,
    save_path=f"{OUTPUTS}/05_threshold_optimization.png"
)

# Re-evaluate at optimal threshold
xgb_optimal_result = evaluate_model(
    xgb_tuned, X_test, y_test,
    threshold=optimal_threshold,
    model_name=f"XGBoost Tuned (t={optimal_threshold:.2f})"
)

# ============================================================
# SECTION 8: FULL MODEL COMPARISON
# ============================================================
print("\n" + "="*60)
print("SECTION 8: MODEL COMPARISON TABLE")
print("="*60)

all_results = [lr_result, rf_result, xgb_result, xgb_smote_result, lgbm_result, xgb_tuned_result, xgb_optimal_result]
comparison_df = compare_models_table(all_results, y_test)
comparison_df.to_csv(f"{OUTPUTS}/model_comparison.csv", index=False)

# ============================================================
# SECTION 8b: CROSS-VALIDATION
# ============================================================
print("\n" + "="*60)
print("SECTION 8b: CROSS-VALIDATION (5-Fold PR-AUC)")
print("="*60)

for name, mdl in [("Logistic Regression", lr_model), ("Random Forest", rf_model),
                  ("XGBoost", xgb_model), ("LightGBM", lgbm_model), ("XGBoost Tuned", xgb_tuned)]:
    cross_validate_model(mdl, X, y, model_name=name, cv=5)

# ============================================================
# SECTION 9: COST-BASED EVALUATION
# ============================================================
print("\n" + "="*60)
print("SECTION 9: COST-BASED EVALUATION")
print("="*60)

print(f"\n{'Model':<35} {'Total Cost':>12} {'Fraud Caught':>13} {'Savings vs No-Model':>20}")
print("-" * 82)
for r in all_results:
    cost = compute_cost(y_test, r['preds'], fn_cost=500, fp_cost=10)
    print(f"{r['model_name']:<35} ${cost['total_cost']:>10,.0f} "
          f"{cost['fraud_caught']:>10} / {cost['fraud_caught']+cost['fraud_missed']:<3}"
          f"  ${cost['savings_vs_no_model']:>16,.0f}")

# ============================================================
# SECTION 10: EVALUATION PLOTS
# ============================================================
print("\n" + "="*60)
print("SECTION 10: EVALUATION PLOTS")
print("="*60)

plot_confusion_matrix(y_test, xgb_optimal_result['preds'],
                      model_name="XGBoost Tuned (Optimal Threshold)",
                      save_path=f"{OUTPUTS}/06_confusion_matrix.png")

plot_roc_curves(all_results, y_test, save_path=f"{OUTPUTS}/07_roc_curves.png")
plot_precision_recall_curves(all_results, y_test, save_path=f"{OUTPUTS}/08_pr_curves.png")
plot_calibration_curve(all_results, y_test, save_path=f"{OUTPUTS}/08b_calibration_curve.png")

# ============================================================
# SECTION 11: ERROR ANALYSIS
# ============================================================
print("\n" + "="*60)
print("SECTION 11: ERROR ANALYSIS")
print("="*60)

fn_df, fp_df = error_analysis(X_test, y_test, xgb_optimal_result['preds'], "XGBoost Tuned")

# ============================================================
# SECTION 12: MODEL EXPLAINABILITY
# ============================================================
print("\n" + "="*60)
print("SECTION 12: MODEL EXPLAINABILITY — SHAP")
print("="*60)

plot_feature_importance(xgb_tuned, X_test.columns.tolist(),
                        model_name="XGBoost Tuned",
                        save_path=f"{OUTPUTS}/09_feature_importance.png")

# Use a stratified sample for SHAP so we always include fraud cases
fraud_sample_size = min(50, int((y_test == 1).sum()))
legit_sample_size = 500 - fraud_sample_size
fraud_shap_sample = X_test[y_test == 1].sample(fraud_sample_size, random_state=42)
legit_shap_sample = X_test[y_test == 0].sample(legit_sample_size, random_state=42)
X_shap_sample = pd.concat([fraud_shap_sample, legit_shap_sample]).sort_index()
explainer, shap_values = compute_shap_values(xgb_tuned, X_shap_sample, "XGBoost Tuned")

plot_shap_summary(shap_values, X_shap_sample,
                  model_name="XGBoost Tuned",
                  save_path=f"{OUTPUTS}/10_shap_summary.png")

driver_summary = summarize_shap_drivers(shap_values, X_shap_sample, top_n=5)
driver_summary.to_csv(f"{OUTPUTS}/10b_shap_driver_summary.csv", index=False)

# Explain a single fraud prediction
fraud_indices = X_shap_sample.index[y_test.loc[X_shap_sample.index] == 1]
if len(fraud_indices) > 0:
    local_idx = X_shap_sample.index.get_loc(fraud_indices[0])
    plot_shap_waterfall(explainer, shap_values, X_shap_sample,
                        idx=local_idx, model_name="XGBoost Tuned",
                        save_path=f"{OUTPUTS}/11_shap_waterfall.png")

# ============================================================
# SECTION 13: BASELINE COMPARISON
# ============================================================
print("\n" + "="*60)
print("SECTION 13: BASELINE COMPARISON")
print("="*60)

baseline_comparison(y_test)

# ============================================================
# SECTION 14: DRIFT DETECTION
# ============================================================
print("\n" + "="*60)
print("SECTION 14: DRIFT DETECTION (KS-TEST + PSI)")
print("="*60)

# Simulate production drift: use test set as "current" data vs train as "reference"
# In production, replace X_test with recent incoming transactions
key_features = ['V14', 'V10', 'V12', 'V17', 'Amount_log', 'Hour']
ks_drift_test(X_train, X_test, features=key_features)
psi_report(X_train, X_test, features=key_features)
plot_drift(X_train, X_test, features=['V14', 'V10', 'V12'],
           save_path=f"{OUTPUTS}/12_drift_plot.png")

# ============================================================
# SECTION 15: MONITORING & PRODUCTION THINKING
# ============================================================
print("""
╔══════════════════════════════════════════════════════════════╗
║         SECTION 14: PRODUCTION & MONITORING                  ║
╠══════════════════════════════════════════════════════════════╣
║  DATA DRIFT:                                                  ║
║    Monitor input feature distributions weekly using           ║
║    KS-test or PSI (Population Stability Index).               ║
║    Fraud patterns shift with new attack vectors.              ║
║                                                               ║
║  MODEL PERFORMANCE MONITORING:                                ║
║    Track daily: Precision, Recall, PR-AUC on labeled data.   ║
║    Alert if recall drops >5% from baseline.                   ║
║    Use shadow mode: run new model in parallel before cutover. ║
║                                                               ║
║  RETRAINING STRATEGY:                                         ║
║    Scheduled: Retrain monthly with last 90 days of data.      ║
║    Triggered: Retrain if PSI > 0.2 or recall drops >10%.     ║
║    Champion/Challenger: A/B test new model on 10% traffic.   ║
║                                                               ║
║  FEEDBACK LOOP:                                               ║
║    Fraud analyst labels → feed back into training data.       ║
║    Confirmed fraud cases are gold labels for retraining.      ║
╚══════════════════════════════════════════════════════════════╝
""")

# ============================================================
# SECTION 16: FINAL INSIGHTS
# ============================================================
best_cost = compute_cost(y_test, xgb_optimal_result['preds'], fn_cost=500, fp_cost=10)
baseline_cost = compute_cost(y_test, np.zeros(len(y_test), dtype=int), fn_cost=500, fp_cost=10)

print(f"""
╔══════════════════════════════════════════════════════════════╗
║                    FINAL INSIGHTS                            ║
╠══════════════════════════════════════════════════════════════╣
║  BEST MODEL: XGBoost Tuned (threshold={optimal_threshold:.2f})              ║
║                                                              ║
║  RESULTS:                                                    ║
║    Fraud caught:    {best_cost['fraud_caught']} / {best_cost['fraud_caught']+best_cost['fraud_missed']} total fraud cases         ║
║    Total cost:      ${best_cost['total_cost']:,.0f}                          ║
║    Savings vs no model: ${best_cost['savings_vs_no_model']:,.0f}                  ║
║                                                              ║
║  KEY TRADE-OFFS:                                             ║
║    Lower threshold → higher recall, more false alarms        ║
║    Higher threshold → fewer false alarms, more missed fraud  ║
║    Optimal threshold minimizes total business cost           ║
║                                                              ║
║  BUSINESS RECOMMENDATIONS:                                   ║
║    1. Deploy at threshold={optimal_threshold:.2f} for cost-optimal performance  ║
║    2. Route HIGH/CRITICAL risk to manual review queue        ║
║    3. Add velocity features (txn/hour) to improve FN cases   ║
║    4. Retrain monthly — fraud patterns evolve rapidly        ║
║    5. Monitor V14, V10, V12 drift as early warning signals   ║
╚══════════════════════════════════════════════════════════════╝
""")

print("\nAll outputs saved to /outputs/")
print("Pipeline complete.")
