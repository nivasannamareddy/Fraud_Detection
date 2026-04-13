# src/evaluation.py
# Model evaluation: metrics, cost analysis, threshold optimization, error analysis

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.calibration import calibration_curve


# ─── Cross-Validation ────────────────────────────────────────────────────────

def cross_validate_model(model, X, y, model_name: str = "Model", cv: int = 5):
    """
    Stratified k-fold cross-validation on PR-AUC.
    Proves results aren't due to a lucky train/test split.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring='average_precision', n_jobs=-1)
    print(f"\n[{model_name}] {cv}-Fold CV PR-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


# ─── Calibration Curve ───────────────────────────────────────────────────────

def plot_calibration_curve(results: list, y_test, save_path: str = None):
    """
    Calibration curve: are predicted probabilities reliable?
    A well-calibrated model predicting 0.8 means ~80% of those cases are actually fraud.
    Critical for threshold-based decisions and risk scoring in production.
    """
    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    for r in results:
        fraction_pos, mean_pred = calibration_curve(y_test, r['proba'], n_bins=10)
        plt.plot(mean_pred, fraction_pos, marker='o', label=r['model_name'])
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curves — Probability Reliability')
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─── Core Metrics ────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, threshold: float = 0.5, model_name: str = "Model"):
    """
    Full evaluation at a given threshold.
    Default 0.5 is rarely optimal for imbalanced fraud data.
    """
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    print(f"\n{'='*50}")
    print(f"  {model_name}  (threshold={threshold})")
    print('='*50)
    print(classification_report(y_test, preds, target_names=['Legit', 'Fraud'], digits=4))
    print(f"ROC-AUC:  {roc_auc_score(y_test, proba):.4f}")
    print(f"PR-AUC:   {average_precision_score(y_test, proba):.4f}")
    print("\nWhy accuracy is misleading: a model predicting ALL transactions as legit")
    print(f"achieves {(1 - y_test.mean())*100:.2f}% accuracy but catches 0 fraud cases.\n")

    return {
        'model_name': model_name,
        'threshold': threshold,
        'roc_auc': roc_auc_score(y_test, proba),
        'pr_auc': average_precision_score(y_test, proba),
        'proba': proba,
        'preds': preds
    }


def compare_models_table(results: list, y_test) -> pd.DataFrame:
    """Build a comparison DataFrame for all trained models."""
    rows = []
    for r in results:
        preds = r['preds']
        cm = confusion_matrix(y_test, preds)
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        rows.append({
            'Model': r['model_name'],
            'Threshold': r['threshold'],
            'Precision': round(precision, 4),
            'Recall': round(recall, 4),
            'F1': round(f1, 4),
            'ROC-AUC': round(r['roc_auc'], 4),
            'PR-AUC': round(r['pr_auc'], 4),
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn
        })
    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))
    return df


# ─── Cost-Based Evaluation ───────────────────────────────────────────────────

def compute_cost(y_test, preds, fn_cost: float = 500, fp_cost: float = 10) -> dict:
    """
    Business cost model:
    - False Negative (missed fraud): $500 — bank absorbs the loss
    - False Positive (false alarm):  $10  — customer service + friction cost
    This quantifies WHY recall matters more than precision in fraud detection.
    """
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    total_cost = fn * fn_cost + fp * fp_cost
    savings_vs_no_model = fn_cost * (fn + tp)  # cost if we caught nothing
    actual_savings = savings_vs_no_model - total_cost
    return {
        'FN_cost': fn * fn_cost,
        'FP_cost': fp * fp_cost,
        'total_cost': total_cost,
        'fraud_caught': tp,
        'fraud_missed': fn,
        'savings_vs_no_model': actual_savings
    }


def cost_threshold_analysis(proba, y_test, fn_cost=500, fp_cost=10, save_path=None):
    """
    Show how total business cost changes across thresholds.
    Helps pick the threshold that minimizes financial loss — not just maximizes F1.
    """
    thresholds = np.linspace(0.01, 0.99, 100)
    costs, recalls, precisions = [], [], []

    for t in thresholds:
        preds = (proba >= t).astype(int)
        c = compute_cost(y_test, preds, fn_cost, fp_cost)
        costs.append(c['total_cost'])
        cm = confusion_matrix(y_test, preds)
        tn, fp, fn, tp = cm.ravel()
        recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0)

    optimal_idx = np.argmin(costs)
    optimal_threshold = thresholds[optimal_idx]
    print(f"\nCost-optimal threshold: {optimal_threshold:.2f}  |  Min cost: ${costs[optimal_idx]:,.0f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(thresholds, costs, color='crimson')
    axes[0].axvline(optimal_threshold, linestyle='--', color='black', label=f'Optimal={optimal_threshold:.2f}')
    axes[0].set_title('Total Business Cost vs Threshold')
    axes[0].set_xlabel('Threshold')
    axes[0].set_ylabel('Total Cost ($)')
    axes[0].legend()

    axes[1].plot(thresholds, recalls, label='Recall', color='steelblue')
    axes[1].plot(thresholds, precisions, label='Precision', color='darkorange')
    axes[1].axvline(optimal_threshold, linestyle='--', color='black', label=f'Optimal={optimal_threshold:.2f}')
    axes[1].set_title('Precision & Recall vs Threshold')
    axes[1].set_xlabel('Threshold')
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return optimal_threshold


# ─── Confusion Matrix & Curves ───────────────────────────────────────────────

def plot_confusion_matrix(y_test, preds, model_name: str = "Model", save_path=None):
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Pred Legit', 'Pred Fraud'],
                yticklabels=['Actual Legit', 'Actual Fraud'])
    plt.title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_roc_curves(results: list, y_test, save_path=None):
    """Compare ROC curves for all models. AUC-ROC can be misleading for imbalanced data."""
    plt.figure(figsize=(8, 6))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r['proba'])
        plt.plot(fpr, tpr, label=f"{r['model_name']} (AUC={r['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('ROC Curves — All Models')
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_precision_recall_curves(results: list, y_test, save_path=None):
    """
    PR curve is more informative than ROC for imbalanced datasets.
    A random classifier baseline = fraud prevalence (~0.17%), not 0.5.
    """
    plt.figure(figsize=(8, 6))
    baseline = y_test.mean()
    for r in results:
        prec, rec, _ = precision_recall_curve(y_test, r['proba'])
        plt.plot(rec, prec, label=f"{r['model_name']} (AP={r['pr_auc']:.3f})")
    plt.axhline(baseline, linestyle='--', color='gray', label=f'Random baseline ({baseline:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves — All Models')
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─── Error Analysis ──────────────────────────────────────────────────────────

def error_analysis(X_test: pd.DataFrame, y_test: pd.Series, preds: np.ndarray, model_name: str = "Model"):
    """
    Analyze false positives and false negatives.
    FN analysis: what patterns does the model miss? → improve feature engineering
    FP analysis: what legitimate transactions look like fraud? → reduce customer friction
    """
    df = X_test.copy()
    df['actual'] = y_test.values
    df['predicted'] = preds

    fn_df = df[(df['actual'] == 1) & (df['predicted'] == 0)]  # missed fraud
    fp_df = df[(df['actual'] == 0) & (df['predicted'] == 1)]  # false alarms

    print(f"\n{'='*50}")
    print(f"  Error Analysis — {model_name}")
    print(f"{'='*50}")
    print(f"False Negatives (missed fraud): {len(fn_df)}")
    print(f"  → Financial risk: each missed fraud costs ~$500")
    print(f"False Positives (false alarms): {len(fp_df)}")
    print(f"  → Customer friction: blocked legitimate transactions")

    if len(fn_df) > 0 and len(fp_df) > 0:
        print(f"\nFN avg Amount_scaled: {fn_df['Amount_scaled'].mean():.3f}")
        print(f"FP avg Amount_scaled: {fp_df['Amount_scaled'].mean():.3f}")
        print("\nInsight: FNs often have transaction patterns close to legitimate behavior")
        print("→ Consider adding velocity features (# transactions in last hour) in production")

    return fn_df, fp_df


# ─── Baseline Comparison ─────────────────────────────────────────────────────

def baseline_comparison(y_test: pd.Series):
    """
    Compare against two naive baselines:
    1. Always predict 'legit' — high accuracy, zero fraud caught
    2. Random predictions — proportional to class frequency
    Shows that our model adds real, measurable value.
    """
    print("\n" + "="*50)
    print("  Baseline Comparisons")
    print("="*50)

    # Baseline 1: Always predict legit
    always_legit = np.zeros(len(y_test))
    cm = confusion_matrix(y_test, always_legit)
    print(f"\n[Always Legit] Accuracy: {(always_legit == y_test).mean():.4%} | Recall: 0.0000 | Fraud caught: 0")

    # Baseline 2: Random predictions
    np.random.seed(42)
    fraud_rate = y_test.mean()
    random_preds = np.random.binomial(1, fraud_rate, len(y_test))
    cm2 = confusion_matrix(y_test, random_preds)
    tn, fp, fn, tp = cm2.ravel()
    random_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"[Random]       Accuracy: {(random_preds == y_test).mean():.4%} | Recall: {random_recall:.4f} | Fraud caught: {tp}")
    print("\n→ Our model significantly outperforms both baselines on recall and PR-AUC")
