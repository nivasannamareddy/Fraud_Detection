# src/drift.py
# Data drift detection: KS-test and Population Stability Index (PSI)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp


def ks_drift_test(reference: pd.DataFrame, current: pd.DataFrame,
                  features: list = None, alpha: float = 0.05) -> pd.DataFrame:
    """
    Kolmogorov-Smirnov test for distribution shift between reference (train)
    and current (production) data.

    A p-value < alpha means the distributions are significantly different —
    the feature has drifted and the model may be unreliable on current data.

    In production: run weekly on incoming transactions vs training data.
    Alert if key features (V14, V10, V12) show drift — these drive predictions.
    """
    if features is None:
        features = reference.columns.tolist()

    rows = []
    for feat in features:
        stat, p_value = ks_2samp(reference[feat].dropna(), current[feat].dropna())
        rows.append({
            'feature': feat,
            'ks_statistic': round(stat, 4),
            'p_value': round(p_value, 4),
            'drifted': p_value < alpha
        })

    df = pd.DataFrame(rows).sort_values('ks_statistic', ascending=False)
    drifted = df[df['drifted']]
    print(f"\nKS Drift Test (alpha={alpha})")
    print(f"Features tested: {len(df)} | Drifted: {len(drifted)}")
    if len(drifted) > 0:
        print(f"Drifted features:\n{drifted[['feature', 'ks_statistic', 'p_value']].to_string(index=False)}")
    else:
        print("No significant drift detected.")
    return df


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index (PSI) — industry standard for model monitoring.

    PSI < 0.1  : No significant change — model is stable
    PSI 0.1–0.2: Moderate change — investigate
    PSI > 0.2  : Significant shift — retrain model

    Used by banks to trigger automatic model retraining pipelines.
    """
    breakpoints = np.linspace(
        min(reference.min(), current.min()),
        max(reference.max(), current.max()),
        bins + 1
    )

    ref_counts = np.histogram(reference, bins=breakpoints)[0]
    cur_counts = np.histogram(current, bins=breakpoints)[0]

    # Avoid division by zero
    ref_pct = np.where(ref_counts == 0, 1e-6, ref_counts / len(reference))
    cur_pct = np.where(cur_counts == 0, 1e-6, cur_counts / len(current))

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return round(float(psi), 4)


def psi_report(reference: pd.DataFrame, current: pd.DataFrame,
               features: list = None) -> pd.DataFrame:
    """
    PSI report across all features. Flags features needing attention.
    """
    if features is None:
        features = reference.columns.tolist()

    rows = []
    for feat in features:
        psi = compute_psi(reference[feat].values, current[feat].values)
        if psi < 0.1:
            status = "STABLE"
        elif psi < 0.2:
            status = "MODERATE"
        else:
            status = "CRITICAL"
        rows.append({'feature': feat, 'psi': psi, 'status': status})

    df = pd.DataFrame(rows).sort_values('psi', ascending=False)
    print("\nPSI Report")
    print(df.to_string(index=False))
    critical = df[df['status'] == 'CRITICAL']
    if len(critical) > 0:
        print(f"\n⚠ {len(critical)} features with PSI > 0.2 — consider retraining.")
    return df


def plot_drift(reference: pd.DataFrame, current: pd.DataFrame,
               features: list, save_path: str = None):
    """
    Side-by-side KDE plots comparing reference vs current distributions
    for the most important features.
    """
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, feat in zip(axes, features):
        reference[feat].plot(kind='kde', ax=ax, label='Reference (train)', color='steelblue')
        current[feat].plot(kind='kde', ax=ax, label='Current', color='crimson', linestyle='--')
        ax.set_title(feat)
        ax.legend()
    plt.suptitle('Feature Distribution: Reference vs Current', fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
