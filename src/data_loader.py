# src/data_loader.py
# Handles data loading, validation, and exploratory data analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_data(filepath: str) -> pd.DataFrame:
    """Load and validate the credit card fraud dataset."""
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\nClass distribution:\n{df['Class'].value_counts()}")
    fraud_pct = df['Class'].mean() * 100
    print(f"\nFraud rate: {fraud_pct:.4f}%  →  Severe class imbalance confirmed.")
    return df


def plot_class_distribution(df: pd.DataFrame, save_path: str = None):
    """
    Visualize target imbalance.
    Business context: ~0.17% fraud means a naive 'always predict legit' model
    gets 99.83% accuracy but catches ZERO fraud — useless in practice.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    counts = df['Class'].value_counts()
    axes[0].bar(['Legitimate', 'Fraud'], counts.values, color=['steelblue', 'crimson'])
    axes[0].set_title('Transaction Count by Class')
    axes[0].set_ylabel('Count')
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 100, f'{v:,}', ha='center', fontweight='bold')

    axes[1].pie(counts.values, labels=['Legitimate', 'Fraud'],
                autopct='%1.3f%%', colors=['steelblue', 'crimson'], startangle=90)
    axes[1].set_title('Class Distribution (% of Total)')

    plt.suptitle('Severe Class Imbalance: 0.17% Fraud Rate', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_amount_distribution(df: pd.DataFrame, save_path: str = None):
    """
    Compare transaction amounts for fraud vs legitimate.
    Business insight: Fraudsters often test with small amounts before large ones.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, log_scale, title in zip(axes, [False, True], ['Raw Amount', 'Log-Scaled Amount']):
        for label, color, name in [(0, 'steelblue', 'Legitimate'), (1, 'crimson', 'Fraud')]:
            data = df[df['Class'] == label]['Amount']
            if log_scale:
                data = np.log1p(data)
            ax.hist(data, bins=60, alpha=0.6, color=color, label=name, density=True)
        ax.set_title(f'Transaction Amount Distribution ({title})')
        ax.set_xlabel('Amount (log1p)' if log_scale else 'Amount ($)')
        ax.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = None):
    """
    Correlation heatmap of PCA features.
    V-features are already PCA-transformed (anonymized), so low inter-correlation is expected.
    High correlation with 'Class' signals predictive power.
    """
    corr = df.corr()
    fraud_corr = corr['Class'].drop('Class').sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0,
                linewidths=0.3, ax=axes[0], cbar_kws={'shrink': 0.8})
    axes[0].set_title('Feature Correlation Matrix')

    fraud_corr.plot(kind='barh', ax=axes[1], color=['crimson' if x < 0 else 'steelblue' for x in fraud_corr])
    axes[1].axvline(0, color='black', linewidth=0.8)
    axes[1].set_title('Feature Correlation with Fraud Label')
    axes[1].set_xlabel('Pearson Correlation')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    top_features = fraud_corr.abs().nlargest(5).index.tolist()
    print(f"\nTop 5 features correlated with fraud: {top_features}")
    print("Business note: Negative correlation = lower value → more likely fraud (e.g., V14, V17)")
    return top_features


def plot_top_feature_distributions(df: pd.DataFrame, features: list, save_path: str = None):
    """KDE plots for top fraud-correlated features to reveal separation between classes."""
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 4))
    for ax, feat in zip(axes, features):
        for label, color, name in [(0, 'steelblue', 'Legit'), (1, 'crimson', 'Fraud')]:
            df[df['Class'] == label][feat].plot(kind='kde', ax=ax, color=color, label=name)
        ax.set_title(feat)
        ax.legend()
    plt.suptitle('Feature Distributions: Fraud vs Legitimate', fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
