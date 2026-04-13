# src/preprocessing.py
# Data preprocessing: scaling, train-test split, and imbalance handling

import numpy as np
import pandas as pd
from collections import namedtuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

Features = namedtuple('Features', ['X', 'y', 'scaler'])


def _add_velocity_features(df: pd.DataFrame, window_seconds: int = 3600) -> pd.DataFrame:
    """
    Velocity features: transaction behaviour in a rolling time window.
    Sorted by Time to ensure correct rolling computation.
    - txn_count_last_1h: number of transactions in the last hour
    - txn_amount_last_1h: total spend in the last hour
    - time_since_last_txn: seconds since previous transaction
    These are the most important real-world fraud signals — fraudsters
    typically make many small transactions in a short burst.
    """
    df = df.sort_values('Time').reset_index(drop=True)
    counts, amounts, gaps = [], [], []
    for i, row in df.iterrows():
        window = df[(df['Time'] >= row['Time'] - window_seconds) & (df.index < i)]
        counts.append(len(window))
        amounts.append(window['Amount'].sum())
        gaps.append(row['Time'] - df.loc[i - 1, 'Time'] if i > 0 else 0)
    df['txn_count_last_1h'] = counts
    df['txn_amount_last_1h'] = amounts
    df['time_since_last_txn'] = gaps
    return df


def prepare_features(df: pd.DataFrame, add_velocity: bool = False):
    """
    Scale 'Amount' and 'Time' (the only non-PCA features).
    V1–V28 are already PCA-scaled. Drop raw columns after scaling.
    Also engineers: Amount_log (reduces skew), Hour (time-of-day signal).
    Optionally adds velocity features (slow on large datasets).
    """
    df = df.copy()

    # Feature engineering
    df['Amount_log'] = np.log1p(df['Amount'])          # reduces right skew
    df['Hour'] = (df['Time'] % 86400) / 3600           # time of day (0–24)

    if add_velocity:
        print("Computing velocity features (this may take a few minutes)...")
        df = _add_velocity_features(df)

    scaler = StandardScaler()
    df[['Amount_scaled', 'Time_scaled']] = scaler.fit_transform(df[['Amount', 'Time']])
    df.drop(columns=['Amount', 'Time'], inplace=True)
    X = df.drop(columns=['Class'])
    y = df['Class']
    print(f"Features after engineering: {X.shape[1]} total")
    return Features(X=X, y=y, scaler=scaler)


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """
    Stratified split preserves the ~0.17% fraud ratio in both train and test sets.
    Without stratification, test set could have zero fraud samples.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    print(f"Train size: {X_train.shape[0]:,}  |  Test size: {X_test.shape[0]:,}")
    print(f"Train fraud rate: {y_train.mean():.4%}  |  Test fraud rate: {y_test.mean():.4%}")
    return X_train, X_test, y_train, y_test


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """
    SMOTE (Synthetic Minority Oversampling Technique):
    - Generates synthetic fraud samples by interpolating between real fraud cases
    - Applied ONLY on training data to prevent data leakage
    - Trade-off: improves recall but can introduce noise → monitor precision
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE → Fraud: {y_resampled.sum():,}  |  Legit: {(y_resampled == 0).sum():,}")
    return X_resampled, y_resampled
