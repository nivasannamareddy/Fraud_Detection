# src/models.py
# Model training: Logistic Regression, Random Forest, XGBoost + hyperparameter tuning

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import average_precision_score
import joblib


def train_logistic_regression(X_train, y_train, class_weight='balanced'):
    """
    Baseline model. class_weight='balanced' auto-adjusts for imbalance.
    Fast to train, highly interpretable — good for stakeholder communication.
    """
    model = LogisticRegression(
        class_weight=class_weight,
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, class_weight='balanced'):
    """
    Ensemble of decision trees. Handles non-linear patterns well.
    class_weight='balanced' compensates for imbalance without oversampling.
    """
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
        max_depth=10
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, scale_pos_weight=None):
    """
    XGBoost with scale_pos_weight = (# negatives / # positives).
    This is XGBoost's native way to handle imbalance — equivalent to class weights.
    """
    if scale_pos_weight is None:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='aucpr',   # area under PR curve — better than AUC-ROC for imbalanced data
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train):
    """
    LightGBM: faster than XGBoost, often competitive on tabular data.
    is_unbalance=True is LightGBM's native imbalance handling.
    """
    scale = (y_train == 0).sum() / (y_train == 1).sum()
    model = LGBMClassifier(
        scale_pos_weight=scale,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    model.fit(X_train, y_train)
    return model


def tune_xgboost(X_train, y_train, scale_pos_weight=None, n_iter=20, cv=5):
    """
    RandomizedSearchCV optimizing PR-AUC (better than recall for imbalanced data).
    Uses StratifiedKFold to ensure fraud cases appear in every fold.
    """
    if scale_pos_weight is None:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'min_child_weight': [1, 3, 5],
    }

    base_model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1
    )

    # PR-AUC is the correct scorer for imbalanced data — recall alone can be gamed
    # by predicting everything as fraud
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        base_model, param_dist,
        n_iter=n_iter, scoring='average_precision',
        cv=skf, random_state=42, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train)
    print(f"Best params: {search.best_params_}")
    print(f"Best CV PR-AUC: {search.best_score_:.4f}")
    return search.best_estimator_


def save_model(model, path: str):
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    return joblib.load(path)
