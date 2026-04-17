# src/explainability.py
# Model explainability: feature importance and SHAP values

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

FEATURE_BUSINESS_LABELS = {
    'Amount_log': 'transaction amount (log-scaled)',
    'Hour': 'time of day',
    'Amount_scaled': 'standardized transaction amount',
    'Time_scaled': 'standardized transaction timestamp',
}


def _business_label(feature: str) -> str:
    if feature.startswith('V'):
        return f"{feature} (an anonymized transaction-behavior signal)"
    return FEATURE_BUSINESS_LABELS.get(feature, feature)


def plot_feature_importance(model, feature_names: list, model_name: str = "Model",
                            top_n: int = 15, save_path: str = None):
    """
    Tree-based feature importance (gain-based for XGBoost, impurity for RF).
    Business use: tells stakeholders WHICH transaction signals drive fraud predictions.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        print(f"{model_name} does not support feature_importances_")
        return

    feat_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feat_df = feat_df.nlargest(top_n, 'importance')

    plt.figure(figsize=(8, 6))
    plt.barh(feat_df['feature'], feat_df['importance'], color='steelblue')
    plt.xlabel('Importance Score')
    plt.title(f'Top {top_n} Feature Importances — {model_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return feat_df


def compute_shap_values(model, X_sample: pd.DataFrame, model_name: str = "Model"):
    """
    SHAP (SHapley Additive exPlanations):
    - Explains individual predictions: 'why was THIS transaction flagged?'
    - Critical for regulatory compliance (GDPR right-to-explanation)
    - Uses TreeExplainer for tree-based models (fast, exact)
    """
    print(f"Computing SHAP values for {model_name} on {len(X_sample)} samples...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classifiers, shap_values may be a list [class0, class1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    return explainer, shap_values


def plot_shap_summary(shap_values, X_sample: pd.DataFrame, model_name: str = "Model", save_path: str = None):
    """
    SHAP summary plot:
    - Each dot = one transaction
    - X-axis = SHAP value (impact on fraud probability)
    - Color = feature value (red=high, blue=low)
    Business insight: V14 low value → strong fraud signal
    """
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_sample, show=False, plot_size=(10, 7))
    plt.title(f'SHAP Summary — {model_name}', fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def summarize_shap_drivers(shap_values, X_sample: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """
    Summarize the strongest SHAP drivers in plain business language.
    Useful for README writeups, analyst handoffs, and interview explanations.
    """
    shap_array = np.asarray(shap_values)
    summary = (
        pd.DataFrame({
            'feature': X_sample.columns,
            'mean_abs_shap': np.abs(shap_array).mean(axis=0),
        })
        .sort_values('mean_abs_shap', ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    directions = []
    print("\nTop explainability drivers (business view):")
    for feature in summary['feature']:
        idx = X_sample.columns.get_loc(feature)
        corr = np.corrcoef(X_sample.iloc[:, idx], shap_array[:, idx])[0, 1]
        if np.isnan(corr):
            direction = "mixed impact depending on the surrounding transaction pattern"
        elif corr < -0.05:
            direction = "lower values push the prediction toward fraud"
        elif corr > 0.05:
            direction = "higher values push the prediction toward fraud"
        else:
            direction = "risk depends more on feature interactions than a single direction"
        directions.append(direction)
        print(
            f"  - {_business_label(feature)}: mean |SHAP|={summary.loc[summary['feature'] == feature, 'mean_abs_shap'].iloc[0]:.4f}; "
            f"{direction}."
        )

    print("  - Note: V1-V28 are PCA-anonymized, so we interpret them as latent spending or behavior patterns.")
    summary['business_label'] = summary['feature'].map(_business_label)
    summary['direction'] = directions
    return summary


def plot_shap_waterfall(explainer, shap_values, X_sample: pd.DataFrame,
                        idx: int = 0, model_name: str = "Model", save_path: str = None):
    """
    Waterfall plot for a single prediction — explains WHY one transaction was flagged.
    Essential for: fraud analyst review, customer dispute resolution, regulatory audit.
    """
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value if not isinstance(explainer.expected_value, list)
                        else explainer.expected_value[1],
            data=X_sample.iloc[idx],
            feature_names=X_sample.columns.tolist()
        ),
        show=False
    )
    plt.title(f'SHAP Waterfall — Transaction #{idx} ({model_name})')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
