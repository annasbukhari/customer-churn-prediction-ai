"""
Customer Churn Prediction AI - Day 4 explainability module.

Explains the APPROVED Day 3 model (models/best_model.joblib) without
retraining or changing it:

    - Permutation feature importance (scikit-learn) on the untouched Day 3
      test set, using the saved pipeline (preprocessing included) and ROC-AUC.
    - Direction of association per feature (descriptive, from the data).
    - A small descriptive segment analysis (actual churn rates, group sizes,
      and the model's mean predicted probability on the test set).

Important: permutation importance measures how much the model's test score
drops when one feature's values are shuffled. It shows PREDICTIVE
CONTRIBUTION under this evaluation setup, not causation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from src.model_training import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    load_model,
    load_model_data,
    make_train_test_split,
    split_features_target,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PI_SCORING = "roc_auc"       # ranking quality; independent of the 0.5 threshold
PI_N_REPEATS = 10            # each feature is shuffled 10 times
TOP_N_CHART = 15
IMPORTANCE_CSV_PATH = OUTPUTS_DIR / "day4_permutation_importance.csv"
IMPORTANCE_CHART_PATH = OUTPUTS_DIR / "day4_feature_importance.png"
SEGMENTS_CSV_PATH = OUTPUTS_DIR / "day4_segment_analysis.csv"
EXPLAIN_REPORT_PATH = REPORTS_DIR / "day4_explainability_report.md"

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Tenure bands are used ONLY for the descriptive segment table.
# They are not added to the data and not used by the model.
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]
SEGMENT_COLUMNS = ["Contract", "tenure_band", "InternetService", "PaymentMethod"]

# Retention ideas a business COULD consider, keyed by feature. These are
# hypotheses to test (e.g. with a controlled experiment), not proven fixes.
RETENTION_IDEAS = {
    "Contract": "Test incentives for moving month-to-month customers to 1- or 2-year contracts "
                "(e.g. a discount or added service), and measure the effect with a control group.",
    "tenure": "Strengthen onboarding and proactive check-ins during the first months, "
              "where churn is concentrated.",
    "TotalCharges": "Read together with tenure and MonthlyCharges (TotalCharges is roughly their "
                    "product); low totals mostly mean new customers, so the tenure actions apply.",
    "MonthlyCharges": "Review value and pricing communication for high-bill customers; test "
                      "targeted plan reviews or loyalty offers.",
    "InternetService": "Investigate why fiber-optic customers churn more (price, reliability, "
                       "competition); the data does not tell us the reason.",
    "PaymentMethod": "Test encouraging automatic payment methods for electronic-check customers; "
                     "the payment method itself may only be a marker of other factors.",
    "OnlineSecurity": "Test trial offers or bundles of online security for customers without it.",
    "TechSupport": "Test proactive tech-support outreach or trial support plans for customers "
                   "without tech support.",
    "OnlineBackup": "Test bundling online backup into retention offers.",
    "DeviceProtection": "Test bundling device protection into retention offers.",
    "PaperlessBilling": "Check whether billing experience (clarity, surprises) differs for "
                        "paperless-billing customers before acting.",
    "SeniorCitizen": "Consider tailored support channels for senior customers; validate needs first.",
    "Dependents": "Family-oriented plans could be explored; association only.",
    "Partner": "Household or multi-line offers could be explored; association only.",
    "StreamingTV": "Review streaming bundle value; association only.",
    "StreamingMovies": "Review streaming bundle value; association only.",
    "MultipleLines": "Review multi-line pricing; association only.",
    "PhoneService": "No specific action suggested; small effect expected.",
    "gender": "No action: gender should not drive retention treatment.",
}


# ---------------------------------------------------------------------------
# Inputs: the same data, split and model as Day 3
# ---------------------------------------------------------------------------
def load_day3_test_set() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Rebuild the Day 3 test set with the unchanged Day 3 functions.

    Returns:
        (full cleaned DataFrame, X_test, y_test). Same 80/20 split,
        stratify=y, random_state=42 as Day 3; nothing is re-fitted.
    """
    df = load_model_data()
    X, y = split_features_target(df)
    _, X_test, _, y_test = make_train_test_split(X, y)
    return df, X_test, y_test


def validate_inputs(X: pd.DataFrame, y: pd.Series) -> None:
    """Raise a clear ValueError for empty, mismatched or incomplete inputs."""
    if X is None or y is None or len(X) == 0 or len(y) == 0:
        raise ValueError("Empty input: X and y must contain at least one row.")
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows but y has {len(y)} rows.")
    missing = [c for c in MODEL_FEATURES if c not in X.columns]
    if missing:
        raise ValueError(f"Input is missing model feature columns: {missing}")
    if pd.Series(y).nunique() < 2:
        raise ValueError("y must contain both classes (0 and 1) to compute ROC-AUC.")


# ---------------------------------------------------------------------------
# Permutation importance
# ---------------------------------------------------------------------------
def compute_permutation_importance(model, X: pd.DataFrame, y: pd.Series,
                                   n_repeats: int = PI_N_REPEATS,
                                   random_state: int = RANDOM_STATE,
                                   scoring: str = PI_SCORING) -> pd.DataFrame:
    """Permutation importance of each ORIGINAL feature column on (X, y).

    The saved pipeline is used as-is, so a shuffled column passes through the
    same imputer/encoder the model was trained with. Importance is reported per
    original column (e.g. 'Contract'), not per one-hot column.

    Returns:
        DataFrame sorted by importance_mean (descending) with columns
        rank, feature, feature_type, importance_mean, importance_std,
        clearly_above_noise (mean > 2 x std).
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1.")
    validate_inputs(X, y)
    X = X[MODEL_FEATURES]
    result = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats,
                                    random_state=random_state, n_jobs=1)
    table = pd.DataFrame({
        "feature": MODEL_FEATURES,
        "feature_type": ["numerical" if f in NUMERIC_FEATURES else "categorical"
                         for f in MODEL_FEATURES],
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    table = table.sort_values(["importance_mean", "feature"], ascending=[False, True]).reset_index(drop=True)
    table["clearly_above_noise"] = table["importance_mean"] > 2 * table["importance_std"]
    table.insert(0, "rank", range(1, len(table) + 1))
    return table


def baseline_score(model, X: pd.DataFrame, y: pd.Series) -> float:
    """Test ROC-AUC of the unshuffled data (the reference for importance)."""
    return float(roc_auc_score(y, model.predict_proba(X[MODEL_FEATURES])[:, 1]))


# ---------------------------------------------------------------------------
# Direction of association (descriptive, not causal)
# ---------------------------------------------------------------------------
def feature_direction(df: pd.DataFrame, feature: str) -> str:
    """Describe how churn varies with a feature in the full cleaned dataset."""
    churn = df[TARGET].astype(str).eq("Yes")
    if feature in NUMERIC_FEATURES:
        med_yes = df.loc[churn, feature].median()
        med_no = df.loc[~churn, feature].median()
        return f"median {med_yes:,.2f} for churners vs {med_no:,.2f} for non-churners"
    rates = churn.groupby(df[feature].astype(str), observed=True).agg(["mean", "size"])
    hi, lo = rates["mean"].idxmax(), rates["mean"].idxmin()
    return (f"highest churn: {hi} ({rates.loc[hi, 'mean']:.1%}, n={int(rates.loc[hi, 'size']):,}); "
            f"lowest: {lo} ({rates.loc[lo, 'mean']:.1%}, n={int(rates.loc[lo, 'size']):,})")


# ---------------------------------------------------------------------------
# Segment analysis (descriptive)
# ---------------------------------------------------------------------------
def add_tenure_band(df: pd.DataFrame) -> pd.DataFrame:
    """Return a COPY with a tenure_band column for the segment table only."""
    out = df.copy()
    out["tenure_band"] = pd.cut(out["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS)
    return out


def segment_analysis(df: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series,
                     test_proba: np.ndarray, segments: list[str] = SEGMENT_COLUMNS) -> pd.DataFrame:
    """Actual churn rates (full data and test set) and mean predicted churn
    probability (test set only) for each segment value, with group sizes."""
    if len(X_test) != len(test_proba) or len(X_test) != len(y_test):
        raise ValueError("X_test, y_test and test_proba must have the same length.")
    full = add_tenure_band(df)
    test = add_tenure_band(X_test).assign(_y=np.asarray(y_test), _p=np.asarray(test_proba))
    full_churn = full[TARGET].astype(str).eq("Yes")
    rows = []
    for seg in segments:
        for value in full[seg].astype(str).unique():
            f_mask = full[seg].astype(str) == value
            t_mask = test[seg].astype(str) == value
            rows.append({
                "segment": seg,
                "value": value,
                "n_full": int(f_mask.sum()),
                "churn_rate_full": round(float(full_churn[f_mask].mean()), 4),
                "n_test": int(t_mask.sum()),
                "churn_rate_test": round(float(test.loc[t_mask, "_y"].mean()), 4) if t_mask.any() else np.nan,
                "mean_predicted_prob_test": round(float(test.loc[t_mask, "_p"].mean()), 4) if t_mask.any() else np.nan,
            })
    out = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(segments)}
    return (out.assign(_o=out["segment"].map(order))
               .sort_values(["_o", "churn_rate_full"], ascending=[True, False])
               .drop(columns="_o").reset_index(drop=True))


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def plot_importance(table: pd.DataFrame, path: Path = IMPORTANCE_CHART_PATH,
                    top_n: int = TOP_N_CHART) -> Path:
    """Horizontal bar chart of the top features with +/- 1 std error bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if table.empty:
        raise ValueError("Importance table is empty; nothing to plot.")
    top = table.head(top_n).iloc[::-1]  # largest at the top
    colors = ["#2a6fb0" if t == "numerical" else "#e07b39" for t in top["feature_type"]]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(top) + 2))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"],
            color=colors, ecolor="#555555", capsize=3)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Mean drop in test ROC-AUC when the feature is shuffled", fontsize=11)
    ax.set_ylabel("Feature", fontsize=11)
    ax.set_title(f"Permutation Feature Importance - Top {len(top)} (Random Forest, test set)\n"
                 f"{PI_N_REPEATS} shuffles per feature; error bars = 1 standard deviation",
                 fontsize=13, fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2a6fb0", label="Numerical"),
                       Patch(color="#e07b39", label="Categorical")],
              loc="lower right", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


__all__ = [
    "BEST_MODEL_PATH", "load_model", "load_day3_test_set", "validate_inputs",
    "compute_permutation_importance", "baseline_score", "feature_direction",
    "segment_analysis", "plot_importance", "RETENTION_IDEAS",
]
