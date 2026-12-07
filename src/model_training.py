"""
Customer Churn Prediction AI - Day 3 model training module.

Trains and compares three classifiers on the Day 2 cleaned dataset:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest

Leakage-prevention design:
    - The data is split 80/20 (stratified, random_state=42) BEFORE anything
      is fitted.
    - All preprocessing (imputation, scaling, one-hot encoding) lives inside a
      scikit-learn Pipeline, so it is fitted on training data only, and inside
      cross-validation it is re-fitted on each training fold only.
    - Hyperparameter tuning AND model selection use StratifiedKFold
      cross-validation on the training set only.
    - The test set is used exactly once, for the final evaluation report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    CATEGORICAL_COLUMNS,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    apply_dtype_schema,
    load_cleaned_dataset,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CLASSIFICATION_THRESHOLD = 0.5   # standard threshold; NOT tuned on the test set
TUNING_SCORING = "f1"            # balances catching churners (recall) and precision

TARGET = "Churn"
ID_COLUMN = "customerID"
POSITIVE_LABEL = "Yes"           # Churn="Yes" -> 1, Churn="No" -> 0

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [c for c in CATEGORICAL_COLUMNS if c != TARGET]  # includes SeniorCitizen

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
BEST_MODEL_METADATA_PATH = MODELS_DIR / "best_model_metadata.json"
COMPARISON_CSV_PATH = OUTPUTS_DIR / "day3_model_comparison.csv"
REPORT_PATH = REPORTS_DIR / "day3_model_comparison.txt"

# Display name -> file-name slug
MODEL_SLUGS = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
}
# Used only to break exact ties: the simpler, more explainable model wins
SIMPLICITY_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_model_data(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load the Day 2 cleaned dataset (with its data types restored)."""
    return load_cleaned_dataset(path)


def encode_target(churn: pd.Series) -> pd.Series:
    """Convert Churn labels to 1 (Yes) / 0 (No). Any other label is an error."""
    labels = churn.astype(str).str.strip()
    unexpected = set(labels.unique()) - {"Yes", "No"}
    if unexpected:
        raise ValueError(f"Unexpected Churn labels: {sorted(unexpected)}")
    return (labels == POSITIVE_LABEL).astype(int).rename(TARGET)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return X (model features, customerID and Churn excluded) and y (0/1)."""
    missing = [c for c in [TARGET, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = encode_target(df[TARGET])
    return X, y


def make_train_test_split(X: pd.DataFrame, y: pd.Series):
    """80/20 stratified split with a fixed random_state (done BEFORE any fitting)."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Preprocessing for numeric and categorical columns.

    Numeric: median imputer (a safety net for future inputs; the cleaned data
    has no missing values) + StandardScaler when the model needs scaling.
    Categorical: most-frequent imputer + one-hot encoding. handle_unknown="ignore"
    means a category never seen in training becomes all zeros instead of an error.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(categorical_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",   # anything else (e.g. customerID if passed by mistake) is dropped
    )


def get_model_specs() -> dict[str, tuple[Pipeline, dict]]:
    """The three pipelines and their small hyperparameter grids.

    class_weight="balanced" gives the minority class (churners) more weight,
    which is a simple, leakage-free way to handle the class imbalance.
    """
    lr = Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=True)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000,
                                     random_state=RANDOM_STATE)),
    ])
    dt = Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=False)),  # trees do not need scaling
        ("model", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    rf = Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=False)),
        ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                         random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    return {
        "Logistic Regression": (lr, {"model__C": [0.1, 1.0, 10.0]}),
        "Decision Tree": (dt, {"model__max_depth": [4, 6, 8, None],
                               "model__min_samples_leaf": [1, 10, 25]}),
        "Random Forest": (rf, {"model__max_depth": [8, 12, None],
                               "model__min_samples_leaf": [1, 5, 10]}),
    }


# ---------------------------------------------------------------------------
# Training (training data only)
# ---------------------------------------------------------------------------
@dataclass
class TrainedModel:
    """A tuned, fitted pipeline plus its cross-validation evidence."""

    name: str
    pipeline: Pipeline
    best_params: dict
    cv_f1_mean: float
    cv_f1_std: float
    cv_roc_auc_mean: float
    cv_recall_mean: float
    cv_precision_mean: float


def train_models(X_train: pd.DataFrame, y_train: pd.Series,
                 specs: dict | None = None, cv_folds: int = CV_FOLDS) -> dict[str, TrainedModel]:
    """Tune each model with stratified CV on the TRAINING set and refit on it.

    The test set is not passed to this function at all.
    """
    specs = specs or get_model_specs()
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    trained = {}
    for name, (pipeline, grid) in specs.items():
        search = GridSearchCV(
            pipeline, grid, cv=cv, n_jobs=-1, refit=TUNING_SCORING,
            scoring={"f1": "f1", "roc_auc": "roc_auc", "recall": "recall", "precision": "precision"},
        )
        search.fit(X_train, y_train)
        i = search.best_index_
        res = search.cv_results_
        trained[name] = TrainedModel(
            name=name,
            pipeline=search.best_estimator_,
            best_params={k.replace("model__", ""): v for k, v in search.best_params_.items()},
            cv_f1_mean=float(res["mean_test_f1"][i]),
            cv_f1_std=float(res["std_test_f1"][i]),
            cv_roc_auc_mean=float(res["mean_test_roc_auc"][i]),
            cv_recall_mean=float(res["mean_test_recall"][i]),
            cv_precision_mean=float(res["mean_test_precision"][i]),
        )
    return trained


def select_best_model(trained: dict[str, TrainedModel]) -> str:
    """Pick the recommended model using CROSS-VALIDATION results only.

    Rule: highest mean CV F1. If two models are within 0.005 F1, the higher
    mean CV ROC-AUC wins. Exact ties go to the simpler model.
    The test set plays no part in this decision.
    """
    top_f1 = max(m.cv_f1_mean for m in trained.values())
    candidates = [m for m in trained.values() if top_f1 - m.cv_f1_mean <= 0.005]
    best = min(candidates, key=lambda m: (-m.cv_roc_auc_mean, SIMPLICITY_ORDER.index(m.name)))
    return best.name


# ---------------------------------------------------------------------------
# Evaluation (test set, used once)
# ---------------------------------------------------------------------------
@dataclass
class EvaluationResult:
    """Test-set metrics for one model at the 0.5 threshold."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion: np.ndarray
    report: str
    y_proba: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)


def predict_with_threshold(pipeline: Pipeline, X: pd.DataFrame,
                           threshold: float = CLASSIFICATION_THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """Return (probability of churn, 0/1 prediction at the threshold)."""
    proba = pipeline.predict_proba(X)[:, 1]
    return proba, (proba >= threshold).astype(int)


def evaluate_model(name: str, pipeline: Pipeline, X_test: pd.DataFrame,
                   y_test: pd.Series) -> EvaluationResult:
    """Compute all Day 3 metrics on the held-out test set."""
    proba, pred = predict_with_threshold(pipeline, X_test)
    return EvaluationResult(
        name=name,
        accuracy=accuracy_score(y_test, pred),
        precision=precision_score(y_test, pred, zero_division=0),
        recall=recall_score(y_test, pred, zero_division=0),
        f1=f1_score(y_test, pred, zero_division=0),
        roc_auc=roc_auc_score(y_test, proba),
        confusion=confusion_matrix(y_test, pred, labels=[0, 1]),
        report=classification_report(y_test, pred, labels=[0, 1],
                                     target_names=["No churn (0)", "Churn (1)"], digits=4,
                                     zero_division=0),
        y_proba=proba,
        y_pred=pred,
    )


def comparison_table(trained: dict[str, TrainedModel],
                     evaluations: dict[str, EvaluationResult], best_name: str) -> pd.DataFrame:
    """One row per model: CV evidence (training data) + test metrics."""
    rows = []
    for name, ev in evaluations.items():
        tm = trained[name]
        tn, fp, fn, tp = ev.confusion.ravel()
        rows.append({
            "model": name,
            "recommended": name == best_name,
            "cv_f1_mean": round(tm.cv_f1_mean, 4),
            "cv_f1_std": round(tm.cv_f1_std, 4),
            "cv_roc_auc_mean": round(tm.cv_roc_auc_mean, 4),
            "cv_recall_mean": round(tm.cv_recall_mean, 4),
            "cv_precision_mean": round(tm.cv_precision_mean, 4),
            "test_accuracy": round(ev.accuracy, 4),
            "test_precision": round(ev.precision, 4),
            "test_recall": round(ev.recall, 4),
            "test_f1": round(ev.f1, 4),
            "test_roc_auc": round(ev.roc_auc, 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "best_params": json.dumps(tm.best_params, default=str),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_confusion_matrix(ev: EvaluationResult, path: Path) -> Path:
    """Save a labelled confusion matrix heatmap for one model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = ev.confusion
    total = cm.sum()
    labels = np.array([[f"{v:,}\n({v / total:.1%})" for v in row] for row in cm])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"],
                annot_kws={"fontsize": 13})
    ax.set_title(f"Confusion Matrix - {ev.name}\n(test set, threshold {CLASSIFICATION_THRESHOLD})",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("Actual label", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_curves(evaluations: dict[str, EvaluationResult], y_test: pd.Series, path: Path) -> Path:
    """Save one chart with the ROC curve of every model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    for ev in evaluations.values():
        fpr, tpr, _ = roc_curve(y_test, ev.y_proba)
        ax.plot(fpr, tpr, linewidth=2, label=f"{ev.name} (AUC = {ev.roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guess (AUC = 0.500)")
    ax.set_title("ROC Curve Comparison (test set)", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate (non-churners wrongly flagged)", fontsize=12)
    ax.set_ylabel("True Positive Rate / Recall (churners caught)", fontsize=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_model_comparison(table: pd.DataFrame, path: Path) -> Path:
    """Save a grouped bar chart of the five test metrics for each model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
    names = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for i, (_, row) in enumerate(table.iterrows()):
        label = row["model"] + ("  (recommended)" if row["recommended"] else "")
        bars = ax.bar(x + (i - 1) * width, [row[m] for m in metrics], width, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=12)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (test set)", fontsize=12)
    ax.set_title(f"Model Comparison on the Test Set (threshold {CLASSIFICATION_THRESHOLD})",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def create_charts(evaluations: dict[str, EvaluationResult], y_test: pd.Series,
                  table: pd.DataFrame, outputs_dir: Path = OUTPUTS_DIR) -> list[Path]:
    """Create all Day 3 charts in outputs_dir."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    paths = [plot_confusion_matrix(ev, outputs_dir / f"confusion_matrix_{MODEL_SLUGS[name]}.png")
             for name, ev in evaluations.items()]
    paths.append(plot_roc_curves(evaluations, y_test, outputs_dir / "roc_curve_comparison.png"))
    paths.append(plot_model_comparison(table, outputs_dir / "model_comparison.png"))
    return paths


# ---------------------------------------------------------------------------
# Saving / loading the recommended model
# ---------------------------------------------------------------------------
def save_model(pipeline: Pipeline, name: str, best_params: dict,
               path: Path = BEST_MODEL_PATH, metadata_path: Path = BEST_MODEL_METADATA_PATH) -> Path:
    """Save the full fitted pipeline (preprocessing + model) and a metadata file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    metadata = {
        "model_name": name,
        "best_params": best_params,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET,
        "positive_label": POSITIVE_LABEL,
        "threshold": CLASSIFICATION_THRESHOLD,
        "random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
        "trained_on": "80% stratified training split of dataset/processed/telco_churn_cleaned.csv",
    }
    Path(metadata_path).write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return path


def load_model(path: Path = BEST_MODEL_PATH) -> Pipeline:
    """Load the saved pipeline. It already contains all preprocessing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found at: {path}\nRun: python day3_train.py")
    return joblib.load(path)


def prepare_new_records(records: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Turn raw new customer records into the feature table the pipeline expects.

    Applies the same Day 2 data types. customerID / Churn, if present, are ignored.
    """
    df = pd.DataFrame(records).copy()
    missing = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"New records are missing columns: {missing}")
    df = apply_dtype_schema(df)
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def predict_new(pipeline: Pipeline, records: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Predict churn for new records. Returns probability and Yes/No label."""
    X = prepare_new_records(records)
    proba, pred = predict_with_threshold(pipeline, X)
    return pd.DataFrame({"churn_probability": proba.round(4),
                         "churn_prediction": np.where(pred == 1, "Yes", "No")})
