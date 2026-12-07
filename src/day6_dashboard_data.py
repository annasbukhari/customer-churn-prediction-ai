"""
Customer Churn Prediction AI - Day 6
Data and logic helpers for the Streamlit dashboard (no Streamlit import here).

Everything in this module is READ-ONLY:
    - the approved model is loaded from models/best_model.joblib only after its
      SHA-256 matches the approved fingerprint; there is no fallback model;
    - the raw dataset must match its approved SHA-256;
    - the cleaned dataset must equal the raw data run through the unchanged
      Day 2 cleaning (checked in memory, so Windows line endings do not matter);
    - Day 3 / Day 4 / Day 5 results are read from their saved output files.

Nothing is trained, saved or overwritten. All prediction logic is the
approved Day 5 code in src/prediction.py; this module only calls it.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.explainability import (
    IMPORTANCE_CHART_PATH,
    IMPORTANCE_CSV_PATH,
    SEGMENTS_CSV_PATH,
)
from src.model_training import (
    BEST_MODEL_METADATA_PATH,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    CLASSIFICATION_THRESHOLD,
    COMPARISON_CSV_PATH,
    NUMERIC_FEATURES,
    OUTPUTS_DIR,
    make_train_test_split,
    split_features_target,
)
from src.prediction import (
    DEFAULT_RISK_BANDS,
    INTERNET_ADDONS,
    MODEL_FEATURES,
    NO_INTERNET,
    NO_PHONE,
    RECOMMENDATION_NOTE,
    REFERENCE_PROFILE_PATH,
    SCORE_NOTE,
    CustomerValidationError,
    explain_customer,
    known_categories,
    load_metadata,
    predict_customer,
    recommend_retention,
    reference_profile,
    reference_profile_rows,
    reference_score,
    score_frame,
    to_model_frame,
)
from src.preprocessing import (
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    clean_dataset,
    load_cleaned_dataset,
    load_raw_dataset,
)

# ---------------------------------------------------------------------------
# Approved fingerprints (given by the project owner after Day 5 approval)
# ---------------------------------------------------------------------------
EXPECTED_MODEL_SHA256 = "b9d330ca10d6c73f26f7e1fde3106312ac9bdd9dc31f711a89be6d4daed0f397"
EXPECTED_DATASET_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

CONFUSION_MATRIX_PNG = OUTPUTS_DIR / "confusion_matrix_random_forest.png"
ROC_CURVE_PNG = OUTPUTS_DIR / "roc_curve_comparison.png"
MODEL_COMPARISON_PNG = OUTPUTS_DIR / "model_comparison.png"

RISK_ORDER = ["Low", "Medium", "High"]

HISTORICAL_LABEL = ("HISTORICAL DATA: actual churn recorded in the dataset "
                    "(7,043 customers). These are facts from the past, not model predictions.")
PREDICTED_LABEL = ("MODEL PREDICTIONS: scores from the approved model for the 1,409 customers in "
                   "the Day 3 test split only. The model never trained on these customers. "
                   "Scores are not calibrated probabilities.")
THRESHOLD_NOTE = (f"The predicted class (Yes / No) uses the unchanged decision threshold of "
                  f"{CLASSIFICATION_THRESHOLD:.2f}. The risk bands (Low < "
                  f"{DEFAULT_RISK_BANDS.low_upper:.2f} <= Medium < {DEFAULT_RISK_BANDS.high_lower:.2f}"
                  f" <= High) are a separate business presentation choice and are not "
                  f"statistically validated.")
EXPLANATION_NOTE = ("One-feature-at-a-time sensitivity analysis: each feature is set to the "
                    "reference value and the customer is re-scored. This is not SHAP and not a "
                    "causal explanation. It shows how the model's score reacts, not why a "
                    "customer leaves.")
GLOBAL_IMPORTANCE_NOTE = ("Permutation importance from Day 4 (ROC-AUC drop on the Day 3 test set, "
                          "10 repeats). It measures how much the model relies on a feature overall. "
                          "It is not causal and has no direction.")
PERFORMANCE_NOTE = ("Saved Day 3 results. All test metrics were measured once on the 1,409-customer "
                    "test split at threshold 0.50. Nothing here is recomputed or retrained.")


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------
class IntegrityError(RuntimeError):
    """Raised when the approved model or dataset cannot be verified."""


@dataclass
class IntegrityCheck:
    name: str
    path: str
    expected: str
    actual: str
    ok: bool
    detail: str = ""


@dataclass
class IntegrityReport:
    checks: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    @property
    def failures(self) -> list:
        return [c for c in self.checks if not c.ok]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "check": c.name, "file": c.path, "status": "PASS" if c.ok else "FAIL",
            "expected": c.expected, "actual": c.actual, "detail": c.detail,
        } for c in self.checks])


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_key(path: Path) -> tuple:
    """(path, size, mtime) so a cached result is recomputed if the file changes."""
    path = Path(path)
    if not path.is_file():
        return (str(path), -1, -1)
    st = path.stat()
    return (str(path.resolve()), st.st_size, st.st_mtime_ns)


def _hash_check(name: str, path: Path, expected: str) -> IntegrityCheck:
    path = Path(path)
    if not path.is_file():
        return IntegrityCheck(name, str(path), expected, "missing", False, "file not found")
    actual = bytes_sha256(path.read_bytes())
    ok = actual == expected
    return IntegrityCheck(name, str(path), expected, actual, ok,
                          "matches approved SHA-256" if ok else "SHA-256 does not match")


def _cleaned_check(raw_path: Path, cleaned_path: Path) -> IntegrityCheck:
    name = "Cleaned dataset (Day 2)"
    expected = "equal to raw data after Day 2 cleaning"
    cleaned_path = Path(cleaned_path)
    if not cleaned_path.is_file():
        return IntegrityCheck(name, str(cleaned_path), expected, "missing", False, "file not found")
    try:
        rebuilt = clean_dataset(load_raw_dataset(raw_path)).cleaned.reset_index(drop=True)
        stored = load_cleaned_dataset(cleaned_path).reset_index(drop=True)
        pd.testing.assert_frame_equal(stored, rebuilt, check_exact=False, rtol=0, atol=1e-9)
    except Exception as exc:  # any difference or read error is a failure
        return IntegrityCheck(name, str(cleaned_path), expected, "different", False,
                              f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
    return IntegrityCheck(name, str(cleaned_path), expected, "equal", True,
                          f"{len(stored)} rows match (content check; line endings ignored)")


def verify_integrity(model_path: Path = BEST_MODEL_PATH, raw_path: Path = RAW_DATA_PATH,
                     cleaned_path: Path = PROCESSED_DATA_PATH,
                     expected_model: str | None = None,
                     expected_dataset: str | None = None) -> IntegrityReport:
    """Check the model and datasets. Never raises; failures are reported."""
    expected_model = expected_model or EXPECTED_MODEL_SHA256
    expected_dataset = expected_dataset or EXPECTED_DATASET_SHA256
    report = IntegrityReport()
    report.checks.append(_hash_check("Approved model", model_path, expected_model))
    raw_check = _hash_check("Original dataset", raw_path, expected_dataset)
    report.checks.append(raw_check)
    if raw_check.ok:
        report.checks.append(_cleaned_check(raw_path, cleaned_path))
    else:
        report.checks.append(IntegrityCheck("Cleaned dataset (Day 2)", str(cleaned_path),
                                            "equal to raw data after Day 2 cleaning", "not checked",
                                            False, "skipped because the original dataset failed"))
    return report


@lru_cache(maxsize=8)
def _verify_cached(model_key: tuple, raw_key: tuple, cleaned_key: tuple,
                   expected_model: str, expected_dataset: str) -> IntegrityReport:
    return verify_integrity(Path(model_key[0]), Path(raw_key[0]), Path(cleaned_key[0]),
                            expected_model, expected_dataset)


def current_integrity() -> IntegrityReport:
    """Integrity of the project files, re-checked whenever a file's size or mtime changes."""
    return _verify_cached(_file_key(BEST_MODEL_PATH), _file_key(RAW_DATA_PATH),
                          _file_key(PROCESSED_DATA_PATH), EXPECTED_MODEL_SHA256,
                          EXPECTED_DATASET_SHA256)


def load_verified_model(model_path: Path = BEST_MODEL_PATH, expected: str | None = None):
    """Read the model bytes once, check their SHA-256, then load THOSE bytes.

    There is no alternative or fallback model: any mismatch raises IntegrityError.
    """
    expected = expected or EXPECTED_MODEL_SHA256
    model_path = Path(model_path)
    if not model_path.is_file():
        raise IntegrityError(f"Approved model not found: {model_path}")
    data = model_path.read_bytes()
    actual = bytes_sha256(data)
    if actual != expected:
        raise IntegrityError(f"Model SHA-256 mismatch: expected {expected}, got {actual}. "
                             "Predictions are disabled.")
    model = joblib.load(io.BytesIO(data))
    if list(getattr(model, "feature_names_in_", [])) != MODEL_FEATURES:
        raise IntegrityError("Model features do not match the approved Day 3 feature list.")
    return model


@lru_cache(maxsize=2)
def _verified_model_cached(key: tuple, expected: str):
    return load_verified_model(Path(key[0]), expected)


def get_verified_model():
    """Approved model for the dashboard, or IntegrityError. Never a fallback.

    The model, raw dataset and cleaned dataset must all pass verification
    first, because the explanations use the cleaned data as their reference.
    """
    report = current_integrity()
    if not report.ok:
        names = ", ".join(c.name for c in report.failures)
        raise IntegrityError(f"Integrity verification failed ({names}). Predictions are disabled.")
    return _verified_model_cached(_file_key(BEST_MODEL_PATH), EXPECTED_MODEL_SHA256)


def clear_caches() -> None:
    """Forget cached integrity results and the cached model (used by tests)."""
    _verify_cached.cache_clear()
    _verified_model_cached.cache_clear()


# ---------------------------------------------------------------------------
# Business overview (historical) and predicted risk distribution
# ---------------------------------------------------------------------------
def load_overview(cleaned_path: Path = PROCESSED_DATA_PATH) -> dict:
    """Historical facts from the cleaned dataset. No model involved."""
    df = load_cleaned_dataset(cleaned_path)
    counts = df["Churn"].astype(str).value_counts()
    total = int(len(df))
    churned = int(counts.get("Yes", 0))
    stayed = int(counts.get("No", 0))
    return {
        "total_customers": total,
        "churned": churned,
        "stayed": stayed,
        "churn_rate": churned / total if total else float("nan"),
        "distribution": pd.DataFrame({"Churn (actual)": ["No", "Yes"],
                                      "customers": [stayed, churned]}),
    }


def score_test_split(model, cleaned_path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Score the Day 3 test split (same 80/20 stratified split, random_state=42).

    Returns one row per test customer: actual churn, model score, predicted class
    at the unchanged threshold and risk band.
    """
    df = load_cleaned_dataset(cleaned_path)
    X, y = split_features_target(df)
    _, X_test, _, y_test = make_train_test_split(X, y)
    scores = score_frame(model, X_test)
    meta = load_metadata()
    threshold = float(meta.get("threshold", CLASSIFICATION_THRESHOLD))
    return pd.DataFrame({
        "actual_churn": ["Yes" if v == 1 else "No" for v in y_test.to_numpy()],
        "model_score": scores,
        "predicted_class": ["Yes" if s >= threshold else "No" for s in scores],
        "risk_band": [DEFAULT_RISK_BANDS.classify(float(s)) for s in scores],
    }, index=X_test.index)


def risk_distribution(scored: pd.DataFrame) -> pd.DataFrame:
    """Counts per risk band (Low / Medium / High, always in that order)."""
    counts = scored["risk_band"].value_counts().reindex(RISK_ORDER, fill_value=0)
    total = int(counts.sum())
    return pd.DataFrame({
        "risk_band": RISK_ORDER,
        "customers": [int(v) for v in counts.to_numpy()],
        "share": [float(v) / total if total else float("nan") for v in counts.to_numpy()],
    })


def band_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Per band: customers, score range and the share that actually churned (test split)."""
    rows = []
    for band in RISK_ORDER:
        part = scored[scored["risk_band"] == band]
        rows.append({
            "risk_band": band,
            "customers": int(len(part)),
            "min_score": float(part["model_score"].min()) if len(part) else float("nan"),
            "max_score": float(part["model_score"].max()) if len(part) else float("nan"),
            "actual_churn_rate": float((part["actual_churn"] == "Yes").mean()) if len(part)
            else float("nan"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Saved Day 3 / Day 4 / Day 5 results (read-only)
# ---------------------------------------------------------------------------
def _require(path: Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Expected saved result is missing: {path}")
    return path


def load_day3_metrics(path: Path = COMPARISON_CSV_PATH) -> pd.DataFrame:
    return pd.read_csv(_require(path))


def recommended_model_row(metrics: pd.DataFrame) -> pd.Series:
    rec = metrics[metrics["recommended"].astype(str) == "True"]
    if len(rec) != 1:
        raise ValueError("Day 3 comparison must contain exactly one recommended model.")
    return rec.iloc[0]


def load_day4_importance(path: Path = IMPORTANCE_CSV_PATH) -> pd.DataFrame:
    return pd.read_csv(_require(path))


def load_day4_segments(path: Path = SEGMENTS_CSV_PATH) -> pd.DataFrame:
    return pd.read_csv(_require(path))


def load_day5_reference(path: Path = REFERENCE_PROFILE_PATH) -> dict:
    return json.loads(_require(path).read_text(encoding="utf-8"))


def load_model_metadata(path: Path = BEST_MODEL_METADATA_PATH) -> dict:
    return json.loads(_require(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Input form support
# ---------------------------------------------------------------------------
def form_options(model) -> dict[str, list]:
    """Allowed values per categorical feature, taken from the fitted model."""
    return {f: list(v) for f, v in known_categories(model).items()}


def dependent_options(feature: str, options: list, values: dict) -> list:
    """Restrict options that depend on another field, like every row of the dataset.

    - Internet add-ons: only 'No internet service' when InternetService is 'No',
      otherwise every option except 'No internet service'.
    - MultipleLines: only 'No phone service' when PhoneService is 'No',
      otherwise every option except 'No phone service'.
    """
    if feature in INTERNET_ADDONS:
        if values.get("InternetService") == "No":
            return [o for o in options if o == NO_INTERNET]
        return [o for o in options if o != NO_INTERNET]
    if feature == "MultipleLines":
        if values.get("PhoneService") == "No":
            return [o for o in options if o == NO_PHONE]
        return [o for o in options if o != NO_PHONE]
    return list(options)


def build_customer(values: dict) -> dict:
    """Form values -> the 19-feature dict the Day 5 validator expects.

    Values are passed through unchanged (no rounding, no clamping, no defaults);
    only keys outside the 19 model features are dropped. Missing keys stay
    missing so the validator reports them.
    """
    customer = {f: values[f] for f in MODEL_FEATURES if f in values}
    if "SeniorCitizen" in customer and isinstance(customer["SeniorCitizen"], str) \
            and customer["SeniorCitizen"] in ("0", "1"):
        customer["SeniorCitizen"] = int(customer["SeniorCitizen"])
    return customer


# ---------------------------------------------------------------------------
# Customer analysis (Day 5 functions only)
# ---------------------------------------------------------------------------
@dataclass
class CustomerAnalysis:
    ok: bool
    customer: dict
    errors: list = field(default_factory=list)
    prediction: object = None          # src.prediction.PredictionResult
    explanation: pd.DataFrame | None = None
    recommendations: list = field(default_factory=list)


def run_customer_analysis(customer: dict, model) -> CustomerAnalysis:
    """Validate, predict, explain and recommend using the approved Day 5 functions.

    Invalid input is returned as ok=False with every validation message; nothing
    is guessed or silently corrected.
    """
    try:
        prediction = predict_customer(customer, model)
    except CustomerValidationError as exc:
        return CustomerAnalysis(ok=False, customer=dict(customer), errors=list(exc.errors))
    explanation = explain_customer(customer, model)
    recommendations = recommend_retention(customer, explanation, model)
    return CustomerAnalysis(ok=True, customer=dict(customer), prediction=prediction,
                            explanation=explanation, recommendations=recommendations)


__all__ = [
    "EXPECTED_MODEL_SHA256", "EXPECTED_DATASET_SHA256", "IntegrityError", "IntegrityReport",
    "verify_integrity", "current_integrity", "load_verified_model", "get_verified_model",
    "clear_caches", "load_overview", "score_test_split", "risk_distribution", "band_summary",
    "load_day3_metrics", "recommended_model_row", "load_day4_importance", "load_day4_segments",
    "load_day5_reference", "load_model_metadata", "form_options", "dependent_options",
    "build_customer", "CustomerAnalysis", "run_customer_analysis", "SCORE_NOTE",
    "RECOMMENDATION_NOTE", "THRESHOLD_NOTE", "EXPLANATION_NOTE", "GLOBAL_IMPORTANCE_NOTE",
    "PERFORMANCE_NOTE", "HISTORICAL_LABEL", "PREDICTED_LABEL", "reference_profile",
    "reference_profile_rows", "reference_score", "NUMERIC_FEATURES", "CATEGORICAL_FEATURES",
    "MODEL_FEATURES", "DEFAULT_RISK_BANDS", "CLASSIFICATION_THRESHOLD", "RISK_ORDER",
    "IMPORTANCE_CHART_PATH", "CONFUSION_MATRIX_PNG", "ROC_CURVE_PNG", "MODEL_COMPARISON_PNG",
]
