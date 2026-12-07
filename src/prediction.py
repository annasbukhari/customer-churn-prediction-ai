"""
Customer Churn Prediction AI - Day 5 prediction module.

A standalone, validated prediction system for ONE customer, built on the
approved Day 3 pipeline (models/best_model.joblib). Nothing is retrained.

    1. validate_customer()      strict input validation (19 features)
    2. predict_customer()       class (Yes/No) at the unchanged 0.5 threshold,
                                 model score, risk band, warnings, metadata
    3. explain_customer()       one-feature-at-a-time SENSITIVITY analysis
                                 against a reference profile from the TRAINING data
    4. recommend_retention()    simple rule-based retention suggestions

Important: the model score (predict_proba) is NOT a calibrated real-world churn
probability. The model was trained with class_weight="balanced", which pushes
scores upward. Use scores to rank and compare customers.
"""

from __future__ import annotations

import json
import math
import numbers
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.model_training import (
    BEST_MODEL_METADATA_PATH,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    CLASSIFICATION_THRESHOLD,
    NUMERIC_FEATURES,
    OUTPUTS_DIR,
    REPORTS_DIR,
    load_model,
    load_model_data,
    make_train_test_split,
    prepare_new_records,
    split_features_target,
)

# ---------------------------------------------------------------------------
# Schema (taken from the Day 3 pipeline; checked against the loaded model)
# ---------------------------------------------------------------------------
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES   # exact Day 3 order
FORBIDDEN_FIELDS = {"customerID", "Churn"}

INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]
NO_INTERNET = "No internet service"
NO_PHONE = "No phone service"

# Observed training range (Day 3 training split); values outside get a warning, not a rejection
TRAINING_TENURE_MAX = 72

SCORE_NOTE = ("The model score is the Random Forest's predict_proba output. It is NOT a calibrated "
              "real-world churn probability: the model was trained with class_weight='balanced', "
              "which pushes scores upward. Use it to rank and compare customers.")

REFERENCE_PROFILE_PATH = OUTPUTS_DIR / "day5_reference_profile.json"
PREDICTION_REPORT_PATH = REPORTS_DIR / "day5_prediction_report.md"


class CustomerValidationError(ValueError):
    """Raised when a customer record is invalid. `errors` lists every problem found."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("Invalid customer input:\n- " + "\n- ".join(self.errors))


# ---------------------------------------------------------------------------
# Model and categories
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _load_model_cached(path_str: str):
    return load_model(Path(path_str))


def get_model(path: Path = BEST_MODEL_PATH):
    """Load the approved pipeline (read-only, cached per path)."""
    model = _load_model_cached(str(Path(path).resolve()))
    if list(model.feature_names_in_) != MODEL_FEATURES:
        raise ValueError("Saved model features do not match the Day 3 feature list.")
    return model


def known_categories(model) -> dict[str, list]:
    """Categories the fitted OneHotEncoder saw in training, per categorical feature."""
    encoder = model.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
    return {f: list(c) for f, c in zip(CATEGORICAL_FEATURES, encoder.categories_)}


def load_metadata(path: Path = BEST_MODEL_METADATA_PATH) -> dict:
    """Model metadata written on Day 3 (empty dict if the file is missing)."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


# ---------------------------------------------------------------------------
# 1. Validation
# ---------------------------------------------------------------------------
def _is_real_number(value) -> bool:
    """True for int/float (incl. numpy), False for bool and everything else."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def validate_customer(customer: dict, model=None, allow_unseen_categories: bool = True
                      ) -> tuple[dict, list[str]]:
    """Validate one customer record strictly. Nothing is silently replaced.

    Rules:
        - input must be a dict with exactly the 19 model features
          (customerID / Churn and any other extra key are rejected);
        - tenure: whole number >= 0; MonthlyCharges > 0; TotalCharges >= 0;
          numbers must be real int/float (no strings, no bool), finite (no NaN/inf);
        - SeniorCitizen: integer 0 or 1;
        - other categorical features: non-empty text without leading/trailing spaces;
        - a text value the model never saw in training is ACCEPTED with a warning
          (the pipeline's OneHotEncoder uses handle_unknown='ignore'), unless
          allow_unseen_categories=False;
        - service consistency (as in every row of the dataset): InternetService 'No'
          <=> internet add-ons 'No internet service'; PhoneService 'No' <=>
          MultipleLines 'No phone service'.

    Returns:
        (clean copy of the record in model feature order, list of warnings)

    Raises:
        CustomerValidationError with every problem found.
    """
    if not isinstance(customer, dict):
        raise CustomerValidationError([f"Customer must be a dict, got {type(customer).__name__}."])
    model = model if model is not None else get_model()
    categories = known_categories(model)
    errors: list[str] = []
    warnings: list[str] = []

    keys = set(customer)
    for bad in sorted(keys & FORBIDDEN_FIELDS):
        errors.append(f"'{bad}' must not be sent: it is not a model feature.")
    for extra in sorted(keys - set(MODEL_FEATURES) - FORBIDDEN_FIELDS, key=str):
        errors.append(f"Unexpected feature '{extra}'.")
    for missing in [f for f in MODEL_FEATURES if f not in customer]:
        errors.append(f"Missing required feature '{missing}'.")

    # Numeric features
    for f in NUMERIC_FEATURES:
        if f not in customer:
            continue
        v = customer[f]
        if not _is_real_number(v):
            errors.append(f"{f} must be a number, got {type(v).__name__} {v!r}.")
            continue
        if not math.isfinite(float(v)):
            errors.append(f"{f} must be a finite number, got {v!r}.")
            continue
        if f == "tenure":
            if float(v) < 0 or float(v) != int(v):
                errors.append(f"tenure must be a whole number of months >= 0, got {v!r}.")
            elif v > TRAINING_TENURE_MAX:
                warnings.append(f"tenure {v} is above the training maximum ({TRAINING_TENURE_MAX}); "
                                "the model has not seen such values.")
        elif f == "MonthlyCharges" and float(v) <= 0:
            errors.append(f"MonthlyCharges must be > 0, got {v!r}.")
        elif f == "TotalCharges" and float(v) < 0:
            errors.append(f"TotalCharges must be >= 0, got {v!r}.")

    # Categorical features
    for f in CATEGORICAL_FEATURES:
        if f not in customer:
            continue
        v = customer[f]
        if f == "SeniorCitizen":
            if not (_is_real_number(v) and float(v) in (0.0, 1.0) and float(v) == int(v)):
                errors.append(f"SeniorCitizen must be the integer 0 or 1, got {v!r}.")
            continue
        if not isinstance(v, str):
            errors.append(f"{f} must be text, got {type(v).__name__} {v!r}.")
        elif v.strip() == "":
            errors.append(f"{f} must not be empty.")
        elif v != v.strip():
            errors.append(f"{f} has leading/trailing spaces: {v!r}.")
        elif v not in categories[f]:
            msg = (f"{f}='{v}' was never seen in training (known: {categories[f]}). "
                   "The model ignores it (all one-hot columns 0).")
            if allow_unseen_categories:
                warnings.append(msg)
            else:
                errors.append(msg)

    # Service consistency (only when the values involved are known categories)
    internet = customer.get("InternetService")
    if internet in categories["InternetService"]:
        for addon in INTERNET_ADDONS:
            val = customer.get(addon)
            if not isinstance(val, str) or val not in categories[addon]:
                continue
            if internet == "No" and val != NO_INTERNET:
                errors.append(f"{addon} must be '{NO_INTERNET}' when InternetService is 'No' (got '{val}').")
            if internet != "No" and val == NO_INTERNET:
                errors.append(f"{addon} is '{NO_INTERNET}' but InternetService is '{internet}'.")
    phone, lines = customer.get("PhoneService"), customer.get("MultipleLines")
    if phone in categories["PhoneService"] and lines in categories["MultipleLines"]:
        if phone == "No" and lines != NO_PHONE:
            errors.append(f"MultipleLines must be '{NO_PHONE}' when PhoneService is 'No' (got '{lines}').")
        if phone == "Yes" and lines == NO_PHONE:
            errors.append(f"MultipleLines is '{NO_PHONE}' but PhoneService is 'Yes'.")

    if errors:
        raise CustomerValidationError(errors)
    clean = {f: customer[f] for f in MODEL_FEATURES}
    clean["SeniorCitizen"] = int(clean["SeniorCitizen"])
    return clean, warnings


def to_model_frame(records: list[dict]) -> pd.DataFrame:
    """Validated records -> DataFrame in the exact model order with Day 2 dtypes."""
    return prepare_new_records(records)[MODEL_FEATURES]


# ---------------------------------------------------------------------------
# 2. Risk bands
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskBands:
    """Configurable score bands. NOT statistically validated.

    score <  low_upper              -> Low
    low_upper <= score < high_lower -> Medium
    score >= high_lower             -> High

    Defaults sit symmetrically around the model's 0.5 decision threshold, so every
    'High' customer is predicted 'Yes', every 'Low' customer 'No', and 'Medium'
    covers scores near the threshold. The bands are separate from the threshold.
    """

    low_upper: float = 0.35
    high_lower: float = 0.65

    def __post_init__(self):
        for name in ("low_upper", "high_lower"):
            v = getattr(self, name)
            if not _is_real_number(v) or not math.isfinite(float(v)):
                raise ValueError(f"{name} must be a finite number, got {v!r}.")
        if not 0.0 < self.low_upper < self.high_lower < 1.0:
            raise ValueError(f"Risk bands need 0 < low_upper < high_lower < 1, got "
                             f"low_upper={self.low_upper}, high_lower={self.high_lower}.")

    def classify(self, score: float) -> str:
        """Return 'Low', 'Medium' or 'High' for a score in [0, 1]."""
        if not _is_real_number(score) or not math.isfinite(float(score)) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Score must be a number in [0, 1], got {score!r}.")
        if score < self.low_upper:
            return "Low"
        if score < self.high_lower:
            return "Medium"
        return "High"


DEFAULT_RISK_BANDS = RiskBands()


# ---------------------------------------------------------------------------
# 3. Prediction
# ---------------------------------------------------------------------------
@dataclass
class PredictionResult:
    predicted_class: str            # "Yes" / "No" at the unchanged threshold
    model_score: float              # predict_proba for class 1 (not calibrated)
    decision_threshold: float
    risk_band: str
    risk_bands: dict
    model_name: str
    scikit_learn_version: str
    warnings: list = field(default_factory=list)
    score_note: str = SCORE_NOTE

    def to_dict(self) -> dict:
        return asdict(self)


def score_frame(model, frame: pd.DataFrame) -> np.ndarray:
    """Model scores for a prepared frame. Rounded to 10 decimals so tiny float
    noise from parallel tree averaging cannot change results between runs."""
    return np.round(model.predict_proba(frame[MODEL_FEATURES])[:, 1], 10)


def predict_customer(customer: dict, model=None, risk_bands: RiskBands = DEFAULT_RISK_BANDS,
                     allow_unseen_categories: bool = True) -> PredictionResult:
    """Validate one customer and return the prediction (raises CustomerValidationError)."""
    if not isinstance(risk_bands, RiskBands):
        raise ValueError("risk_bands must be a RiskBands instance.")
    model = model if model is not None else get_model()
    clean, warnings = validate_customer(customer, model, allow_unseen_categories)
    score = float(score_frame(model, to_model_frame([clean]))[0])
    meta = load_metadata()
    threshold = float(meta.get("threshold", CLASSIFICATION_THRESHOLD))
    return PredictionResult(
        predicted_class="Yes" if score >= threshold else "No",
        model_score=score,
        decision_threshold=threshold,
        risk_band=risk_bands.classify(score),
        risk_bands={"low_upper": risk_bands.low_upper, "high_lower": risk_bands.high_lower},
        model_name=meta.get("model_name", type(model.named_steps["model"]).__name__),
        scikit_learn_version=meta.get("scikit_learn_version", "unknown"),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 4. Reference profile and sensitivity explanation
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _reference_profile_cached() -> tuple:
    df = load_model_data()
    X, y = split_features_target(df)
    X_train, _, _, _ = make_train_test_split(X, y)   # training split only; test set not used
    profile = {}
    for f in NUMERIC_FEATURES:
        profile[f] = float(X_train[f].median())
    for f in CATEGORICAL_FEATURES:
        counts = X_train[f].astype(object).value_counts()
        top = counts[counts == counts.max()].index
        value = sorted(top, key=str)[0]            # deterministic tie-break
        profile[f] = int(value) if f == "SeniorCitizen" else str(value)
    return tuple(profile.items()), len(X_train)


def reference_profile() -> dict:
    """Reference values from the Day 3 TRAINING split (5,634 rows):
    median for numerical features, most frequent value (mode) for categorical ones."""
    items, _ = _reference_profile_cached()
    return dict(items)


def reference_profile_rows() -> int:
    """Number of training rows used for the reference profile."""
    return _reference_profile_cached()[1]


def _consistent(record: dict) -> bool:
    """True if a (possibly modified) record keeps the dataset's service structure."""
    internet = record["InternetService"]
    for addon in INTERNET_ADDONS:
        if (internet == "No") != (record[addon] == NO_INTERNET):
            return False
    return (record["PhoneService"] == "No") == (record["MultipleLines"] == NO_PHONE)


def explain_customer(customer: dict, model=None, reference: dict | None = None,
                     allow_unseen_categories: bool = True) -> pd.DataFrame:
    """One-feature-at-a-time SENSITIVITY analysis (not SHAP, not causal).

    For each of the 19 features: replace the customer's value with the reference
    value, re-score, and report score_change = modified score - original score.

        score_change < 0 -> with the reference value the score is LOWER, i.e. the
                            customer's actual value pushes the score UP.
        score_change > 0 -> the customer's actual value pushes the score DOWN.

    Features already equal to the reference have change 0. Rows whose replacement
    creates a combination never seen in the data (e.g. InternetService 'No' with
    OnlineSecurity 'No') are flagged consistent_profile=False.

    Returns a DataFrame ranked by absolute change (largest first; ties by name).
    """
    model = model if model is not None else get_model()
    clean, _ = validate_customer(customer, model, allow_unseen_categories)
    reference = reference if reference is not None else reference_profile()
    missing_ref = [f for f in MODEL_FEATURES if f not in reference]
    if missing_ref:
        raise ValueError(f"Reference profile is missing features: {missing_ref}")

    variants = [clean]
    for f in MODEL_FEATURES:
        variants.append({**clean, f: reference[f]})
    scores = score_frame(model, to_model_frame(variants))
    original = float(scores[0])

    rows = []
    for i, f in enumerate(MODEL_FEATURES, start=1):
        same = clean[f] == reference[f]
        change = 0.0 if same else round(float(scores[i]) - original, 6)
        if same:
            direction = "same as reference (no change)"
        elif change < 0:
            direction = "customer's value raises the score (reference lowers it)"
        elif change > 0:
            direction = "customer's value lowers the score (reference raises it)"
        else:
            direction = "no measurable effect"
        rows.append({
            "feature": f,
            "customer_value": clean[f],
            "reference_value": reference[f],
            "original_score": round(original, 6),
            "score_with_reference": round(original + change, 6),
            "score_change": change,
            "abs_change": abs(change),
            "direction": direction,
            "consistent_profile": _consistent({**clean, f: reference[f]}) if not same else True,
        })
    out = pd.DataFrame(rows).sort_values(["abs_change", "feature"], ascending=[False, True])
    out.insert(0, "rank", range(1, len(out) + 1))
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Rule-based retention recommendations (separate from the model)
# ---------------------------------------------------------------------------
RETENTION_RULES = [
    # (id, feature, condition on the customer record, suggestion)
    ("contract", "Contract", lambda c: c["Contract"] == "Month-to-month",
     "Month-to-month contract: consider offering an appropriate longer-term plan."),
    ("tenure", "tenure", lambda c: c["tenure"] <= 12,
     "Short tenure (12 months or less): consider onboarding and early-life support."),
    ("security", "OnlineSecurity",
     lambda c: c["InternetService"] != "No" and c["OnlineSecurity"] == "No",
     "No online security: consider explaining the available security options."),
    ("support", "TechSupport",
     lambda c: c["InternetService"] != "No" and c["TechSupport"] == "No",
     "No tech support: consider offering relevant support options."),
    ("payment", "PaymentMethod", lambda c: c["PaymentMethod"] == "Electronic check",
     "Electronic check payment: consider offering convenient automatic payment options."),
    ("fiber", "InternetService", lambda c: c["InternetService"] == "Fiber optic",
     "Fiber optic service: consider a service-experience check-in to understand any issues."),
]

RECOMMENDATION_NOTE = ("Rule-based suggestions from the customer's own values. They are separate "
                       "from the model prediction, are not guaranteed to reduce churn, and should "
                       "be tested (e.g. with a control group) before wide use.")


def recommend_retention(customer: dict, explanation: pd.DataFrame | None = None,
                        model=None) -> list[dict]:
    """Return rule-based suggestions that match this customer's actual values.

    A rule only fires when the customer lacks the thing suggested (e.g. no
    security suggestion if OnlineSecurity is 'Yes' or there is no internet).
    If an explanation is given, each suggestion also reports what the
    sensitivity analysis found for that feature:
        "raises score vs reference"  - the customer's value pushes the score up
        "same as reference"          - the value equals the reference, so the
                                       one-at-a-time method cannot measure it
        "lowers score vs reference" / "no measurable effect"
    Suggestions whose feature raises the score are listed first.
    """
    model = model if model is not None else get_model()
    clean, _ = validate_customer(customer, model)
    lookup = {}
    if explanation is not None and not explanation.empty:
        for _, row in explanation.iterrows():
            if row["direction"].startswith("same"):
                lookup[row["feature"]] = "same as reference"
            elif row["score_change"] < 0:
                lookup[row["feature"]] = "raises score vs reference"
            elif row["score_change"] > 0:
                lookup[row["feature"]] = "lowers score vs reference"
            else:
                lookup[row["feature"]] = "no measurable effect"
    order = [r[0] for r in RETENTION_RULES]
    recs = []
    for rule_id, feature, condition, text in RETENTION_RULES:
        if condition(clean):
            recs.append({
                "rule": rule_id,
                "feature": feature,
                "customer_value": clean[feature],
                "suggestion": text,
                "sensitivity_result": lookup.get(feature, "not computed"),
            })
    recs.sort(key=lambda r: (r["sensitivity_result"] != "raises score vs reference",
                             order.index(r["rule"])))
    return recs


def reference_score(model=None) -> float:
    """Model score of the reference profile itself (for context in reports)."""
    model = model if model is not None else get_model()
    return float(score_frame(model, to_model_frame([reference_profile()]))[0])
