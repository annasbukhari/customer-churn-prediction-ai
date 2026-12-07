"""
Tests for Day 5 (standalone prediction, risk bands, sensitivity explanation,
retention suggestions).

Run from the project root:
    python -m pytest -v

All tests are deterministic and offline. They read the approved Day 3 model
and never change it. Customer records below are hand-made test inputs, not
dataset records.
"""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import day5_predict  # noqa: E402
from src import model_training as mt  # noqa: E402
from src import prediction as pr  # noqa: E402
from src import preprocessing as pp  # noqa: E402

RAW_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

pytestmark = pytest.mark.skipif(
    not (mt.BEST_MODEL_PATH.is_file() and pp.PROCESSED_DATA_PATH.is_file()),
    reason="Run day2_preprocessing.py and day3_train.py first",
)

# Approved Day 1-4 files that Day 5 must not change
PROTECTED_FILES = [
    "day1_eda.py", "day2_preprocessing.py", "day3_train.py", "day4_explain.py",
    "src/__init__.py", "src/preprocessing.py", "src/model_training.py", "src/explainability.py",
    "tests/test_day1_eda.py", "tests/test_day2_preprocessing.py",
    "tests/test_day3_model_training.py", "tests/test_day4_explainability.py",
    "requirements.txt", "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "dataset/processed/telco_churn_cleaned.csv",
    "models/best_model.joblib", "models/best_model_metadata.json",
    "outputs/day3_model_comparison.csv", "outputs/day4_permutation_importance.csv",
    "outputs/day4_segment_analysis.csv", "outputs/day4_feature_importance.png",
    "reports/day3_model_comparison.txt", "reports/day4_explainability_report.md",
]

HIGH = day5_predict.SAMPLE_CUSTOMERS["Sample A - new month-to-month fiber customer"]
LOW = day5_predict.SAMPLE_CUSTOMERS["Sample B - long-tenure two-year DSL customer"]
NO_INTERNET_CUSTOMER = {
    **LOW, "InternetService": "No", "OnlineSecurity": "No internet service",
    "OnlineBackup": "No internet service", "DeviceProtection": "No internet service",
    "TechSupport": "No internet service", "StreamingTV": "No internet service",
    "StreamingMovies": "No internet service", "MonthlyCharges": 20.0, "TotalCharges": 1160.0,
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _errors(customer) -> list[str]:
    with pytest.raises(pr.CustomerValidationError) as info:
        pr.validate_customer(customer)
    return info.value.errors


@pytest.fixture(scope="module")
def model():
    return pr.get_model()


# --- Model loading -------------------------------------------------------------
def test_model_loads_with_expected_features(model):
    assert list(model.feature_names_in_) == pr.MODEL_FEATURES
    assert len(pr.MODEL_FEATURES) == 19 and "customerID" not in pr.MODEL_FEATURES


def test_model_metadata_threshold_unchanged():
    meta = pr.load_metadata()
    assert meta["threshold"] == 0.5 and meta["model_name"] == "Random Forest"


# --- Valid input ---------------------------------------------------------------
def test_valid_customer_passes_in_model_order(model):
    clean, warnings = pr.validate_customer(dict(reversed(list(HIGH.items()))), model)
    assert list(clean) == pr.MODEL_FEATURES
    assert warnings == []


def test_validation_does_not_modify_input():
    customer = copy.deepcopy(HIGH)
    pr.predict_customer(customer)
    assert customer == HIGH


# --- Missing / unexpected features --------------------------------------------
def test_missing_feature_rejected():
    customer = {k: v for k, v in HIGH.items() if k != "Contract"}
    assert any("Missing required feature 'Contract'" in e for e in _errors(customer))


def test_unexpected_feature_rejected():
    assert any("Unexpected feature 'favourite_colour'" in e
               for e in _errors({**HIGH, "favourite_colour": "blue"}))


def test_customer_id_rejected():
    assert any("customerID" in e for e in _errors({**HIGH, "customerID": "0001-AAAA"}))


def test_non_dict_input_rejected():
    with pytest.raises(pr.CustomerValidationError):
        pr.validate_customer(["not", "a", "dict"])


def test_all_errors_reported_together():
    errs = _errors({**HIGH, "tenure": -1, "MonthlyCharges": 0, "Contract": ""})
    assert len(errs) == 3


# --- Numeric values -------------------------------------------------------------
@pytest.mark.parametrize("field,value", [
    ("tenure", -1), ("tenure", 2.5), ("MonthlyCharges", 0), ("MonthlyCharges", -5.0),
    ("TotalCharges", -0.01), ("tenure", "12"), ("MonthlyCharges", "70.5"),
    ("TotalCharges", None), ("tenure", True),
])
def test_invalid_numeric_values_rejected(field, value):
    assert any(field in e for e in _errors({**HIGH, field: value}))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), np.nan])
@pytest.mark.parametrize("field", ["tenure", "MonthlyCharges", "TotalCharges"])
def test_nan_and_infinity_rejected(field, value):
    assert any("finite" in e for e in _errors({**HIGH, field: value}))


def test_numpy_numbers_accepted():
    clean, _ = pr.validate_customer({**HIGH, "tenure": np.int64(3), "MonthlyCharges": np.float64(89.5)})
    assert clean["tenure"] == 3


def test_tenure_above_training_range_warns_not_rejects():
    clean, warnings = pr.validate_customer({**LOW, "tenure": 80})
    assert clean["tenure"] == 80 and any("training maximum" in w for w in warnings)


# --- Categories and types ---------------------------------------------------
@pytest.mark.parametrize("field,value", [
    ("Contract", 1), ("gender", None), ("Partner", ""), ("PaymentMethod", "  Electronic check"),
    ("SeniorCitizen", 2), ("SeniorCitizen", "1"), ("SeniorCitizen", True), ("SeniorCitizen", 0.5),
])
def test_invalid_categories_and_types_rejected(field, value):
    assert any(field in e for e in _errors({**HIGH, field: value}))


def test_inconsistent_services_rejected():
    errs = _errors({**HIGH, "InternetService": "No"})        # add-ons still 'No'
    assert any("No internet service" in e for e in errs)
    errs = _errors({**HIGH, "PhoneService": "No"})           # MultipleLines still 'No'
    assert any("No phone service" in e for e in errs)


def test_unseen_category_accepted_with_warning_and_predicts():
    customer = {**HIGH, "PaymentMethod": "Mobile wallet"}
    result = pr.predict_customer(customer)
    assert any("never seen in training" in w for w in result.warnings)
    assert 0.0 <= result.model_score <= 1.0


def test_unseen_category_rejected_in_strict_mode():
    with pytest.raises(pr.CustomerValidationError, match="never seen"):
        pr.validate_customer({**HIGH, "PaymentMethod": "Mobile wallet"},
                             allow_unseen_categories=False)


def test_unseen_category_matches_pipeline_handle_unknown(model):
    """The pipeline ignores unknown categories, so the score must equal the score
    with every PaymentMethod one-hot column set to 0, computed directly."""
    customer = {**HIGH, "PaymentMethod": "Mobile wallet"}
    score = pr.predict_customer(customer, model).model_score
    frame = pr.to_model_frame([customer])
    encoded = model.named_steps["preprocess"].transform(frame)
    names = list(model.named_steps["preprocess"].get_feature_names_out())
    pay_cols = [i for i, n in enumerate(names) if "PaymentMethod" in n]
    assert np.all(encoded[0, pay_cols] == 0)
    direct = model.named_steps["model"].predict_proba(encoded)[0, 1]
    assert score == pytest.approx(direct, abs=1e-9)


# --- Prediction -----------------------------------------------------------------
def test_prediction_output_structure():
    r = pr.predict_customer(HIGH)
    d = r.to_dict()
    for key in ["predicted_class", "model_score", "decision_threshold", "risk_band",
                "risk_bands", "model_name", "scikit_learn_version", "warnings", "score_note"]:
        assert key in d
    assert r.predicted_class in {"Yes", "No"}
    assert 0.0 <= r.model_score <= 1.0
    assert "NOT a calibrated" in r.score_note


def test_prediction_matches_day3_pipeline_and_threshold(model):
    for c in (HIGH, LOW):
        r = pr.predict_customer(c, model)
        direct = model.predict_proba(mt.prepare_new_records([c]))[0, 1]
        assert r.model_score == pytest.approx(direct, abs=1e-9)
        assert r.predicted_class == ("Yes" if direct >= 0.5 else "No")


def test_sample_customers_give_expected_direction():
    assert pr.predict_customer(HIGH).model_score > pr.predict_customer(LOW).model_score


# --- Risk bands -----------------------------------------------------------------
@pytest.mark.parametrize("score,band", [
    (0.0, "Low"), (0.3499, "Low"), (0.35, "Medium"), (0.5, "Medium"),
    (0.6499, "Medium"), (0.65, "High"), (1.0, "High"),
])
def test_default_risk_band_boundaries(score, band):
    assert pr.DEFAULT_RISK_BANDS.classify(score) == band


def test_custom_risk_bands():
    bands = pr.RiskBands(low_upper=0.2, high_lower=0.8)
    assert [bands.classify(s) for s in (0.19, 0.2, 0.79, 0.8)] == ["Low", "Medium", "Medium", "High"]


@pytest.mark.parametrize("low,high", [
    (0.6, 0.4), (0.5, 0.5), (0.0, 0.5), (0.3, 1.0), (-0.1, 0.5),
    (float("nan"), 0.6), (0.3, float("inf")), ("0.3", 0.6), (True, 0.6),
])
def test_invalid_risk_thresholds_rejected(low, high):
    with pytest.raises(ValueError):
        pr.RiskBands(low_upper=low, high_lower=high)


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), "0.5"])
def test_invalid_scores_rejected_by_classify(score):
    with pytest.raises(ValueError):
        pr.DEFAULT_RISK_BANDS.classify(score)


def test_risk_bands_separate_from_decision_threshold():
    r = pr.predict_customer(HIGH, risk_bands=pr.RiskBands(0.9, 0.95))
    assert r.decision_threshold == 0.5
    assert r.predicted_class == "Yes" and r.risk_band == "Low"


# --- Reference profile ------------------------------------------------------------
def test_reference_profile_is_valid_and_from_training_split():
    ref = pr.reference_profile()
    assert list(ref) == pr.MODEL_FEATURES
    pr.validate_customer(ref)                     # a valid, consistent customer
    df = mt.load_model_data()
    X, y = mt.split_features_target(df)
    X_train, X_test, _, _ = mt.make_train_test_split(X, y)
    assert pr.reference_profile_rows() == len(X_train) == 5634
    for f in mt.NUMERIC_FEATURES:
        assert ref[f] == pytest.approx(float(X_train[f].median()))
    for f in mt.CATEGORICAL_FEATURES:
        counts = X_train[f].astype(object).value_counts()
        assert counts[ref[f]] == counts.max()


# --- Explanation ---------------------------------------------------------------
def test_explanation_is_reproducible():
    a, b = pr.explain_customer(HIGH), pr.explain_customer(HIGH)
    pd.testing.assert_frame_equal(a, b)


def test_explanation_ranking_and_structure():
    e = pr.explain_customer(LOW)
    assert len(e) == 19 and set(e["feature"]) == set(pr.MODEL_FEATURES)
    assert list(e["rank"]) == list(range(1, 20))
    assert e["abs_change"].is_monotonic_decreasing


def test_explanation_changes_are_real_rescored_differences(model):
    e = pr.explain_customer(LOW, model)
    ref = pr.reference_profile()
    original = pr.predict_customer(LOW, model).model_score
    top = e.iloc[0]
    modified = {**LOW, top["feature"]: ref[top["feature"]]}
    expected = pr.predict_customer(modified, model).model_score - original
    assert top["score_change"] == pytest.approx(expected, abs=1e-6)


def test_explanation_direction_labels():
    e = pr.explain_customer(LOW).set_index("feature")
    # Two-year contract vs month-to-month reference: the customer's value lowers the score
    assert e.loc["Contract", "score_change"] > 0
    assert e.loc["Contract", "direction"].startswith("customer's value lowers")
    eh = pr.explain_customer(HIGH).set_index("feature")
    assert eh.loc["tenure", "score_change"] < 0
    assert eh.loc["tenure", "direction"].startswith("customer's value raises")


def test_features_equal_to_reference_have_zero_change():
    e = pr.explain_customer(HIGH)
    same = e[e["direction"].str.startswith("same")]
    assert not same.empty and (same["score_change"] == 0).all()
    for _, row in same.iterrows():
        assert row["customer_value"] == row["reference_value"]


def test_inconsistent_replacements_are_flagged():
    e = pr.explain_customer(NO_INTERNET_CUSTOMER).set_index("feature")
    assert not e.loc["InternetService", "consistent_profile"]   # Fiber with no add-ons
    assert not e.loc["OnlineSecurity", "consistent_profile"]    # 'No' while no internet


def test_explanation_rejects_invalid_customer():
    with pytest.raises(pr.CustomerValidationError):
        pr.explain_customer({**HIGH, "tenure": float("nan")})


# --- Retention suggestions --------------------------------------------------------
def test_recommendations_match_customer_values():
    rules = {r["rule"] for r in pr.recommend_retention(HIGH)}
    assert rules == {"contract", "tenure", "security", "support", "payment", "fiber"}


def test_no_recommendation_for_things_customer_already_has():
    assert pr.recommend_retention(LOW) == []
    rules = {r["rule"] for r in pr.recommend_retention({**HIGH, "OnlineSecurity": "Yes",
                                                        "TechSupport": "Yes"})}
    assert "security" not in rules and "support" not in rules


def test_no_internet_customer_gets_no_internet_addon_suggestions():
    rules = {r["rule"] for r in pr.recommend_retention({**NO_INTERNET_CUSTOMER,
                                                        "Contract": "Month-to-month"})}
    assert rules == {"contract"}


def test_recommendations_linked_to_explanation_and_safe_wording():
    e = pr.explain_customer(HIGH)
    recs = pr.recommend_retention(HIGH, e)
    assert recs[0]["rule"] == "tenure" and recs[0]["sensitivity_result"] == "raises score vs reference"
    text = " ".join(r["suggestion"] for r in recs).lower()
    for word in ["guarantee", "discount", "%", "$", "free"]:
        assert word not in text


# --- Demo, CLI and protection -----------------------------------------------------
def test_cli_rejects_invalid_json_customer(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({**HIGH, "tenure": -2}), encoding="utf-8")
    assert day5_predict.main(["--customer", str(path)]) == 1
    assert "tenure" in capsys.readouterr().err


def test_cli_predicts_valid_json_customer(tmp_path, capsys):
    path = tmp_path / "ok.json"
    path.write_text(json.dumps(LOW), encoding="utf-8")
    assert day5_predict.main(["--customer", str(path)]) == 0
    assert "Predicted class" in capsys.readouterr().out


def test_demo_runs_from_root_and_protected_files_unchanged():
    before = {f: _sha(PROJECT_ROOT / f) for f in PROTECTED_FILES if (PROJECT_ROOT / f).is_file()}
    completed = subprocess.run([sys.executable, "day5_predict.py"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr
    assert "Day 5 prediction demonstration completed successfully." in completed.stdout
    assert "INVALID INPUT EXAMPLE" in completed.stdout
    assert pr.PREDICTION_REPORT_PATH.is_file() and pr.REFERENCE_PROFILE_PATH.is_file()
    report = pr.PREDICTION_REPORT_PATH.read_text(encoding="utf-8")
    assert "not SHAP" in report and "not statistically validated" in report
    assert {f: _sha(PROJECT_ROOT / f) for f in before} == before
    assert _sha(pp.RAW_DATA_PATH) == RAW_SHA256
