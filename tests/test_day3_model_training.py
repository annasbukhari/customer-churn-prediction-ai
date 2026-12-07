"""
Tests for Day 3 (model training, evaluation, comparison, saving).

Run from the project root:
    python -m pytest -v

The full training pipeline runs once per test session (module fixture) and
writes its outputs to a temporary folder, so these tests do not overwrite the
project's own models/, outputs/ or reports/ files. One test runs the real
script from the project root and checks that earlier days' files are unchanged.

The two customer records in `_new_customers()` are hand-made test inputs for
the prediction API. They are not dataset records.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import day3_train  # noqa: E402
from src import model_training as mt  # noqa: E402
from src import preprocessing as pp  # noqa: E402

RAW_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

requires_cleaned = pytest.mark.skipif(
    not pp.PROCESSED_DATA_PATH.is_file(),
    reason="Cleaned dataset missing - run python day2_preprocessing.py first",
)

# Files from Day 1 and Day 2 that a Day 3 run must not change
EARLIER_FILES = [
    "day1_eda.py", "day2_preprocessing.py", "src/preprocessing.py", "src/__init__.py",
    "tests/test_day1_eda.py", "tests/test_day2_preprocessing.py",
    "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv", "dataset/processed/telco_churn_cleaned.csv",
    "reports/day1_eda_report.txt", "reports/day2_cleaning_report.txt",
    "reports/01_churn_distribution.png", "reports/06_churn_by_internet_service.png",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _new_customers() -> list[dict]:
    """Two hand-made customer records shaped like the cleaned data."""
    base = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "tenure": 60, "MonthlyCharges": 55.0, "TotalCharges": 3300.0,
    }
    risky = {**base, "SeniorCitizen": 1, "Partner": "No", "InternetService": "Fiber optic",
             "OnlineSecurity": "No", "TechSupport": "No", "Contract": "Month-to-month",
             "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
             "tenure": 2, "MonthlyCharges": 95.0, "TotalCharges": 190.0}
    return [base, risky]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the complete Day 3 pipeline once, writing into a temporary folder."""
    out = tmp_path_factory.mktemp("day3")
    return day3_train.run_training(
        outputs_dir=out / "outputs", model_path=out / "models" / "best_model.joblib",
        metadata_path=out / "models" / "best_model_metadata.json",
        report_path=out / "reports" / "day3_model_comparison.txt",
        csv_path=out / "outputs" / "day3_model_comparison.csv", verbose=False,
    ) | {"tmp": out}


@pytest.fixture(scope="module")
def data():
    df = mt.load_model_data()
    X, y = mt.split_features_target(df)
    return df, X, y


# 1-2. Data -----------------------------------------------------------------
@requires_cleaned
def test_dataset_loads_successfully(data):
    df, _, _ = data
    assert df.shape == (7043, 21)


@requires_cleaned
def test_target_column_exists_and_is_binary(data):
    df, _, y = data
    assert "Churn" in df.columns
    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == int((df["Churn"].astype(str) == "Yes").sum())


def test_encode_target_rejects_unexpected_labels():
    with pytest.raises(ValueError, match="Unexpected Churn labels"):
        mt.encode_target(pd.Series(["Yes", "No", "Maybe"]))


# 3. customerID excluded -----------------------------------------------------
@requires_cleaned
def test_customer_id_excluded_from_features(data, run):
    _, X, _ = data
    assert "customerID" not in X.columns and "Churn" not in X.columns
    assert X.shape[1] == 19
    for tm in run["trained"].values():
        assert "customerID" not in list(tm.pipeline.feature_names_in_)


@requires_cleaned
def test_customer_id_value_does_not_change_predictions(run):
    model = mt.load_model(run["model_path"])
    a = mt.predict_new(model, [{**r, "customerID": "AAAA"} for r in _new_customers()])
    b = mt.predict_new(model, [{**r, "customerID": "ZZZZ"} for r in _new_customers()])
    pd.testing.assert_frame_equal(a, b)


# 4. Stratified split ---------------------------------------------------------
@requires_cleaned
def test_split_is_80_20_stratified_and_reproducible(data):
    _, X, y = data
    X_tr, X_te, y_tr, y_te = mt.make_train_test_split(X, y)
    assert (len(X_tr), len(X_te)) == (5634, 1409)
    assert abs(y_tr.mean() - y.mean()) < 0.005 and abs(y_te.mean() - y.mean()) < 0.005
    assert set(X_tr.index).isdisjoint(X_te.index)
    X_tr2, X_te2, _, _ = mt.make_train_test_split(X, y)
    assert list(X_te.index) == list(X_te2.index)


# 5. Training -----------------------------------------------------------------
@requires_cleaned
def test_all_three_models_train(run):
    assert set(run["trained"]) == {"Logistic Regression", "Decision Tree", "Random Forest"}
    for tm in run["trained"].values():
        assert isinstance(tm.pipeline, Pipeline)
        check_is_fitted(tm.pipeline)


@requires_cleaned
def test_preprocessing_fitted_on_training_rows_only(run):
    scaler = run["trained"]["Logistic Regression"].pipeline.named_steps["preprocess"] \
        .named_transformers_["num"].named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(run["X_train"]) == 5634


@requires_cleaned
def test_all_models_use_balanced_class_weight(run):
    for tm in run["trained"].values():
        assert tm.pipeline.named_steps["model"].class_weight == "balanced"


def test_model_selection_uses_cv_scores_only():
    def tm(name, f1, auc):
        return mt.TrainedModel(name, None, {}, f1, 0.0, auc, 0.0, 0.0)
    clear = {"Logistic Regression": tm("Logistic Regression", 0.60, 0.90),
             "Decision Tree": tm("Decision Tree", 0.58, 0.80),
             "Random Forest": tm("Random Forest", 0.63, 0.84)}
    assert mt.select_best_model(clear) == "Random Forest"
    close = {"Logistic Regression": tm("Logistic Regression", 0.628, 0.850),
             "Random Forest": tm("Random Forest", 0.630, 0.840)}
    assert mt.select_best_model(close) == "Logistic Regression"   # within 0.005 F1 -> higher AUC


# 6-7. Predictions ------------------------------------------------------------
@requires_cleaned
def test_predictions_contain_valid_labels(run):
    for ev in run["evaluations"].values():
        assert set(np.unique(ev.y_pred)) <= {0, 1}
        assert len(ev.y_pred) == 1409


@requires_cleaned
def test_predicted_probabilities_are_valid(run):
    for tm in run["trained"].values():
        proba = tm.pipeline.predict_proba(run["X_test"])
        assert proba.shape == (1409, 2)
        assert np.all((proba >= 0) & (proba <= 1))
        assert np.allclose(proba.sum(axis=1), 1.0)


# 8-10. Metrics ---------------------------------------------------------------
@requires_cleaned
def test_metrics_agree_with_confusion_matrix(run):
    for ev in run["evaluations"].values():
        tn, fp, fn, tp = ev.confusion.ravel()
        assert ev.accuracy == pytest.approx((tp + tn) / (tn + fp + fn + tp))
        assert ev.precision == pytest.approx(tp / (tp + fp))
        assert ev.recall == pytest.approx(tp / (tp + fn))
        assert ev.f1 == pytest.approx(2 * tp / (2 * tp + fp + fn))


@requires_cleaned
def test_roc_auc_is_calculated_and_better_than_random(run):
    for ev in run["evaluations"].values():
        assert np.isfinite(ev.roc_auc)
        assert 0.75 < ev.roc_auc <= 1.0


@requires_cleaned
def test_confusion_matrices_have_valid_dimensions(run):
    y_test = run["y_test"]
    for ev in run["evaluations"].values():
        assert ev.confusion.shape == (2, 2)
        assert ev.confusion.sum() == len(y_test)
        assert ev.confusion[1].sum() == int(y_test.sum())     # actual churners
        assert ev.confusion[0].sum() == int((y_test == 0).sum())


@requires_cleaned
def test_comparison_table_has_all_models_and_one_recommendation(run):
    t = run["table"]
    assert len(t) == 3 and int(t["recommended"].sum()) == 1
    assert t.loc[t["recommended"], "model"].item() == run["best_name"]


# 11-12. Saved model --------------------------------------------------------
@requires_cleaned
def test_saved_model_loads(run):
    model = mt.load_model(run["model_path"])
    assert isinstance(model, Pipeline)
    assert "preprocess" in model.named_steps        # preprocessing travels with the model
    assert (run["tmp"] / "models" / "best_model_metadata.json").is_file()


@requires_cleaned
def test_loaded_model_predicts_on_new_records(run):
    model = mt.load_model(run["model_path"])
    result = mt.predict_new(model, _new_customers())
    assert len(result) == 2
    assert set(result["churn_prediction"]) <= {"Yes", "No"}
    assert result["churn_probability"].between(0, 1).all()
    # the long-tenure two-year customer should look less risky than the new month-to-month one
    assert result["churn_probability"].iloc[0] < result["churn_probability"].iloc[1]


@requires_cleaned
def test_unseen_category_is_handled_safely(run):
    model = mt.load_model(run["model_path"])
    record = {**_new_customers()[1], "Contract": "Quarterly"}  # never seen in training
    result = mt.predict_new(model, [record])
    assert result["churn_probability"].between(0, 1).all()


# 13. No missing values -----------------------------------------------------
@requires_cleaned
def test_pipeline_introduces_no_missing_values(run):
    for tm in run["trained"].values():
        transformed = tm.pipeline.named_steps["preprocess"].transform(run["X_test"])
        assert not np.isnan(np.asarray(transformed, dtype=float)).any()


@requires_cleaned
def test_missing_numeric_input_is_imputed_not_crashing(run):
    model = mt.load_model(run["model_path"])
    record = {**_new_customers()[0], "TotalCharges": np.nan}
    result = mt.predict_new(model, [record])
    assert result["churn_probability"].notna().all()


# Outputs ---------------------------------------------------------------------
@requires_cleaned
def test_output_files_generated(run):
    out = run["tmp"]
    expected = [
        "outputs/day3_model_comparison.csv", "outputs/roc_curve_comparison.png",
        "outputs/model_comparison.png", "outputs/confusion_matrix_logistic_regression.png",
        "outputs/confusion_matrix_decision_tree.png", "outputs/confusion_matrix_random_forest.png",
        "reports/day3_model_comparison.txt", "models/best_model.joblib",
    ]
    for rel in expected:
        assert (out / rel).is_file() and (out / rel).stat().st_size > 0, rel
    report = (out / "reports/day3_model_comparison.txt").read_text(encoding="utf-8")
    assert "DATA LEAKAGE PREVENTION" in report and "RECOMMENDED MODEL" in report


# 14. Raw data integrity + earlier days ---------------------------------------
@requires_cleaned
def test_raw_csv_unchanged(run):
    assert run["raw_hash_before"] == run["raw_hash_after"] == RAW_SHA256
    assert _sha(pp.RAW_DATA_PATH) == RAW_SHA256


@requires_cleaned
def test_script_runs_from_root_and_keeps_earlier_days_unchanged():
    before = {f: _sha(PROJECT_ROOT / f) for f in EARLIER_FILES if (PROJECT_ROOT / f).is_file()}
    completed = subprocess.run([sys.executable, "day3_train.py"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, completed.stderr
    assert "Day 3 model training completed successfully." in completed.stdout
    assert mt.BEST_MODEL_PATH.is_file() and mt.REPORT_PATH.is_file()
    assert {f: _sha(PROJECT_ROOT / f) for f in before} == before
