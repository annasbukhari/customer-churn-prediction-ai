"""
Tests for Day 6 (Streamlit dashboard).

Run ONLY this file inside the real project (it is read-only):
    python -m pytest tests/test_day6_dashboard.py -v

Do NOT run the whole tests/ folder in the real project: the Day 1-5 test files
re-run their scripts and rewrite outputs (Day 3 re-trains the model). For the
full suite use:  python day6_isolated_regression.py

These tests read the approved model and data, never write inside the project,
and check at the end that no project file was added, changed or deleted.
"""

import hashlib
import shutil
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import day5_predict  # noqa: E402
import day6_isolated_regression as iso  # noqa: E402
from src import day6_dashboard_data as data  # noqa: E402
from src import model_training as mt  # noqa: E402
from src import prediction as pr  # noqa: E402
from src import preprocessing as pp  # noqa: E402

APPROVED_MODEL_SHA256 = "b9d330ca10d6c73f26f7e1fde3106312ac9bdd9dc31f711a89be6d4daed0f397"
APPROVED_DATASET_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DASHBOARD = PROJECT_ROOT / "day6_dashboard.py"
TIMEOUT = 180

SAMPLE_A, SAMPLE_B = list(day5_predict.SAMPLE_CUSTOMERS)
# Approved Day 5 outputs of predict_customer() for the documented samples
APPROVED_SAMPLES = {
    SAMPLE_A: ("Yes", 0.8725979236, "High"),
    SAMPLE_B: ("No", 0.0435636418, "Low"),
}

pytestmark = pytest.mark.skipif(
    not (mt.BEST_MODEL_PATH.is_file() and pp.PROCESSED_DATA_PATH.is_file()),
    reason="Approved model or cleaned dataset missing",
)


def _snapshot() -> dict:
    return iso.manifest(PROJECT_ROOT)


@pytest.fixture(scope="module")
def project_before():
    return _snapshot()


@pytest.fixture(scope="module")
def model():
    data.clear_caches()
    return data.get_verified_model()


@pytest.fixture(autouse=True)
def _fresh_caches():
    data.clear_caches()
    yield
    data.clear_caches()


def page_app(name: str) -> AppTest:
    script = (f"import sys\nsys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
              f"import day6_dashboard as app\napp.render_page({name!r})\n")
    return AppTest.from_string(script, default_timeout=TIMEOUT)


def metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


# ---------------------------------------------------------------------------
# Snapshot first (must run before anything else)
# ---------------------------------------------------------------------------
def test_snapshot_taken(project_before):
    assert "models/best_model.joblib" in project_before
    assert project_before["models/best_model.joblib"] == APPROVED_MODEL_SHA256


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------
def test_expected_fingerprints_are_the_approved_ones():
    assert data.EXPECTED_MODEL_SHA256 == APPROVED_MODEL_SHA256
    assert data.EXPECTED_DATASET_SHA256 == APPROVED_DATASET_SHA256


def test_real_project_passes_integrity():
    report = data.verify_integrity()
    assert report.ok, report.table().to_string()
    assert [c.name for c in report.checks] == ["Approved model", "Original dataset",
                                               "Cleaned dataset (Day 2)"]


def test_tampered_model_fails_and_is_never_loaded(tmp_path, monkeypatch):
    bad = tmp_path / "best_model.joblib"
    raw = mt.BEST_MODEL_PATH.read_bytes()
    bad.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    report = data.verify_integrity(model_path=bad)
    assert not report.ok and report.failures[0].name == "Approved model"
    calls = []
    monkeypatch.setattr(data.joblib, "load", lambda *a, **k: calls.append(a))
    with pytest.raises(data.IntegrityError):
        data.load_verified_model(bad)
    assert calls == []


def test_missing_model_fails(tmp_path):
    report = data.verify_integrity(model_path=tmp_path / "nope.joblib")
    assert not report.ok and report.checks[0].actual == "missing"
    with pytest.raises(data.IntegrityError):
        data.load_verified_model(tmp_path / "nope.joblib")


def test_tampered_dataset_fails_and_skips_cleaned_check(tmp_path):
    bad = tmp_path / "raw.csv"
    bad.write_bytes(pp.RAW_DATA_PATH.read_bytes() + b"\n")
    report = data.verify_integrity(raw_path=bad)
    assert not report.ok
    names = [c.name for c in report.failures]
    assert names == ["Original dataset", "Cleaned dataset (Day 2)"]
    assert report.checks[2].actual == "not checked"


def test_cleaned_check_detects_changed_values(tmp_path):
    df = pd.read_csv(pp.PROCESSED_DATA_PATH)
    df.loc[0, "MonthlyCharges"] = df.loc[0, "MonthlyCharges"] + 1
    bad = tmp_path / "cleaned.csv"
    df.to_csv(bad, index=False)
    report = data.verify_integrity(cleaned_path=bad)
    assert not report.ok and report.failures[0].name == "Cleaned dataset (Day 2)"


def test_cleaned_check_ignores_windows_line_endings(tmp_path):
    crlf = tmp_path / "cleaned.csv"
    crlf.write_bytes(pp.PROCESSED_DATA_PATH.read_bytes().replace(b"\r\n", b"\n")
                     .replace(b"\n", b"\r\n"))
    assert data.verify_integrity(cleaned_path=crlf).ok


def test_wrong_expected_hash_disables_model_with_no_fallback(monkeypatch):
    monkeypatch.setattr(data, "EXPECTED_MODEL_SHA256", "0" * 64)
    data.clear_caches()
    with pytest.raises(data.IntegrityError, match="Predictions are disabled"):
        data.get_verified_model()


def test_verified_model_is_the_approved_pipeline(model):
    assert list(model.feature_names_in_) == pr.MODEL_FEATURES
    assert type(model.named_steps["model"]).__name__ == "RandomForestClassifier"


# ---------------------------------------------------------------------------
# Overview and risk distribution
# ---------------------------------------------------------------------------
def test_overview_is_historical_fact():
    ov = data.load_overview()
    assert ov["total_customers"] == 7043
    assert ov["churned"] == 1869 and ov["stayed"] == 5174
    assert ov["churn_rate"] == pytest.approx(1869 / 7043)
    assert ov["distribution"]["customers"].sum() == 7043


def test_test_split_scores_reproduce_day3_confusion_matrix(model):
    scored = data.score_test_split(model)
    assert len(scored) == 1409
    best = data.recommended_model_row(data.load_day3_metrics())
    act, pred = scored["actual_churn"], scored["predicted_class"]
    assert int(((act == "No") & (pred == "No")).sum()) == best["tn"]
    assert int(((act == "No") & (pred == "Yes")).sum()) == best["fp"]
    assert int(((act == "Yes") & (pred == "No")).sum()) == best["fn"]
    assert int(((act == "Yes") & (pred == "Yes")).sum()) == best["tp"]


def test_risk_distribution_and_band_rules(model):
    scored = data.score_test_split(model)
    dist = data.risk_distribution(scored)
    assert list(dist["risk_band"]) == ["Low", "Medium", "High"]
    assert dist["customers"].sum() == 1409
    assert dist["share"].sum() == pytest.approx(1.0)
    assert (scored.loc[scored["risk_band"] == "High", "predicted_class"] == "Yes").all()
    assert (scored.loc[scored["risk_band"] == "Low", "predicted_class"] == "No").all()
    assert (scored.loc[scored["risk_band"] == "Low", "model_score"] < 0.35).all()
    assert (scored.loc[scored["risk_band"] == "High", "model_score"] >= 0.65).all()
    summary = data.band_summary(scored)
    assert summary["customers"].sum() == 1409


def test_risk_distribution_keeps_empty_bands():
    scored = pd.DataFrame({"risk_band": ["High", "High"], "model_score": [0.9, 0.8],
                           "actual_churn": ["Yes", "No"]})
    dist = data.risk_distribution(scored)
    assert list(dist["customers"]) == [0, 0, 2]


# ---------------------------------------------------------------------------
# Form helpers
# ---------------------------------------------------------------------------
def test_form_options_come_from_the_model(model):
    opts = data.form_options(model)
    assert set(opts) == set(mt.CATEGORICAL_FEATURES)
    assert opts["Contract"] == ["Month-to-month", "One year", "Two year"]
    assert opts["SeniorCitizen"] == [0, 1]


def test_dependent_options(model):
    opts = data.form_options(model)
    no_net = {"InternetService": "No"}
    fiber = {"InternetService": "Fiber optic"}
    for addon in pr.INTERNET_ADDONS:
        assert data.dependent_options(addon, opts[addon], no_net) == ["No internet service"]
        assert "No internet service" not in data.dependent_options(addon, opts[addon], fiber)
    assert data.dependent_options("MultipleLines", opts["MultipleLines"],
                                  {"PhoneService": "No"}) == ["No phone service"]
    assert data.dependent_options("MultipleLines", opts["MultipleLines"],
                                  {"PhoneService": "Yes"}) == ["No", "Yes"]
    assert data.dependent_options("Contract", opts["Contract"], fiber) == opts["Contract"]


def test_build_customer_does_not_change_values():
    values = {**day5_predict.SAMPLE_CUSTOMERS[SAMPLE_A], "tenure": -3, "extra": 1}
    customer = data.build_customer(values)
    assert "extra" not in customer and customer["tenure"] == -3
    assert list(customer) == pr.MODEL_FEATURES
    partial = data.build_customer({"tenure": 5})
    assert partial == {"tenure": 5}


# ---------------------------------------------------------------------------
# Customer analysis = approved Day 5 functions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", [SAMPLE_A, SAMPLE_B])
def test_samples_match_approved_day5_predictions_exactly(model, name):
    customer = day5_predict.SAMPLE_CUSTOMERS[name]
    result = data.run_customer_analysis(customer, model)
    assert result.ok
    day5 = pr.predict_customer(customer, pr.get_model())
    assert result.prediction.to_dict() == day5.to_dict()
    cls, score, band = APPROVED_SAMPLES[name]
    assert result.prediction.predicted_class == cls
    assert result.prediction.model_score == score
    assert result.prediction.risk_band == band
    pd.testing.assert_frame_equal(result.explanation, pr.explain_customer(customer, model))
    assert result.recommendations == pr.recommend_retention(customer, result.explanation, model)


def test_invalid_customer_is_rejected_with_day5_messages(model):
    result = data.run_customer_analysis(day5_predict.INVALID_CUSTOMER, model)
    assert not result.ok and result.prediction is None
    with pytest.raises(pr.CustomerValidationError) as exc:
        pr.validate_customer(day5_predict.INVALID_CUSTOMER, model)
    assert result.errors == exc.value.errors


def test_day3_metrics_are_the_saved_ones():
    best = data.recommended_model_row(data.load_day3_metrics())
    assert best["model"] == "Random Forest"
    assert best["test_f1"] == pytest.approx(0.6262)
    assert best["test_roc_auc"] == pytest.approx(0.8420)


def test_no_training_or_writing_code_in_day6_files():
    forbidden = ["train_models", "save_model", "run_training", "run_explainability", "run_demo",
                 "run_cleaning", "joblib.dump", ".to_csv(", ".write_text(", ".write_bytes(",
                 "savefig"]
    for path in (PROJECT_ROOT / "src" / "day6_dashboard_data.py", DASHBOARD):
        text = path.read_text(encoding="utf-8")
        for word in forbidden:
            assert word not in text, f"{word} found in {path.name}"
    helper = (PROJECT_ROOT / "src" / "day6_dashboard_data.py").read_text(encoding="utf-8")
    assert "import streamlit" not in helper


def test_streamlit_config_disables_usage_stats():
    config = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["browser"]["gatherUsageStats"] is False


# ---------------------------------------------------------------------------
# Dashboard pages (Streamlit AppTest, no browser)
# ---------------------------------------------------------------------------
def test_app_starts_on_business_overview():
    at = AppTest.from_file(str(DASHBOARD), default_timeout=TIMEOUT).run()
    assert not at.exception
    m = metrics(at)
    assert m["Total customers"] == "7,043"
    assert m["Actual churn rate"] == "26.5%"
    assert m["Low risk"] == "676" and m["Medium risk"] == "346" and m["High risk"] == "387"
    assert at.sidebar.success[0].value.startswith("Integrity verified")
    captions = " ".join(c.value for c in at.caption)
    assert "HISTORICAL DATA" in captions and "MODEL PREDICTIONS" in captions


@pytest.mark.parametrize("button,name", [("load_sample_a", SAMPLE_A), ("load_sample_b", SAMPLE_B)])
def test_prediction_page_samples_match_day5(button, name):
    at = page_app("prediction").run()
    at.button(key=button).click().run()
    at.button(key="predict").click().run()
    assert not at.exception
    cls, score, band = APPROVED_SAMPLES[name]
    m = metrics(at)
    assert m["Predicted class (churn)"] == cls
    assert m["Model score"] == f"{score:.4f}"
    assert m["Risk band"] == band
    analysis = at.session_state["analysis"]
    day5 = pr.predict_customer(day5_predict.SAMPLE_CUSTOMERS[name], pr.get_model())
    assert analysis.prediction.to_dict() == day5.to_dict()
    assert at.session_state["analysis_source"] == name
    assert any("NOT a calibrated" in i.value for i in at.info)


def test_prediction_page_rejects_invalid_input():
    at = page_app("prediction").run()
    at.number_input(key="w_tenure").set_value(-3).run()
    at.number_input(key="w_MonthlyCharges").set_value(0.0).run()
    at.button(key="predict").click().run()
    assert not at.exception
    assert at.error[0].value.startswith("The customer record is invalid")
    text = " ".join(md.value for md in at.markdown)
    assert "tenure must be a whole number" in text and "MonthlyCharges must be > 0" in text
    assert not metrics(at)


def test_prediction_page_dependent_fields():
    at = page_app("prediction").run()
    at.selectbox(key="w_InternetService").set_value("No").run()
    assert at.selectbox(key="w_OnlineSecurity").options == ["No internet service"]
    assert at.selectbox(key="w_OnlineSecurity").value == "No internet service"
    at.selectbox(key="w_PhoneService").set_value("No").run()
    assert at.selectbox(key="w_MultipleLines").value == "No phone service"
    at.button(key="predict").click().run()
    assert not at.exception and at.session_state["analysis"].ok


@pytest.mark.parametrize("name", ["risk", "explainability", "recommendations", "performance"])
def test_other_pages_render_without_prediction(name):
    at = page_app(name).run()
    assert not at.exception
    if name != "performance":
        assert any("No prediction yet" in i.value for i in at.info)


def test_pages_show_the_current_customer():
    at = page_app("prediction").run()
    at.button(key="predict").click().run()
    analysis = at.session_state["analysis"]
    for name in ["risk", "explainability", "recommendations"]:
        other = page_app(name)
        other.session_state["form_values"] = dict(day5_predict.SAMPLE_CUSTOMERS[SAMPLE_A])
        other.session_state["form_source"] = SAMPLE_A
        other.session_state["analysis"] = analysis
        other.session_state["analysis_source"] = SAMPLE_A
        other.run()
        assert not other.exception
        assert not any("No prediction yet" in i.value for i in other.info)
        if name == "risk":
            assert metrics(other)["Risk band"] == "High"
        if name == "explainability":
            assert len(other.dataframe) >= 3
            assert any("not SHAP" in c.value for c in other.caption)
        if name == "recommendations":
            text = " ".join(md.value for md in other.markdown)
            assert "Month-to-month contract" in text


def test_performance_page_shows_saved_day3_metrics():
    at = page_app("performance").run()
    m = metrics(at)
    assert m["Test F1"] == "0.6262" and m["Test ROC-AUC"] == "0.8420"


def test_integrity_failure_disables_predictions(monkeypatch):
    monkeypatch.setattr(data, "EXPECTED_MODEL_SHA256", "0" * 64)
    data.clear_caches()
    at = AppTest.from_file(str(DASHBOARD), default_timeout=TIMEOUT).run()
    assert not at.exception
    assert any("Predictions are disabled" in e.value for e in at.error)
    assert at.sidebar.error[0].value.startswith("Integrity check FAILED")
    assert "Low risk" not in metrics(at)
    pred = page_app("prediction").run()
    assert not pred.exception
    assert len(pred.button) == 0 and len(pred.number_input) == 0
    assert any("Predictions are disabled" in e.value for e in pred.error)


# ---------------------------------------------------------------------------
# Isolated regression helper (logic only; the full run is not started here)
# ---------------------------------------------------------------------------
def test_isolated_regression_runs_day6_first_and_refuses_inside_project():
    assert iso.TEST_ORDER[0] == "tests/test_day6_dashboard.py"
    assert iso.APPROVED_MODEL_SHA256 == APPROVED_MODEL_SHA256
    assert iso.is_inside(PROJECT_ROOT / "outputs", PROJECT_ROOT)
    assert iso.run(PROJECT_ROOT / "regression_results") == 1
    assert not (PROJECT_ROOT / "regression_results").exists()


def test_isolated_regression_compare_and_copy(tmp_path):
    assert iso.compare({"a": "1", "b": "2"}, {"a": "1", "b": "3", "c": "4"}) == \
        ["changed: b", "added: c"]
    src = tmp_path / "proj"
    (src / "__pycache__").mkdir(parents=True)
    (src / "__pycache__" / "x.pyc").write_bytes(b"x")
    (src / "keep.txt").write_text("hi", encoding="utf-8")
    dst = tmp_path / "copy"
    iso.copy_project(src, dst)
    assert (dst / "keep.txt").is_file() and not (dst / "__pycache__").exists()
    assert iso.manifest(src) == iso.manifest(dst)


# ---------------------------------------------------------------------------
# Last: nothing in the project changed while these tests ran
# ---------------------------------------------------------------------------
def test_zz_project_files_unchanged(project_before):
    after = _snapshot()
    assert iso.compare(project_before, after) == []
    assert hashlib.sha256(mt.BEST_MODEL_PATH.read_bytes()).hexdigest() == APPROVED_MODEL_SHA256
    assert hashlib.sha256(pp.RAW_DATA_PATH.read_bytes()).hexdigest() == APPROVED_DATASET_SHA256
