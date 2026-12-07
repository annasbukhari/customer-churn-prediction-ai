"""
Customer Churn Prediction AI - Day 6
Interactive Streamlit dashboard (read-only).

Run from the project root (with the .venv active):
    streamlit run day6_dashboard.py

Pages:
    1. Business Overview          - historical churn (facts) and predicted risk (model, test split)
    2. Customer Prediction        - validated form, predicted class, model score
    3. Risk Assessment            - Low / Medium / High bands (separate from the 0.50 threshold)
    4. Explainability             - Day 4 global importance + Day 5 individual sensitivity
    5. Retention Recommendations  - Day 5 rule-based suggestions
    6. Model Performance          - saved Day 3 metrics and charts

Safety:
    - The model is used only after its SHA-256 matches the approved fingerprint and
      the datasets pass verification. If anything fails, predictions are disabled.
      No alternative model is ever loaded.
    - Nothing is trained, saved or overwritten. All logic is the approved Day 2-5 code.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from day5_predict import SAMPLE_CUSTOMERS  # noqa: E402  (import only; runs nothing)
from src import day6_dashboard_data as data  # noqa: E402

APP_TITLE = "Customer Churn Prediction AI"
CUSTOM_SOURCE = "Custom input"

FIELD_HELP = {
    "tenure": "Months with the company (whole number, 0 or more).",
    "MonthlyCharges": "Current monthly charge (must be above 0).",
    "TotalCharges": "Total charged so far (0 or more).",
    "SeniorCitizen": "1 = senior citizen, 0 = not.",
}

FORM_GROUPS = [
    ("Account", ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "PaperlessBilling",
                 "PaymentMethod"]),
    ("Customer", ["gender", "SeniorCitizen", "Partner", "Dependents"]),
    ("Phone", ["PhoneService", "MultipleLines"]),
    ("Internet", ["InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]),
]

DEFAULT_SAMPLE = next(iter(SAMPLE_CUSTOMERS))


# ---------------------------------------------------------------------------
# Session state helpers (form values survive page switches)
# ---------------------------------------------------------------------------
def _widget_key(feature: str) -> str:
    return f"w_{feature}"


def _init_state() -> None:
    if "form_values" not in st.session_state:
        st.session_state["form_values"] = dict(SAMPLE_CUSTOMERS[DEFAULT_SAMPLE])
        st.session_state["form_source"] = DEFAULT_SAMPLE
    st.session_state.setdefault("analysis", None)
    st.session_state.setdefault("analysis_source", None)


def _load_sample(name: str) -> None:
    """Button callback: copy a documented Day 5 sample into the form."""
    st.session_state["form_values"] = dict(SAMPLE_CUSTOMERS[name])
    st.session_state["form_source"] = name
    for feature, value in SAMPLE_CUSTOMERS[name].items():
        st.session_state[_widget_key(feature)] = value


def _verified_model():
    """The approved model, or None (with an error shown) if verification fails."""
    try:
        return data.get_verified_model()
    except data.IntegrityError as exc:
        st.error(f"Predictions are disabled. {exc}")
        return None


def _integrity_banner() -> data.IntegrityReport:
    report = data.current_integrity()
    if report.ok:
        st.sidebar.success("Integrity verified: approved model and dataset.")
    else:
        st.sidebar.error("Integrity check FAILED. Predictions are disabled.")
        for check in report.failures:
            st.sidebar.write(f"- {check.name}: {check.detail}")
    with st.sidebar.expander("Integrity details"):
        st.dataframe(report.table()[["check", "status", "detail"]], hide_index=True)
        st.caption(f"Approved model SHA-256: {data.EXPECTED_MODEL_SHA256}")
        st.caption(f"Approved dataset SHA-256: {data.EXPECTED_DATASET_SHA256}")
    return report


def _show_score_block(prediction) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted class (churn)", prediction.predicted_class)
    c2.metric("Model score", f"{prediction.model_score:.4f}")
    c3.metric("Risk band", prediction.risk_band)
    st.caption(f"Decision threshold: {prediction.decision_threshold:.2f} "
               f"(score >= threshold means 'Yes'). Model: {prediction.model_name}.")
    st.info(data.SCORE_NOTE)


def _current_analysis():
    analysis = st.session_state.get("analysis")
    if analysis is None or not analysis.ok:
        st.info("No prediction yet. Go to **Customer Prediction**, enter a customer "
                "(or load a sample) and press **Predict**.")
        return None
    source = st.session_state.get("analysis_source") or CUSTOM_SOURCE
    st.caption(f"Customer: {source}")
    if data.build_customer(st.session_state["form_values"]) != analysis.customer:
        st.warning("The form has changed since this prediction. Press **Predict** again "
                   "to update the results.")
    return analysis


# ---------------------------------------------------------------------------
# Page 1: Business Overview
# ---------------------------------------------------------------------------
def page_overview() -> None:
    st.title("Business Overview")
    report = data.current_integrity()
    dataset_ok = all(c.ok for c in report.checks if c.name != "Approved model")

    st.subheader("Historical churn (actual data)")
    st.caption(data.HISTORICAL_LABEL)
    if not dataset_ok:
        st.error("The dataset failed verification, so historical statistics are not shown.")
    else:
        ov = data.load_overview()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total customers", f"{ov['total_customers']:,}")
        c2.metric("Actual churn rate", f"{ov['churn_rate']:.1%}")
        c3.metric("Customers who churned", f"{ov['churned']:,}")
        st.bar_chart(ov["distribution"], x="Churn (actual)", y="customers")
        st.dataframe(ov["distribution"], hide_index=True)

    st.divider()
    st.subheader("Predicted risk distribution (model predictions)")
    st.caption(data.PREDICTED_LABEL)
    model = _verified_model()
    if model is None:
        return
    scored = data.score_test_split(model)
    dist = data.risk_distribution(scored)
    c1, c2, c3 = st.columns(3)
    for col, row in zip((c1, c2, c3), dist.itertuples()):
        col.metric(f"{row.risk_band} risk", f"{row.customers:,}", f"{row.share:.1%} of test split",
                   delta_color="off")
    st.bar_chart(dist, x="risk_band", y="customers", sort=False)
    predicted_yes = int((scored["predicted_class"] == "Yes").sum())
    st.write(f"At the 0.50 threshold the model predicts **{predicted_yes:,}** of "
             f"{len(scored):,} test customers as 'Yes' (churn). This is a model output, not "
             f"the actual churn count.")
    st.caption(data.THRESHOLD_NOTE)


# ---------------------------------------------------------------------------
# Page 2: Customer Prediction
# ---------------------------------------------------------------------------
def _render_form(options: dict) -> dict:
    values = st.session_state["form_values"]
    for group, features in FORM_GROUPS:
        st.markdown(f"**{group}**")
        cols = st.columns(3)
        for i, feature in enumerate(features):
            key = _widget_key(feature)
            col = cols[i % 3]
            if key not in st.session_state:
                st.session_state[key] = values.get(feature)
            if feature in data.NUMERIC_FEATURES:
                # No min/max bounds: Streamlit would silently clamp values.
                # The Day 5 validator reports any invalid number instead.
                if feature == "tenure":
                    if not isinstance(st.session_state[key], int):
                        st.session_state[key] = int(st.session_state[key] or 0)
                    values[feature] = col.number_input(feature, step=1, key=key,
                                                       help=FIELD_HELP[feature])
                else:
                    st.session_state[key] = float(st.session_state[key] or 0.0)
                    values[feature] = col.number_input(feature, step=1.0, format="%.2f",
                                                       key=key, help=FIELD_HELP[feature])
            else:
                opts = data.dependent_options(feature, options[feature], values)
                if st.session_state[key] not in opts:
                    st.session_state[key] = opts[0]
                values[feature] = col.selectbox(feature, opts, key=key,
                                                help=FIELD_HELP.get(feature))
    return values


def page_prediction() -> None:
    st.title("Individual Customer Prediction")
    model = _verified_model()
    if model is None:
        return
    options = data.form_options(model)

    st.write("Load a documented Day 5 sample or enter your own values, then press **Predict**.")
    c1, c2 = st.columns(2)
    names = list(SAMPLE_CUSTOMERS)
    c1.button(f"Load {names[0].split(' - ')[0]}", on_click=_load_sample, args=(names[0],),
              key="load_sample_a", help=names[0])
    c2.button(f"Load {names[1].split(' - ')[0]}", on_click=_load_sample, args=(names[1],),
              key="load_sample_b", help=names[1])

    values = _render_form(options)
    customer = data.build_customer(values)
    form_source = st.session_state.get("form_source")
    if form_source in SAMPLE_CUSTOMERS and customer != SAMPLE_CUSTOMERS[form_source]:
        st.session_state["form_source"] = CUSTOM_SOURCE
        form_source = CUSTOM_SOURCE
    st.caption(f"Form contents: {form_source or CUSTOM_SOURCE}")

    if st.button("Predict", type="primary", key="predict"):
        st.session_state["analysis"] = data.run_customer_analysis(customer, model)
        st.session_state["analysis_source"] = form_source or CUSTOM_SOURCE

    analysis = st.session_state.get("analysis")
    if analysis is None:
        return
    if not analysis.ok:
        st.error("The customer record is invalid. Nothing was predicted.")
        for message in analysis.errors:
            st.write(f"- {message}")
        return
    st.subheader(f"Result: {st.session_state.get('analysis_source')}")
    if customer != analysis.customer:
        st.warning("The form has changed since this prediction. Press **Predict** again.")
    for message in analysis.prediction.warnings:
        st.warning(message)
    _show_score_block(analysis.prediction)
    st.caption("See Risk Assessment, Explainability and Retention Recommendations for more.")


# ---------------------------------------------------------------------------
# Page 3: Risk Assessment
# ---------------------------------------------------------------------------
def page_risk() -> None:
    st.title("Risk Assessment")
    bands = data.DEFAULT_RISK_BANDS
    st.dataframe(pd.DataFrame({
        "risk_band": ["Low", "Medium", "High"],
        "model score range": [f"score < {bands.low_upper:.2f}",
                              f"{bands.low_upper:.2f} <= score < {bands.high_lower:.2f}",
                              f"score >= {bands.high_lower:.2f}"],
    }), hide_index=True)
    st.info(data.THRESHOLD_NOTE)

    model = _verified_model()
    if model is None:
        return
    st.subheader("How the bands behaved on the test split (model predictions vs actual)")
    summary = data.band_summary(data.score_test_split(model))
    st.dataframe(summary.style.format({"min_score": "{:.4f}", "max_score": "{:.4f}",
                                       "actual_churn_rate": "{:.1%}"}), hide_index=True)
    st.caption("actual_churn_rate = share of test customers in the band who actually churned. "
               "It describes this test split only; it is not a probability for a new customer.")

    st.subheader("This customer")
    analysis = _current_analysis()
    if analysis is None:
        return
    p = analysis.prediction
    _show_score_block(p)
    st.progress(min(max(p.model_score, 0.0), 1.0),
                text=f"Score {p.model_score:.4f} -> {p.risk_band} band; "
                     f"class '{p.predicted_class}' at threshold {p.decision_threshold:.2f}")


# ---------------------------------------------------------------------------
# Page 4: Explainability
# ---------------------------------------------------------------------------
def page_explainability() -> None:
    st.title("Explainability")
    st.subheader("Global: what the model relies on overall (Day 4)")
    st.caption(data.GLOBAL_IMPORTANCE_NOTE)
    importance = data.load_day4_importance()
    if data.IMPORTANCE_CHART_PATH.is_file():
        st.image(str(data.IMPORTANCE_CHART_PATH))
    st.dataframe(importance, hide_index=True)
    with st.expander("Day 4 segment analysis (historical churn rates and test-split scores)"):
        st.dataframe(data.load_day4_segments(), hide_index=True)
        st.caption("churn_rate columns are actual history; mean_predicted_prob_test is the "
                   "average model score on the test split (not calibrated).")

    st.divider()
    st.subheader("Individual: sensitivity for this customer (Day 5)")
    st.caption(data.EXPLANATION_NOTE)
    model = _verified_model()
    if model is None:
        return
    analysis = _current_analysis()
    if analysis is None:
        return
    ref_score = data.reference_score(model)
    st.write(f"Reference profile: median / most common value of the {data.reference_profile_rows():,} "
             f"training customers. **The reference itself scores {ref_score:.4f} (High risk)**, "
             f"so every change below is relative to that high-risk reference.")
    table = analysis.explanation.copy()
    # Mixed numbers and text in one column: show as text so Streamlit need not convert it
    for col in ("customer_value", "reference_value"):
        table[col] = table[col].astype(str)
    st.dataframe(table[["rank", "feature", "customer_value", "reference_value", "score_change",
                        "direction", "consistent_profile"]], hide_index=True)
    st.caption("score_change = score with the reference value - this customer's score. Negative "
               "means the customer's own value pushes the score up. consistent_profile=False marks "
               "a swap that creates a service combination never seen in the data.")


# ---------------------------------------------------------------------------
# Page 5: Retention Recommendations
# ---------------------------------------------------------------------------
def page_recommendations() -> None:
    st.title("Retention Recommendations")
    st.info(data.RECOMMENDATION_NOTE)
    model = _verified_model()
    if model is None:
        return
    analysis = _current_analysis()
    if analysis is None:
        return
    p = analysis.prediction
    st.write(f"Prediction: class **{p.predicted_class}**, score **{p.model_score:.4f}**, "
             f"risk band **{p.risk_band}**.")
    if not analysis.recommendations:
        st.success("No retention rule matches this customer's values.")
        return
    for i, rec in enumerate(analysis.recommendations, start=1):
        st.markdown(f"**{i}. {rec['suggestion']}**")
        st.caption(f"Rule: {rec['rule']} | {rec['feature']} = {rec['customer_value']} | "
                   f"sensitivity: {rec['sensitivity_result']}")


# ---------------------------------------------------------------------------
# Page 6: Model Performance
# ---------------------------------------------------------------------------
def page_performance() -> None:
    st.title("Model Performance")
    st.caption(data.PERFORMANCE_NOTE)
    metrics = data.load_day3_metrics()
    best = data.recommended_model_row(metrics)
    meta = data.load_model_metadata()
    st.write(f"Approved model: **{best['model']}** (selected on cross-validated F1; "
             f"parameters {best['best_params']}). Trained on: {meta.get('trained_on', 'n/a')}.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test F1", f"{best['test_f1']:.4f}")
    c2.metric("Test ROC-AUC", f"{best['test_roc_auc']:.4f}")
    c3.metric("Test recall", f"{best['test_recall']:.4f}")
    c4.metric("Test precision", f"{best['test_precision']:.4f}")
    st.subheader("Confusion matrix (test split, threshold 0.50)")
    st.dataframe(pd.DataFrame(
        {"predicted No": [int(best["tn"]), int(best["fn"])],
         "predicted Yes": [int(best["fp"]), int(best["tp"])]},
        index=["actual No", "actual Yes"]))
    st.subheader("All Day 3 models")
    st.dataframe(metrics, hide_index=True)
    for title, path in (("Confusion matrix", data.CONFUSION_MATRIX_PNG),
                        ("ROC curves", data.ROC_CURVE_PNG),
                        ("Model comparison", data.MODEL_COMPARISON_PNG)):
        if path.is_file():
            with st.expander(title):
                st.image(str(path))
    st.subheader("Feature importance (Day 4)")
    st.dataframe(data.load_day4_importance().head(10), hide_index=True)
    st.caption(data.GLOBAL_IMPORTANCE_NOTE)


PAGES = {
    "overview": ("Business Overview", page_overview),
    "prediction": ("Customer Prediction", page_prediction),
    "risk": ("Risk Assessment", page_risk),
    "explainability": ("Explainability", page_explainability),
    "recommendations": ("Retention Recommendations", page_recommendations),
    "performance": ("Model Performance", page_performance),
}


def render_page(name: str) -> None:
    """Render one page with the shared sidebar (also used by the tests)."""
    _init_state()
    _integrity_banner()
    PAGES[name][1]()


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _init_state()
    st.sidebar.title(APP_TITLE)
    _integrity_banner()
    pages = [st.Page(fn, title=title, url_path=slug, default=(slug == "overview"))
             for slug, (title, fn) in PAGES.items()]
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
