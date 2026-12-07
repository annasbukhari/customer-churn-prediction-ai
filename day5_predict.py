"""
Customer Churn Prediction AI - Day 5
Standalone churn prediction with individual explanations (command line)

Usage (from the project root):
    python day5_predict.py                         # demonstration with documented sample customers
    python day5_predict.py --customer my.json      # predict one customer stored in a JSON file

The demonstration:
    1. Loads the approved Day 3 model (models/best_model.joblib), read-only.
    2. Validates and predicts two documented sample customers.
    3. Shows the predicted class, model score, risk band, a one-feature-at-a-time
       sensitivity explanation and rule-based retention suggestions.
    4. Shows how an invalid customer record is rejected.
    5. Writes outputs/day5_reference_profile.json and reports/day5_prediction_report.md.

Nothing is retrained and no Day 1-4 file is changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import sklearn

from src.model_training import BEST_MODEL_PATH
from src.prediction import (
    DEFAULT_RISK_BANDS,
    MODEL_FEATURES,
    PREDICTION_REPORT_PATH,
    RECOMMENDATION_NOTE,
    REFERENCE_PROFILE_PATH,
    SCORE_NOTE,
    CustomerValidationError,
    explain_customer,
    get_model,
    known_categories,
    predict_customer,
    recommend_retention,
    reference_profile,
    reference_profile_rows,
    reference_score,
)
from src.preprocessing import RAW_DATA_PATH, file_sha256

# ---------------------------------------------------------------------------
# Documented sample customers. These are HAND-MADE examples written for this
# demonstration; they are not records from the dataset.
# ---------------------------------------------------------------------------
SAMPLE_CUSTOMERS = {
    "Sample A - new month-to-month fiber customer": {
        "tenure": 3, "MonthlyCharges": 89.5, "TotalCharges": 268.5,
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    },
    "Sample B - long-tenure two-year DSL customer": {
        "tenure": 58, "MonthlyCharges": 64.0, "TotalCharges": 3712.0,
        "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
    },
}

# Deliberately invalid record, used to show graceful rejection
INVALID_CUSTOMER = {
    **SAMPLE_CUSTOMERS["Sample A - new month-to-month fiber customer"],
    "customerID": "1234-ABCDE",
    "tenure": -3,
    "MonthlyCharges": "abc",
    "TotalCharges": float("nan"),
    "Contract": "",
}

TOP_N = 5


def print_section(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def analyse(customer: dict, model) -> dict:
    """Prediction + explanation + recommendations for one valid customer."""
    prediction = predict_customer(customer, model)
    explanation = explain_customer(customer, model)
    recommendations = recommend_retention(customer, explanation, model)
    return {"prediction": prediction, "explanation": explanation, "recommendations": recommendations}


def print_analysis(name: str, result: dict) -> None:
    p, e, recs = result["prediction"], result["explanation"], result["recommendations"]
    print_section(name)
    print(f"Predicted class : {p.predicted_class}  (decision threshold {p.decision_threshold})")
    print(f"Model score     : {p.model_score:.4f}  (not a calibrated probability)")
    print(f"Risk band       : {p.risk_band}  (Low < {p.risk_bands['low_upper']} <= Medium < "
          f"{p.risk_bands['high_lower']} <= High)")
    print(f"Model           : {p.model_name} (scikit-learn {p.scikit_learn_version})")
    for w in p.warnings:
        print(f"WARNING         : {w}")
    print(f"\nSensitivity explanation - top {TOP_N} changes when one feature is set to the reference value:")
    cols = ["rank", "feature", "customer_value", "reference_value", "score_change", "direction"]
    print(e.head(TOP_N)[cols].to_string(index=False))
    flagged = e.loc[~e["consistent_profile"], "feature"].tolist()
    if flagged:
        print(f"Note: replacing {flagged} creates a service combination never seen in the data.")
    print("\nRetention suggestions (rule-based, separate from the model):")
    for r in recs or [{"suggestion": "No rule matched this customer.", "sensitivity_result": "-"}]:
        print(f"- {r['suggestion']}  [sensitivity: {r['sensitivity_result']}]")


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(lines)


def build_report(results: dict, invalid_errors: list[str], ref: dict, ref_score: float,
                 categories: dict, raw_before: str, raw_after: str,
                 model_before: str, model_after: str) -> str:
    b = DEFAULT_RISK_BANDS
    out: list[str] = []
    add = out.append
    add("# Customer Churn Prediction AI - Day 5 Prediction Report")
    add("")
    add(f"Generated {datetime.now():%Y-%m-%d %H:%M:%S} | Python {sys.version.split()[0]} | "
        f"scikit-learn {sklearn.__version__} | model `models/{BEST_MODEL_PATH.name}` (approved Day 3 model, not retrained)")

    add("\n## 1. What Day 5 provides")
    add("A validated prediction for one customer: predicted class, model score, risk band, a "
        "one-feature-at-a-time sensitivity explanation and rule-based retention suggestions.")
    add(f"\n> {SCORE_NOTE}")

    add("\n## 2. Input schema (19 features, exact model order)")
    add("| # | Feature | Type | Values seen in training |")
    add("| --- | --- | --- | --- |")
    for i, f in enumerate(MODEL_FEATURES, 1):
        if f in categories:
            kind = "integer 0/1" if f == "SeniorCitizen" else "text"
            values = ", ".join(str(v) for v in categories[f])
        else:
            kind = {"tenure": "whole number >= 0", "MonthlyCharges": "number > 0",
                    "TotalCharges": "number >= 0"}[f]
            values = "numeric"
        add(f"| {i} | {f} | {kind} | {values} |")
    add("\n`customerID`, `Churn` and any other extra field are rejected. NaN, infinity, strings for "
        "numbers, booleans and empty or space-padded text are rejected. A text value never seen in "
        "training is accepted with a warning (the pipeline's OneHotEncoder ignores it). Service "
        "consistency is enforced as in every dataset row: InternetService 'No' requires the six "
        "internet add-ons to be 'No internet service' (and vice versa); PhoneService 'No' requires "
        "MultipleLines 'No phone service' (and vice versa).")

    add("\n## 3. Risk bands (configurable, not statistically validated)")
    add(f"- Low: score < {b.low_upper}\n- Medium: {b.low_upper} <= score < {b.high_lower}\n"
        f"- High: score >= {b.high_lower}")
    add("- The bands are placed symmetrically around the model's unchanged 0.5 decision threshold, "
        "so High is always predicted 'Yes', Low always 'No', and Medium covers scores close to the "
        "threshold. They are a presentation choice, not a validated segmentation, and they can be "
        "changed with `RiskBands(low_upper=..., high_lower=...)`.")

    add("\n## 4. Reference profile for the sensitivity explanation")
    add(f"Derived from the Day 3 **training split only** ({reference_profile_rows():,} rows; the test "
        "set is not used): median for numerical features, most frequent value for categorical ones. "
        f"Saved to `outputs/{REFERENCE_PROFILE_PATH.name}`.")
    add("")
    add(_md_table(pd.DataFrame({"feature": list(ref), "reference_value": list(ref.values())})))
    add(f"\n**The reference profile's own model score is {ref_score:.4f}.** The most common value of "
        "each column happens to form a high-risk profile (month-to-month, fiber optic, electronic "
        "check, no security or support). So for a high-risk customer many features equal the "
        "reference and show no change, while for a low-risk customer the same features show large "
        "changes. Read every explanation relative to this reference.")

    add("\n## 5. Demonstration results (hand-made sample customers)")
    for name, res in results.items():
        p, e, recs = res["prediction"], res["explanation"], res["recommendations"]
        add(f"\n### {name}")
        add(f"- Predicted class: **{p.predicted_class}** | model score: **{p.model_score:.4f}** | "
            f"risk band: **{p.risk_band}**")
        if p.warnings:
            add(f"- Warnings: {'; '.join(p.warnings)}")
        add(f"\nTop {TOP_N} sensitivity changes (score_change = score with reference value - original score):\n")
        add(_md_table(e.head(TOP_N)[["rank", "feature", "customer_value", "reference_value",
                                     "score_change", "direction"]]))
        add("\nRetention suggestions:")
        for r in recs or [{"suggestion": "No rule matched.", "sensitivity_result": "-"}]:
            add(f"- {r['suggestion']} *(sensitivity: {r['sensitivity_result']})*")

    add("\n### Invalid record (rejected, nothing predicted)")
    for err in invalid_errors:
        add(f"- {err}")

    add("\n## 6. Sensitivity method and limitations")
    for item in [
        "This is one-feature-at-a-time sensitivity analysis. It is **not SHAP** and **not a causal explanation**; "
        "it shows how the model's score reacts when one input is set to the reference value.",
        "Correlated features (tenure, TotalCharges, MonthlyCharges; the internet add-ons) and interactions "
        "mean that changing one feature alone can be unrealistic, and changes do not add up to the total.",
        "Replacements that create a service combination never seen in the data are flagged "
        "(`consistent_profile = False`).",
        "Features equal to the reference always show 0 change, even if they matter for the model.",
        "Scores are not calibrated probabilities; differences are differences in model score.",
    ]:
        add(f"- {item}")
    add(f"\n## 7. Retention suggestions\n{RECOMMENDATION_NOTE} Rules: month-to-month contract; "
        "tenure of 12 months or less; internet customer without OnlineSecurity; internet customer "
        "without TechSupport; electronic check payment; fiber optic service. No prices, discounts or "
        "company policies are assumed.")

    add("\n## 8. Integrity")
    add(f"- Model SHA-256 before/after: `{model_before}` / `{model_after}` "
        f"(unchanged: {'Yes' if model_before == model_after else 'NO'})")
    add(f"- Raw CSV SHA-256 before/after: `{raw_before}` / `{raw_after}` "
        f"(unchanged: {'Yes' if raw_before == raw_after else 'NO'})")
    return "\n".join(out) + "\n"


def run_demo(report_path: Path = PREDICTION_REPORT_PATH,
             profile_path: Path = REFERENCE_PROFILE_PATH, verbose: bool = True) -> dict:
    """Run the full demonstration and write the reference profile + report."""
    raw_before, model_before = file_sha256(RAW_DATA_PATH), file_sha256(BEST_MODEL_PATH)
    model = get_model()
    ref = reference_profile()
    ref_score = reference_score(model)
    results = {name: analyse(c, model) for name, c in SAMPLE_CUSTOMERS.items()}
    try:
        predict_customer(INVALID_CUSTOMER, model)
        invalid_errors = ["(unexpectedly accepted)"]
    except CustomerValidationError as exc:
        invalid_errors = exc.errors

    Path(profile_path).parent.mkdir(parents=True, exist_ok=True)
    Path(profile_path).write_text(json.dumps({
        "description": "Reference profile for Day 5 sensitivity analysis: median (numerical) and "
                       "most frequent value (categorical) of the Day 3 TRAINING split.",
        "training_rows": reference_profile_rows(),
        "reference_model_score": round(ref_score, 6),
        "profile": ref,
    }, indent=2), encoding="utf-8")
    raw_after, model_after = file_sha256(RAW_DATA_PATH), file_sha256(BEST_MODEL_PATH)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(build_report(results, invalid_errors, ref, ref_score,
                                              known_categories(model), raw_before, raw_after,
                                              model_before, model_after), encoding="utf-8")
    if verbose:
        print_section("DAY 5 - CHURN PREDICTION DEMONSTRATION")
        print(SCORE_NOTE)
        print(f"\nReference profile (training split, {reference_profile_rows():,} rows) score: {ref_score:.4f}")
        for name, res in results.items():
            print_analysis(name, res)
        print_section("INVALID INPUT EXAMPLE (rejected gracefully)")
        for err in invalid_errors:
            print(f"- {err}")
        print_section("OUTPUT FILES")
        print(profile_path)
        print(report_path)
        print(f"\nModel unchanged: {model_before == model_after}")
        print(f"Raw CSV unchanged: {raw_before == raw_after}")
    return {"results": results, "invalid_errors": invalid_errors, "reference": ref,
            "reference_score": ref_score, "model_before": model_before, "model_after": model_after,
            "raw_before": raw_before, "raw_after": raw_after}


def predict_from_file(path: Path) -> int:
    """Predict one customer stored as a JSON object. Returns an exit code."""
    try:
        customer = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"ERROR: {path} is not valid JSON: {exc}", file=sys.stderr)
        return 1
    try:
        result = analyse(customer, get_model())
    except CustomerValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(SCORE_NOTE)
    print_analysis(f"Customer from {path}", result)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Day 5 churn prediction (no dashboard).")
    parser.add_argument("--customer", type=Path, help="JSON file with one customer's 19 features")
    args = parser.parse_args(argv)
    if args.customer:
        return predict_from_file(args.customer)
    try:
        run_demo()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print("\nDay 5 prediction demonstration completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
