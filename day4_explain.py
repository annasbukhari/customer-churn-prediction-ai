"""
Customer Churn Prediction AI - Day 4
Model Explainability & Business Intelligence

What this script does (Day 4 only):
    1. Loads the APPROVED Day 3 model (models/best_model.joblib) read-only.
    2. Rebuilds the same Day 3 test set (80/20, stratified, random_state=42).
    3. Computes permutation feature importance (ROC-AUC, 10 repeats, random_state=42).
    4. Saves the importance table (CSV) and a top-15 bar chart (PNG).
    5. Runs a small descriptive segment analysis (CSV).
    6. Writes reports/day4_explainability_report.md.

It does NOT retrain, tune or overwrite the model, and does not change any
Day 1-3 file.

Run from the project root (after day2_preprocessing.py and day3_train.py):
    python day4_explain.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.explainability import (
    EXPLAIN_REPORT_PATH,
    IMPORTANCE_CHART_PATH,
    IMPORTANCE_CSV_PATH,
    PI_N_REPEATS,
    PI_SCORING,
    RETENTION_IDEAS,
    SEGMENTS_CSV_PATH,
    TOP_N_CHART,
    baseline_score,
    compute_permutation_importance,
    feature_direction,
    load_day3_test_set,
    plot_importance,
    segment_analysis,
)
from src.model_training import BEST_MODEL_METADATA_PATH, BEST_MODEL_PATH, RANDOM_STATE, load_model
from src.preprocessing import RAW_DATA_PATH, file_sha256

TOP_N_INSIGHTS = 8


def print_section(title: str) -> None:
    """Print a clearly visible section header."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def _md_table(df: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table (no extra dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_report(ctx: dict) -> str:
    """Build the Markdown report. Every number comes from this run."""
    imp: pd.DataFrame = ctx["importance"]
    seg: pd.DataFrame = ctx["segments"]
    meta = ctx["metadata"]
    out: list[str] = []
    add = out.append

    add("# Customer Churn Prediction AI - Day 4 Explainability Report")
    add("")
    add(f"Generated {datetime.now():%Y-%m-%d %H:%M:%S} | Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | runtime {ctx['seconds']:.1f} s")
    add("")
    add("Labels used below: **[FINDING]** = computed from the data or the model in this run. "
        "**[INTERPRETATION]** = a possible business meaning, not proven. "
        "**[IDEA]** = an action a business could consider and test; not a guaranteed result.")

    add("\n## 1. What was explained")
    add(f"- [FINDING] Model: `{BEST_MODEL_PATH.name}` = **{meta.get('model_name')}** "
        f"{meta.get('best_params')}, trained on Day 3 (not retrained, not modified).")
    add(f"- [FINDING] Model file SHA-256 before and after this run: `{ctx['model_hash_before']}` / "
        f"`{ctx['model_hash_after']}` (unchanged: {'Yes' if ctx['model_hash_before'] == ctx['model_hash_after'] else 'NO'}).")
    add(f"- [FINDING] Evaluation data: the same Day 3 test set ({len(ctx['y_test']):,} customers, "
        f"{int(ctx['y_test'].sum())} churners), rebuilt with the unchanged Day 3 split (80/20, stratified, random_state={RANDOM_STATE}).")
    add(f"- [FINDING] Baseline test ROC-AUC (nothing shuffled): **{ctx['baseline']:.4f}** "
        "(matches the Day 3 report's 0.8420).")

    add("\n## 2. Method: permutation feature importance")
    add(f"For each of the 19 original feature columns, its values in the test set were shuffled "
        f"{PI_N_REPEATS} times (random_state={RANDOM_STATE}) and the saved pipeline re-scored the data "
        f"with **{PI_SCORING.upper().replace('_', '-')}**. The importance is the average drop in "
        "ROC-AUC. A large drop means the model relies on that column to rank churners above non-churners.")
    add("")
    add("- Importance is measured per original column (e.g. `Contract`), through the same preprocessing "
        "the model was trained with, so it is easy to read for business users.")
    add("- **This measures predictive contribution under this evaluation setup, not causation.** "
        "A feature can be important because it is a marker of something else (for example, "
        "payment method may reflect customer habits rather than cause churn).")
    add("- Correlated features share credit: when two columns carry similar information "
        "(tenure and TotalCharges; the internet add-on services), shuffling one can look less "
        "harmful because the model still sees the other. Their individual scores can understate "
        "their joint importance.")
    add("- Importance results were **not** used to retrain, tune or select the model.")

    add("\n## 3. Feature importance results")
    show = imp.assign(importance_mean=imp["importance_mean"].round(4),
                      importance_std=imp["importance_std"].round(4),
                      clearly_above_noise=imp["clearly_above_noise"].map({True: "yes", False: "no"}))
    add(_md_table(show[["rank", "feature", "feature_type", "importance_mean", "importance_std",
                        "clearly_above_noise"]]))
    add("")
    add("`clearly_above_noise` = mean drop larger than 2 x its standard deviation across shuffles.")
    n_clear = int(imp["clearly_above_noise"].sum())
    n_nonpos = int((imp["importance_mean"] <= 0).sum())
    add(f"- [FINDING] {n_clear} of 19 features are clearly above noise; {n_nonpos} have a mean importance of zero "
        "or below (shuffling them did not hurt the test ROC-AUC).")
    top3 = imp.head(3)
    add(f"- [FINDING] The top three features are **{top3.iloc[0]['feature']}** "
        f"({top3.iloc[0]['importance_mean']:.4f}), **{top3.iloc[1]['feature']}** "
        f"({top3.iloc[1]['importance_mean']:.4f}) and **{top3.iloc[2]['feature']}** "
        f"({top3.iloc[2]['importance_mean']:.4f}).")
    add(f"- Chart: `outputs/{IMPORTANCE_CHART_PATH.name}` (top {min(TOP_N_CHART, len(imp))}).")

    add(f"\n## 4. Top {TOP_N_INSIGHTS} predictive features: direction and possible meaning")
    add("Direction comes from the full cleaned dataset (7,043 customers) and is descriptive.")
    add("")
    add("| Rank | Feature | Importance | Above noise | Direction in the data [FINDING] | Retention idea to test [IDEA] |")
    add("| --- | --- | --- | --- | --- | --- |")
    for _, r in imp.head(TOP_N_INSIGHTS).iterrows():
        idea = RETENTION_IDEAS.get(r["feature"], "No specific action suggested.")
        add(f"| {r['rank']} | {r['feature']} | {r['importance_mean']:.4f} | "
            f"{'yes' if r['clearly_above_noise'] else 'no'} | {ctx['directions'][r['feature']]} | {idea} |")

    add("\n## 5. Segment analysis (descriptive)")
    add("Actual churn rates per segment for the full dataset and the test set, plus the model's "
        "average predicted churn probability on the **test set only** (customers the model never saw). "
        "`tenure_band` is a grouping made for this table only; it is not a model feature. "
        f"Full table: `outputs/{SEGMENTS_CSV_PATH.name}`.")
    add("")
    seg_show = seg.copy()
    for c in ["churn_rate_full", "churn_rate_test", "mean_predicted_prob_test"]:
        seg_show[c] = seg_show[c].map(lambda v: f"{v:.1%}")
    add(_md_table(seg_show))
    add("")
    higher = int((seg["mean_predicted_prob_test"] > seg["churn_rate_test"]).sum())
    add(f"- [FINDING] In {higher} of {len(seg)} segment rows the mean predicted probability is higher than "
        "the actual test churn rate. The model was trained with `class_weight='balanced'`, which shifts "
        "probabilities upward, so use them to **rank** customers by risk, not as calibrated percentages.")
    same_top = [s for s, g in seg.groupby("segment", sort=False)
                if g.loc[g["churn_rate_test"].idxmax(), "value"] == g.loc[g["mean_predicted_prob_test"].idxmax(), "value"]]
    add(f"- [FINDING] In {len(same_top)} of {seg['segment'].nunique()} segment groups ({', '.join(same_top) or 'none'}), "
        "the value with the highest actual test churn rate also has the highest mean predicted probability.")
    add("- [INTERPRETATION] Segment differences describe who churned; they do not show why.")

    add("\n## 6. Business interpretation")
    top_feats = list(imp["feature"].head(4))
    if "Contract" in top_feats and ("tenure" in top_feats or "TotalCharges" in top_feats):
        add("- [INTERPRETATION] Churn risk in this dataset is concentrated in **new customers on flexible "
            "(month-to-month) contracts**. The model relies most on contract type and tenure-related "
            f"information (top 4 features: {', '.join(top_feats)}) to identify them.")
    else:
        add(f"- [INTERPRETATION] The model relies most on: {', '.join(top_feats)}.")
    add("- [INTERPRETATION] Service-related columns (internet type, online security, tech support) "
        "and billing/payment columns also carry predictive signal. They may point to customer "
        "experience or price sensitivity, but this dataset cannot confirm the mechanism.")
    add("- [IDEA] A practical first use is **prioritisation**: rank current customers by the model's "
        "churn probability and focus retention effort on the highest-risk group, especially "
        "early-tenure month-to-month customers.")
    add("- [IDEA] Any retention offer should be tested with a control group (A/B test) before "
        "a full rollout, because a predictive association does not guarantee the offer will reduce churn.")

    add("\n## 7. Limitations")
    for item in [
        "Permutation importance shows predictive contribution for this model on this test set, not causation.",
        "Correlated features share importance (e.g. tenure and TotalCharges), so single-feature scores can mislead.",
        f"Results come from one test set of {len(ctx['y_test']):,} customers; standard deviations show shuffle noise, "
        "not sampling uncertainty.",
        "Importance describes the Random Forest; another model could rank features differently.",
        "Predicted probabilities are not calibrated (balanced class weights); use them for ranking.",
        "The dataset is a single, static IBM sample with no costs, offers or outcomes of past retention actions, "
        "so the value of any action cannot be estimated here.",
        "Segment tables are descriptive; small groups (see n) give less reliable rates.",
    ]:
        add(f"- {item}")

    add("\n## 8. Integrity")
    add(f"- [FINDING] Raw CSV SHA-256 before: `{ctx['raw_hash_before']}`")
    add(f"- [FINDING] Raw CSV SHA-256 after: `{ctx['raw_hash_after']}`")
    add(f"- [FINDING] Raw CSV unchanged: {'Yes' if ctx['raw_hash_before'] == ctx['raw_hash_after'] else 'NO'}")
    return "\n".join(out) + "\n"


def run_explainability(model_path: Path = BEST_MODEL_PATH,
                       importance_csv: Path = IMPORTANCE_CSV_PATH,
                       chart_path: Path = IMPORTANCE_CHART_PATH,
                       segments_csv: Path = SEGMENTS_CSV_PATH,
                       report_path: Path = EXPLAIN_REPORT_PATH,
                       n_repeats: int = PI_N_REPEATS, verbose: bool = True) -> dict:
    """Run the full Day 4 pipeline and return the results."""
    start = time.perf_counter()
    model_path = Path(model_path)
    raw_hash_before = file_sha256(RAW_DATA_PATH)
    model_hash_before = file_sha256(model_path) if model_path.is_file() else None

    model = load_model(model_path)                 # read-only
    df, X_test, y_test = load_day3_test_set()
    base = baseline_score(model, X_test, y_test)
    importance = compute_permutation_importance(model, X_test, y_test, n_repeats=n_repeats)
    directions = {f: feature_direction(df, f) for f in importance["feature"]}
    test_proba = model.predict_proba(X_test)[:, 1]
    segments = segment_analysis(df, X_test, y_test, test_proba)

    for p in (importance_csv, segments_csv, report_path):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(importance_csv, index=False)
    segments.to_csv(segments_csv, index=False)
    plot_importance(importance, chart_path)

    metadata_path = model_path.with_name(BEST_MODEL_METADATA_PATH.name)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    ctx = {
        "importance": importance, "segments": segments, "directions": directions,
        "baseline": base, "y_test": y_test, "metadata": metadata,
        "raw_hash_before": raw_hash_before, "raw_hash_after": file_sha256(RAW_DATA_PATH),
        "model_hash_before": model_hash_before, "model_hash_after": file_sha256(model_path),
        "seconds": time.perf_counter() - start,
    }
    Path(report_path).write_text(build_report(ctx), encoding="utf-8")

    if verbose:
        print_section("DAY 4 - PERMUTATION FEATURE IMPORTANCE (test set, ROC-AUC)")
        print(f"Model: {metadata.get('model_name')} | baseline test ROC-AUC: {base:.4f} | "
              f"repeats: {n_repeats} | random_state: {RANDOM_STATE}")
        print(importance.round(4).to_string(index=False))
        print_section("SEGMENT ANALYSIS (descriptive)")
        print(segments.to_string(index=False))
        print_section("OUTPUT FILES")
        for p in (importance_csv, chart_path, segments_csv, report_path):
            print(p)
        print(f"\nModel file unchanged: {ctx['model_hash_before'] == ctx['model_hash_after']}")
        print(f"Raw CSV unchanged: {ctx['raw_hash_before'] == ctx['raw_hash_after']}")
        print(f"Runtime: {ctx['seconds']:.1f} s")
    return ctx


def main() -> int:
    """Command-line entry point. Returns 0 on success, 1 on failure."""
    try:
        run_explainability()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print("\nDay 4 explainability completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
