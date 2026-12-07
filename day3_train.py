"""
Customer Churn Prediction AI - Day 3
Model Training, Evaluation & Comparison

What this script does (Day 3 only):
    1. Loads the Day 2 cleaned dataset (dataset/processed/telco_churn_cleaned.csv).
    2. Builds X (customerID and Churn excluded) and y (Churn Yes=1 / No=0).
    3. Splits 80/20, stratified, random_state=42 - BEFORE any fitting.
    4. Tunes and trains Logistic Regression, Decision Tree and Random Forest
       with StratifiedKFold cross-validation on the TRAINING set only.
    5. Selects the recommended model from cross-validation results only.
    6. Evaluates all three models once on the untouched test set (threshold 0.5).
    7. Saves the recommended pipeline (preprocessing + model), the comparison
       CSV, five charts and a detailed text report.

Not done here (later phases): threshold tuning, feature importance analysis,
dashboards, deployment.

Run from the project root (after python day2_preprocessing.py):
    python day3_train.py
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.model_training import (
    BEST_MODEL_METADATA_PATH,
    BEST_MODEL_PATH,
    CLASSIFICATION_THRESHOLD,
    COMPARISON_CSV_PATH,
    CV_FOLDS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REPORT_PATH,
    TEST_SIZE,
    TUNING_SCORING,
    comparison_table,
    create_charts,
    evaluate_model,
    load_model,
    load_model_data,
    make_train_test_split,
    predict_new,
    save_model,
    select_best_model,
    split_features_target,
    train_models,
)
from src.preprocessing import PROCESSED_DATA_PATH, RAW_DATA_PATH, file_sha256


def print_section(title: str) -> None:
    """Print a clearly visible section header."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def _best_by(table: pd.DataFrame, column: str) -> str:
    """Name(s) of the model(s) with the highest value in a column."""
    top = table[column].max()
    return " and ".join(table.loc[table[column] == top, "model"])


def build_report(ctx: dict) -> str:
    """Build the Day 3 report. Every number comes from the run."""
    t: pd.DataFrame = ctx["table"]
    trained, evaluations, best = ctx["trained"], ctx["evaluations"], ctx["best_name"]
    sep = "=" * 78
    lines: list[str] = []
    add = lines.append

    def block(title: str) -> None:
        add(f"\n{sep}\n{title}\n{sep}")

    add(sep)
    add("CUSTOMER CHURN PREDICTION AI - DAY 3 MODEL TRAINING & COMPARISON REPORT")
    add(sep)
    add(f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}")
    add(f"Python    : {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} "
        f"| scikit-learn {sklearn.__version__}")
    add(f"Input     : dataset/processed/{PROCESSED_DATA_PATH.name} (Day 2 output)")
    add(f"Runtime   : {ctx['seconds']:.1f} s")
    add("  [FINDING]    = computed by day3_train.py")
    add("  [ASSUMPTION] = judgement or interpretation, not proven by the data")

    block("1. DATA, TARGET AND SPLIT")
    add(f"[FINDING] Rows: {ctx['n_rows']:,} | features used: {ctx['n_features']} "
        f"(3 numerical + {ctx['n_features'] - 3} categorical) | customerID excluded")
    add("[FINDING] Target: Churn -> 1 = Yes (churned), 0 = No")
    add(f"[FINDING] Split: {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}, stratified, "
        f"random_state={RANDOM_STATE}")
    for label, y in (("Full", ctx["y"]), ("Train", ctx["y_train"]), ("Test", ctx["y_test"])):
        add(f"  {label:<5}: {len(y):>5,} rows | churn=1: {int(y.sum()):>5,} ({y.mean():.2%}) | "
            f"churn=0: {int((y == 0).sum()):>5,}")

    block("2. CLASS IMBALANCE")
    ratio = (ctx["y"] == 0).sum() / ctx["y"].sum()
    add(f"[FINDING] About {ctx['y'].mean():.1%} of customers churned: {ratio:.2f} non-churners per churner.")
    add("[FINDING] Handling: class_weight='balanced' in all three models. Errors on the minority")
    add("          class (churners) cost more during training. No rows are copied or synthesised,")
    add("          so there is no oversampling leakage risk. SMOTE was not used.")
    add("[ASSUMPTION] Balanced weights favour recall over precision, which suits churn prevention")
    add("             where missing a churner is usually more costly than an unneeded offer.")

    block("3. TRAINING AND TUNING (TRAINING SET ONLY)")
    add(f"[FINDING] Each model was tuned with GridSearchCV + StratifiedKFold({CV_FOLDS}, shuffle, "
        f"random_state={RANDOM_STATE}), scoring='{TUNING_SCORING}'.")
    add("[FINDING] Preprocessing is inside each pipeline, so it is re-fitted on every training fold.")
    add("")
    add(f"  {'Model':<20} {'CV F1':>14} {'CV ROC-AUC':>11} {'CV Recall':>10} {'CV Precision':>13}  Best params")
    for name, tm in trained.items():
        add(f"  {name:<20} {tm.cv_f1_mean:.4f}+/-{tm.cv_f1_std:.4f} {tm.cv_roc_auc_mean:>11.4f} "
            f"{tm.cv_recall_mean:>10.4f} {tm.cv_precision_mean:>13.4f}  {tm.best_params}")

    block("4. TEST-SET EVALUATION (UNSEEN DATA, THRESHOLD 0.5)")
    add(f"  {'Model':<20} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>8}"
        f"   TN    FP    FN    TP")
    for _, r in t.iterrows():
        add(f"  {r['model']:<20} {r['test_accuracy']:>9.4f} {r['test_precision']:>10.4f} "
            f"{r['test_recall']:>8.4f} {r['test_f1']:>8.4f} {r['test_roc_auc']:>8.4f}"
            f" {r['tn']:>5} {r['fp']:>5} {r['fn']:>5} {r['tp']:>5}")
    add("")
    add("  TN = stayers correctly predicted | FP = stayers wrongly flagged as churners")
    add("  FN = churners MISSED            | TP = churners correctly caught")
    for name, ev in evaluations.items():
        add(f"\n--- Classification report: {name} ---")
        add(ev.report.rstrip())

    block("5. MODEL COMPARISON - ANSWERS")
    n_churn_test = int(ctx["y_test"].sum())
    most_tp = t.loc[t["tp"] == t["tp"].max()]
    add(f"[FINDING] Detects the most churn customers: {' and '.join(most_tp['model'])} "
        f"({int(most_tp['tp'].iloc[0])} of {n_churn_test} churners in the test set).")
    add(f"[FINDING] Best Recall   : {_best_by(t, 'test_recall')} ({t['test_recall'].max():.4f})")
    add(f"[FINDING] Best Precision: {_best_by(t, 'test_precision')} ({t['test_precision'].max():.4f})")
    add(f"[FINDING] Best F1-score : {_best_by(t, 'test_f1')} ({t['test_f1'].max():.4f})")
    add(f"[FINDING] Best ROC-AUC  : {_best_by(t, 'test_roc_auc')} ({t['test_roc_auc'].max():.4f})")
    add(f"[FINDING] Best Accuracy : {_best_by(t, 'test_accuracy')} ({t['test_accuracy'].max():.4f}) "
        "- reported, but NOT used to choose the model.")
    add(f"[FINDING] The differences are small: the three models catch between {int(t['tp'].min())} and "
        f"{int(t['tp'].max())} churners, and test F1 spans {t['test_f1'].min():.4f}-{t['test_f1'].max():.4f}.")
    add("[ASSUMPTION] Gaps this small on ~1,400 test rows may not hold on new data; the CV results")
    add("             (5 folds on the training set) are the more reliable basis for the choice.")

    block("6. RECOMMENDED MODEL")
    tm = trained[best]
    row = t.loc[t["model"] == best].iloc[0]
    add(f"[FINDING] Recommended: {best}")
    add("[FINDING] Selection rule (decided before looking at the test set, uses CV only):")
    add("          highest mean CV F1; models within 0.005 F1 of the best are compared on mean")
    add("          CV ROC-AUC; exact ties go to the simpler model.")
    add(f"[FINDING] {best}: CV F1 {tm.cv_f1_mean:.4f}, CV ROC-AUC {tm.cv_roc_auc_mean:.4f}, "
        f"CV recall {tm.cv_recall_mean:.4f}.")
    add(f"[FINDING] On the unseen test set it scored F1 {row['test_f1']:.4f}, recall "
        f"{row['test_recall']:.4f}, precision {row['test_precision']:.4f}, ROC-AUC {row['test_roc_auc']:.4f}.")
    agrees = _best_by(t, "test_f1") == best
    add(f"[FINDING] Test-set F1 {'confirms' if agrees else 'does NOT match'} the CV choice"
        f"{'' if agrees else ' (the CV-based choice is kept; switching on test results would be leakage)'}.")
    add(f"[FINDING] Saved pipeline (preprocessing + model): models/{BEST_MODEL_PATH.name}")

    block("7. RECALL, PRECISION AND F1 - THE TRADE-OFF")
    add("- Recall    = share of real churners the model catches. Low recall = churners missed (FN),")
    add("              customers lost without any retention attempt.")
    add("- Precision = share of flagged customers who really churn. Low precision = retention")
    add("              offers spent on customers who would have stayed (FP).")
    add("- F1-score  = balance of the two (harmonic mean). It drops if either one is poor.")
    add("- Accuracy can look good while missing many churners, because 73% of customers stay.")
    add("[ASSUMPTION] The real cost of an FN vs an FP is unknown. If a lost customer costs much more")
    add("             than an offer, a recall-heavy model or a lower threshold may be preferred; that")
    add("             threshold must then be chosen with cross-validation, never with the test set.")

    block("8. DATA LEAKAGE PREVENTION")
    for item in [
        "customerID and Churn are excluded from the features (column list is explicit).",
        "Split 80/20 with stratify=y and random_state=42 BEFORE any transformation is fitted.",
        "Imputers, StandardScaler and OneHotEncoder live inside sklearn Pipelines/ColumnTransformer:",
        "  fitted on training data only, and re-fitted per fold inside cross-validation.",
        "Hyperparameter tuning and model selection used StratifiedKFold CV on the training set only.",
        "The test set was used once, for the final metrics; threshold fixed at 0.5 (not tuned).",
        "OneHotEncoder(handle_unknown='ignore') handles categories never seen in training.",
        "class_weight='balanced' instead of oversampling: no synthetic rows, no leakage path.",
    ]:
        add(f"- {item}")

    block("9. RAW DATA INTEGRITY")
    add(f"[FINDING] Raw CSV SHA-256 before: {ctx['raw_hash_before']}")
    add(f"[FINDING] Raw CSV SHA-256 after : {ctx['raw_hash_after']}")
    add(f"[FINDING] Raw CSV unchanged: {'Yes' if ctx['raw_hash_before'] == ctx['raw_hash_after'] else 'NO'}")

    block("10. SAVED MODEL CHECK")
    add(f"[FINDING] Reloaded models/{BEST_MODEL_PATH.name} and predicted 3 test-set customers:")
    add(ctx["reload_check"].to_string())
    add("[FINDING] Reloaded model gives the same test-set labels, and probabilities within 1e-9, "
        "as the in-memory model: "
        f"{'Yes' if ctx['reload_matches'] else 'NO'}")

    block("11. KNOWN LIMITATIONS")
    for item in [
        "Single dataset, single 80/20 split; test metrics carry sampling noise (about 1,400 rows).",
        "Small hyperparameter grids by design; larger searches might gain a little.",
        "Threshold fixed at 0.5; business-cost-based threshold tuning is not done on Day 3.",
        "No feature importance / explainability analysis yet.",
        "The saved .joblib file should be loaded with the same scikit-learn version "
        f"({sklearn.__version__} here; see models/{BEST_MODEL_METADATA_PATH.name}).",
        "Zero-filled TotalCharges (11 rows) follows the Day 2 assumption.",
    ]:
        add(f"- {item}")
    add(f"\n{'-' * 78}\nEnd of report\n{'-' * 78}")
    return "\n".join(lines) + "\n"


def run_training(outputs_dir: Path = OUTPUTS_DIR, model_path: Path = BEST_MODEL_PATH,
                 metadata_path: Path = BEST_MODEL_METADATA_PATH, report_path: Path = REPORT_PATH,
                 csv_path: Path = COMPARISON_CSV_PATH, specs: dict | None = None,
                 verbose: bool = True) -> dict:
    """Run the full Day 3 pipeline and return all results."""
    start = time.perf_counter()
    raw_hash_before = file_sha256(RAW_DATA_PATH)

    df = load_model_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)

    trained = train_models(X_train, y_train, specs=specs)       # training data only
    best_name = select_best_model(trained)                      # CV results only
    evaluations = {name: evaluate_model(name, tm.pipeline, X_test, y_test)  # test set, once
                   for name, tm in trained.items()}
    table = comparison_table(trained, evaluations, best_name)

    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    charts = create_charts(evaluations, y_test, table, outputs_dir)
    save_model(trained[best_name].pipeline, best_name, trained[best_name].best_params,
               model_path, metadata_path)

    # Reload check: the saved pipeline must predict on raw-looking records on its own
    reloaded = load_model(model_path)
    sample = df.loc[X_test.index[:3]]
    reload_check = predict_new(reloaded, sample.to_dict("records"))
    reload_check.insert(0, "customerID", sample["customerID"].astype(str).to_numpy())
    reload_check["actual_churn"] = sample["Churn"].astype(str).to_numpy()
    # Random Forest sums tree votes in parallel threads, so probabilities can differ in the
    # last floating-point digit (~1e-16) between calls. Compare labels exactly, probabilities
    # with a tiny tolerance.
    reloaded_proba = reloaded.predict_proba(X_test)[:, 1]
    reload_matches = bool(
        np.allclose(reloaded_proba, evaluations[best_name].y_proba, rtol=0, atol=1e-9)
        and np.array_equal((reloaded_proba >= CLASSIFICATION_THRESHOLD).astype(int),
                           evaluations[best_name].y_pred)
    )

    ctx = {
        "table": table, "trained": trained, "evaluations": evaluations, "best_name": best_name,
        "n_rows": len(df), "n_features": X.shape[1], "y": y, "y_train": y_train, "y_test": y_test,
        "raw_hash_before": raw_hash_before, "raw_hash_after": file_sha256(RAW_DATA_PATH),
        "reload_check": reload_check, "reload_matches": reload_matches,
        "seconds": time.perf_counter() - start,
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(build_report(ctx), encoding="utf-8")

    if verbose:
        print_section("DAY 3 - MODEL TRAINING & COMPARISON")
        print(f"Train: {len(y_train):,} rows ({y_train.mean():.2%} churn) | "
              f"Test: {len(y_test):,} rows ({y_test.mean():.2%} churn)")
        print_section("CROSS-VALIDATION (training set only)")
        for name, tm in trained.items():
            print(f"{name:<20} CV F1 {tm.cv_f1_mean:.4f} | CV ROC-AUC {tm.cv_roc_auc_mean:.4f} | "
                  f"params {tm.best_params}")
        print_section(f"TEST SET (threshold {CLASSIFICATION_THRESHOLD})")
        cols = ["model", "test_accuracy", "test_precision", "test_recall", "test_f1",
                "test_roc_auc", "tn", "fp", "fn", "tp"]
        print(table[cols].to_string(index=False))
        print_section("RECOMMENDED MODEL")
        print(f"{best_name} (chosen by cross-validation F1, not by the test set)")
        print_section("SAVED MODEL RELOAD CHECK")
        print(reload_check.to_string(index=False))
        print(f"Reloaded predictions match: {reload_matches}")
        print_section("OUTPUT FILES")
        for p in [model_path, metadata_path, csv_path, *charts, report_path]:
            print(p)
        print(f"\nRaw CSV unchanged: {ctx['raw_hash_before'] == ctx['raw_hash_after']}")
        print(f"Runtime: {ctx['seconds']:.1f} s")

    return {**ctx, "charts": charts, "model_path": Path(model_path), "report_path": Path(report_path),
            "X_test": X_test, "X_train": X_train, "y_train": y_train}


def main() -> int:
    """Command-line entry point. Returns 0 on success, 1 on failure."""
    try:
        run_training()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print("\nDay 3 model training completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
