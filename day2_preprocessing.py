"""
Customer Churn Prediction AI - Day 2
Data Cleaning & Validation

What this script does (Day 2 only):
    1. Loads the raw Telco CSV (read-only) and records its SHA-256 fingerprint.
    2. Cleans a COPY of the data:
         - trims spaces around text values,
         - handles the blank TotalCharges values (BLANK_TOTALCHARGES_STRATEGY),
         - converts TotalCharges to a number (float64),
         - applies one data type schema (DTYPE_SCHEMA).
    3. Validates the cleaned data against 10 rules.
    4. Writes reports/day2_cleaning_report.txt (always, even if a rule fails).
    5. Saves dataset/processed/telco_churn_cleaned.csv ONLY if every rule passes.

What it does NOT do (later phases): encoding, scaling, feature engineering,
train/test split, model training. Day 1 files are never touched.

Run from the project root:
    python day2_preprocessing.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import (
    BLANK_TOTALCHARGES_STRATEGY,
    CLEANING_REPORT_PATH,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    RuleResult,
    clean_dataset,
    file_sha256,
    load_raw_dataset,
    save_cleaned_dataset,
    total_to_expected_ratio,
    validate_cleaned,
)


def print_section(title: str) -> None:
    """Print a clearly visible section header."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def build_report(result, rules: list[RuleResult], raw: pd.DataFrame,
                 hash_before: str, hash_after: str, saved_path: Path | None) -> str:
    """Build the Day 2 cleaning report text. Every number comes from the data."""
    cleaned = result.cleaned
    sep = "=" * 78
    lines: list[str] = []
    add = lines.append

    def block(title: str) -> None:
        add(f"\n{sep}\n{title}\n{sep}")

    all_passed = all(r.passed for r in rules)
    add(sep)
    add("CUSTOMER CHURN PREDICTION AI - DAY 2 CLEANING REPORT")
    add(sep)
    add(f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}")
    add(f"Python    : {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__}")
    add(f"Input     : dataset/{RAW_DATA_PATH.name} (read-only)")
    add(f"Output    : {'dataset/processed/' + PROCESSED_DATA_PATH.name if saved_path else 'NOT SAVED (validation failed)'}")
    add(f"Strategy  : BLANK_TOTALCHARGES_STRATEGY = '{result.strategy}'")
    add(f"Result    : {'ALL 10 VALIDATION RULES PASSED' if all_passed else 'VALIDATION FAILED'}")
    add("")
    add("  [FINDING]    = computed from the data by day2_preprocessing.py")
    add("  [ASSUMPTION] = a judgement or interpretation, not proven by the data")

    block("1. SHAPE BEFORE AND AFTER")
    add(f"[FINDING] Raw     : {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    add(f"[FINDING] Cleaned : {cleaned.shape[0]:,} rows x {cleaned.shape[1]} columns")
    add(f"[FINDING] Rows removed: {raw.shape[0] - cleaned.shape[0]}")

    block("2. CHANGES MADE")
    add(f"[FINDING] Text cells changed by trimming spaces: {result.whitespace_cells_changed}")
    add("          (the blank TotalCharges cells ' ' become '' here; no other value had extra spaces)")
    add(f"[FINDING] Blank TotalCharges values handled: {len(result.affected_rows)}")
    action = {"zero": "filled with 0.00", "drop": "rows removed",
              "monthly": "filled with MonthlyCharges"}[result.strategy]
    add(f"[FINDING] Action: {action}")
    add("  Affected rows (values as they were in the raw file):")
    for idx, row in result.affected_rows.iterrows():
        new_value = (f"{cleaned.loc[idx, 'TotalCharges']:.2f}" if idx in cleaned.index else "row removed")
        add(f"    index={idx:<5} customerID={row['customerID']}  tenure={row['tenure']}  "
            f"MonthlyCharges={row['MonthlyCharges']}  TotalCharges raw={row['TotalCharges']!r} -> {new_value}")
    add("[FINDING] TotalCharges converted from text to float64.")

    block("3. WHY ZERO FOR THE BLANK TotalCharges VALUES")
    ratio = total_to_expected_ratio(cleaned)
    tenure0_total = int((raw["tenure"] == 0).sum())
    add(f"[FINDING] Every blank TotalCharges row has tenure 0, and the file has {tenure0_total} "
        "rows with tenure 0 in total (the same rows).")
    add(f"[FINDING] For tenure > 0, TotalCharges / (tenure x MonthlyCharges): "
        f"median {ratio.median():.3f}, 25%-75% {ratio.quantile(0.25):.3f}-{ratio.quantile(0.75):.3f}, "
        f"min {ratio.min():.3f}, max {ratio.max():.3f}")
    add("[ASSUMPTION] Zero imputation is based on this OBSERVED DATASET PATTERN. It is an assumption,")
    add("             NOT a confirmed fact about the telecom company's billing system. The dataset")
    add("             has no documentation saying why these values are blank.")
    add("[ASSUMPTION] The strategy is configurable (BLANK_TOTALCHARGES_STRATEGY in src/preprocessing.py:")
    add("             'zero', 'drop' or 'monthly') so this decision can be revisited.")

    block("4. DATA TYPES BEFORE AND AFTER")
    add(f"  {'column':<18} {'before':<10} after")
    for col in cleaned.columns:
        add(f"  {col:<18} {result.dtypes_before[col]:<10} {result.dtypes_after[col]}")
    add("")
    add("[FINDING] SeniorCitizen keeps its values 0 and 1 but is now typed as 'category'.")
    add("[ASSUMPTION] NOTE FOR FUTURE ML PREPROCESSING: SeniorCitizen must be handled explicitly.")
    add("             It is already 0/1 (unlike the Yes/No text columns), so it must not be")
    add("             scaled like a continuous number or encoded a second time by mistake.")
    add("[FINDING] Label columns typed 'category' keep their original text values (no encoding).")

    block("5. VALIDATION RESULTS")
    for r in rules:
        add(f"  Rule {r.number:>2}: {'PASS' if r.passed else 'FAIL'}  {r.name}")
        add(f"           {r.detail}")
    add("")
    add("[ASSUMPTION] Rule 6 (TotalCharges = 0 exactly where tenure = 0, > 0 elsewhere) is a")
    add("             DATASET-SPECIFIC validation rule that checks this cleaning step on this file.")
    add("             It is NOT a universal business rule (a real company could, for example,")
    add("             charge a setup fee before the first full month).")

    block("6. CLEANED NUMERICAL SUMMARY")
    add(cleaned[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2).to_string())

    block("7. RAW FILE INTEGRITY")
    add(f"[FINDING] Raw CSV SHA-256 before: {hash_before}")
    add(f"[FINDING] Raw CSV SHA-256 after : {hash_after}")
    add(f"[FINDING] Raw CSV unchanged: {'Yes' if hash_before == hash_after else 'NO'}")

    block("8. NOT DONE ON DAY 2 (later phases)")
    add("- No encoding, scaling, feature engineering, customerID removal, train/test split or modelling.")
    add("- No Day 1 file was modified.")
    add(f"\n{'-' * 78}\nEnd of report\n{'-' * 78}")
    return "\n".join(lines) + "\n"


def run_cleaning(raw_path: Path = RAW_DATA_PATH, output_path: Path = PROCESSED_DATA_PATH,
                 report_path: Path = CLEANING_REPORT_PATH,
                 strategy: str = BLANK_TOTALCHARGES_STRATEGY, verbose: bool = True) -> dict:
    """Run the full Day 2 pipeline and return the results."""
    raw_path, output_path, report_path = Path(raw_path), Path(output_path), Path(report_path)
    if not raw_path.is_file():
        load_raw_dataset(raw_path)  # raises a FileNotFoundError with download help
    hash_before = file_sha256(raw_path)
    raw = load_raw_dataset(raw_path)
    result = clean_dataset(raw, strategy)
    rules = validate_cleaned(result.cleaned, raw, strategy)

    hash_after = file_sha256(raw_path)
    rules.append(RuleResult(10, "Raw CSV fingerprint unchanged", hash_before == hash_after,
                            f"SHA-256 {hash_after[:16]}..."))
    all_passed = all(r.passed for r in rules)

    saved_path = save_cleaned_dataset(result.cleaned, output_path, raw_path) if all_passed else None
    report_text = build_report(result, rules, raw, hash_before, file_sha256(raw_path), saved_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    if verbose:
        print_section("DAY 2 - DATA CLEANING")
        print(f"Strategy for blank TotalCharges: '{strategy}'")
        print(f"Raw shape    : {raw.shape[0]:,} x {raw.shape[1]}")
        print(f"Cleaned shape: {result.cleaned.shape[0]:,} x {result.cleaned.shape[1]}")
        print(f"Whitespace cells trimmed: {result.whitespace_cells_changed}")
        print(f"Blank TotalCharges handled: {len(result.affected_rows)}")
        print_section("AFFECTED ROWS (raw values)")
        print(result.affected_rows.to_string())
        print_section("DATA TYPES BEFORE -> AFTER")
        for col in result.cleaned.columns:
            print(f"{col:<18} {result.dtypes_before[col]:<10} -> {result.dtypes_after[col]}")
        print_section("VALIDATION")
        for r in rules:
            print(f"Rule {r.number:>2}: {'PASS' if r.passed else 'FAIL'}  {r.name}  ({r.detail})")
        print_section("OUTPUT FILES")
        print(f"Cleaned CSV : {saved_path if saved_path else 'NOT SAVED (validation failed)'}")
        print(f"Report      : {report_path}")

    return {"raw": raw, "result": result, "rules": rules, "passed": all_passed,
            "saved_path": saved_path, "report_path": report_path}


def main() -> int:
    """Command-line entry point. Returns 0 on success, 1 on any failure."""
    try:
        outcome = run_cleaning()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    if not outcome["passed"]:
        print("\nDay 2 FAILED validation. See the report for details.", file=sys.stderr)
        return 1
    print("\nDay 2 data cleaning completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
