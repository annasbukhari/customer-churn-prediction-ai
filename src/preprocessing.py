"""
Customer Churn Prediction AI - Day 2 preprocessing module.

Reusable functions for:
    - loading the raw CSV (read-only),
    - cleaning a COPY of the data (trim spaces, handle the blank
      TotalCharges values, convert TotalCharges to a number),
    - applying one data type schema (DTYPE_SCHEMA),
    - validating the cleaned data against explicit rules,
    - saving and re-loading the cleaned CSV.

Every cleaning function returns a NEW DataFrame and never changes its
input. The raw CSV file is never written to.

Out of scope for Day 2 (later phases): encoding, scaling, feature
engineering, dropping customerID, train/test split, modelling.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (pathlib, relative to the project root = parent of src/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "telco_churn_cleaned.csv"
CLEANING_REPORT_PATH = PROJECT_ROOT / "reports" / "day2_cleaning_report.txt"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# How to handle blank TotalCharges values:
#   "zero"    -> fill with 0.00 and keep every row   (approved choice, Option A)
#   "drop"    -> remove the rows with a blank value
#   "monthly" -> fill with that customer's MonthlyCharges
#
# ASSUMPTION: "zero" is based on the pattern observed in THIS dataset
# (all blank rows have tenure 0, and TotalCharges ~= tenure x MonthlyCharges
# elsewhere). It is not a confirmed fact about the billing system.
BLANK_TOTALCHARGES_STRATEGY = "zero"
VALID_STRATEGIES = ("zero", "drop", "monthly")

EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

# Label columns. SeniorCitizen keeps its 0/1 values but is treated as a
# category on Day 2. NOTE for later ML preprocessing: SeniorCitizen must be
# handled explicitly (it is already 0/1, unlike the Yes/No text columns),
# so it must not be accidentally scaled as a continuous number or encoded twice.
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "Churn",
]

# One place that says which type every column must have after cleaning.
DTYPE_SCHEMA: dict[str, str] = {
    "customerID": "string",
    "tenure": "int64",
    "MonthlyCharges": "float64",
    "TotalCharges": "float64",
    **{col: "category" for col in CATEGORICAL_COLUMNS},
}

TENURE_RANGE = (0, 72)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file (changes if any byte changes)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold text (not numbers, not already categorical)."""
    return [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and not isinstance(df[c].dtype, pd.CategoricalDtype)
    ]


def _blank_mask(series: pd.Series) -> pd.Series:
    """True where a value is empty or only spaces."""
    return series.astype(str).str.strip().eq("")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV exactly as stored (read-only).

    Raises:
        FileNotFoundError: if the CSV is missing (with download help).
        ValueError: if the file is empty or not valid CSV.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at: {path}\n"
            "Download it from https://www.kaggle.com/datasets/blastchar/telco-customer-churn,\n"
            f"unzip it and place 'WA_Fn-UseC_-Telco-Customer-Churn.csv' in: {path.parent}"
        )
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The dataset file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"The dataset file could not be parsed as CSV: {path}") from exc


# ---------------------------------------------------------------------------
# Cleaning steps (each returns a NEW DataFrame)
# ---------------------------------------------------------------------------
def strip_whitespace(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove spaces at the start/end of every text value.

    Returns:
        (cleaned copy, number of cells whose value changed)
    """
    out = df.copy()
    changed = 0
    for col in _text_columns(out):
        stripped = out[col].str.strip()
        changed += int((stripped != out[col]).fillna(False).sum())
        out[col] = stripped
    return out, changed


def handle_blank_total_charges(
    df: pd.DataFrame, strategy: str = BLANK_TOTALCHARGES_STRATEGY
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Handle empty TotalCharges values with the chosen strategy.

    Args:
        df: data (TotalCharges still as text).
        strategy: "zero", "drop" or "monthly" (see BLANK_TOTALCHARGES_STRATEGY).

    Returns:
        (cleaned copy, table of the affected rows as they were before the fix)

    Raises:
        ValueError: for an unknown strategy name.
    """
    if strategy not in VALID_STRATEGIES:
        raise ValueError(
            f"Unknown BLANK_TOTALCHARGES_STRATEGY '{strategy}'. Use one of: {VALID_STRATEGIES}"
        )
    out = df.copy()
    blank = _blank_mask(out["TotalCharges"]) | out["TotalCharges"].isna()
    affected = out.loc[blank, ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].copy()

    if strategy == "drop":
        out = out.loc[~blank].copy()
    else:
        # Work on a text/object view so mixing filled values with existing text is safe
        tc = out["TotalCharges"].astype(object)
        if strategy == "zero":
            tc[blank] = "0.0"
        else:  # "monthly"
            tc[blank] = out.loc[blank, "MonthlyCharges"].astype(str)
        out["TotalCharges"] = tc
    return out, affected


def convert_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convert TotalCharges to float64.

    errors="raise" means any value that is not a number stops the run with a
    clear error, instead of silently turning into NaN.
    """
    out = df.copy()
    try:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="raise").astype("float64")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"TotalCharges contains a value that is not a number: {exc}") from exc
    return out


def apply_dtype_schema(df: pd.DataFrame, schema: dict[str, str] = DTYPE_SCHEMA) -> pd.DataFrame:
    """Give every column the type defined in DTYPE_SCHEMA (values unchanged)."""
    out = df.copy()
    for col, kind in schema.items():
        if col in out.columns:
            out[col] = out[col].astype(kind)
    return out


@dataclass
class CleaningResult:
    """Everything produced by clean_dataset()."""

    cleaned: pd.DataFrame
    strategy: str
    whitespace_cells_changed: int
    affected_rows: pd.DataFrame
    dtypes_before: pd.Series
    dtypes_after: pd.Series
    notes: list[str] = field(default_factory=list)


def clean_dataset(raw: pd.DataFrame, strategy: str = BLANK_TOTALCHARGES_STRATEGY) -> CleaningResult:
    """Run all Day 2 cleaning steps on a copy of the raw data."""
    dtypes_before = raw.dtypes.astype(str)
    step1, ws_changed = strip_whitespace(raw)
    step2, affected = handle_blank_total_charges(step1, strategy)
    # Show the affected values exactly as they are in the raw file (before trimming)
    affected["TotalCharges"] = raw.loc[affected.index, "TotalCharges"]
    step3 = convert_total_charges(step2)
    cleaned = apply_dtype_schema(step3)
    return CleaningResult(
        cleaned=cleaned,
        strategy=strategy,
        whitespace_cells_changed=ws_changed,
        affected_rows=affected,
        dtypes_before=dtypes_before,
        dtypes_after=cleaned.dtypes.astype(str),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _dtype_matches(series: pd.Series, kind: str) -> bool:
    """Check a column's dtype against a DTYPE_SCHEMA entry."""
    if kind == "category":
        return isinstance(series.dtype, pd.CategoricalDtype)
    if kind == "string":
        return isinstance(series.dtype, pd.StringDtype)
    return series.dtype == np.dtype(kind)


@dataclass
class RuleResult:
    """Outcome of one validation rule."""

    number: int
    name: str
    passed: bool
    detail: str


def validate_cleaned(cleaned: pd.DataFrame, raw: pd.DataFrame,
                     strategy: str = BLANK_TOTALCHARGES_STRATEGY) -> list[RuleResult]:
    """Check the cleaned data against the 9 data rules (rule 10, the raw
    file fingerprint, is checked by the runner because it needs the file).

    Each rule is a small function returning (passed, detail). If a rule
    cannot even be evaluated (for example a column has the wrong type and
    the comparison crashes), that rule is reported as FAIL instead of
    stopping the whole validation.

    Returns:
        One RuleResult per rule. Clean data = every result passed.
    """
    raw_blank = _blank_mask(raw["TotalCharges"]) | raw["TotalCharges"].isna()
    n_blank = int(raw_blank.sum())
    raw_kept = raw.loc[~raw_blank] if strategy == "drop" else raw

    def rule_shape():
        expected_rows = len(raw_kept)
        ok = (cleaned.shape == (expected_rows, len(raw.columns))
              and list(cleaned.columns) == list(raw.columns))
        return ok, (f"{cleaned.shape[0]:,} rows x {cleaned.shape[1]} columns "
                    f"(expected {expected_rows:,} x {len(raw.columns)})")

    def rule_no_nan():
        n_nan = int(cleaned.isna().sum().sum())
        return n_nan == 0, f"{n_nan} NaN cells"

    def rule_no_blank():
        n = sum(int(_blank_mask(cleaned[c]).sum()) for c in cleaned.columns
                if not pd.api.types.is_numeric_dtype(cleaned[c]))
        return n == 0, f"{n} blank cells"

    def rule_dtypes():
        wrong = [f"{c}={cleaned[c].dtype}" for c, k in DTYPE_SCHEMA.items()
                 if c in cleaned.columns and not _dtype_matches(cleaned[c], k)]
        return not wrong, "all match" if not wrong else "wrong: " + ", ".join(wrong)

    def rule_ranges():
        lo, hi = TENURE_RANGE
        problems = []
        if not cleaned["tenure"].between(lo, hi).all():
            problems.append("tenure outside 0-72")
        if not (cleaned["MonthlyCharges"] > 0).all():
            problems.append("MonthlyCharges <= 0")
        if not (cleaned["TotalCharges"] >= 0).all():
            problems.append("TotalCharges < 0")
        return not problems, ("tenure 0-72, MonthlyCharges > 0, TotalCharges >= 0"
                              if not problems else "; ".join(problems))

    def rule_tenure_zero():
        # Dataset-specific check of this cleaning step, NOT a universal business rule
        tenure0 = cleaned["tenure"] == 0
        if strategy == "zero":
            ok = bool((cleaned.loc[tenure0, "TotalCharges"] == 0).all()
                      and (cleaned.loc[~tenure0, "TotalCharges"] > 0).all())
            return ok, (f"{int(tenure0.sum())} rows with tenure 0 all have TotalCharges 0.00; "
                        "all other rows > 0")
        return bool((cleaned["TotalCharges"] > 0).all()), "TotalCharges > 0 for every row"

    def rule_ids():
        ok = (cleaned["customerID"].is_unique
              and set(cleaned["customerID"].astype(str)) == set(raw_kept["customerID"]))
        return ok, f"{cleaned['customerID'].nunique():,} unique IDs of {len(cleaned):,} rows"

    def rule_labels():
        changed = [col for col in CATEGORICAL_COLUMNS
                   if set(raw_kept[col].astype(str).str.strip()) != set(cleaned[col].astype(str))]
        churn_ok = set(cleaned["Churn"].astype(str)) == {"Yes", "No"}
        ok = not changed and churn_ok
        return ok, ("no new or missing labels" if ok
                    else f"changed: {changed}, Churn only Yes/No: {churn_ok}")

    def rule_unchanged():
        raw_idx = raw_kept.set_index("customerID")
        new_idx = cleaned.assign(customerID=cleaned["customerID"].astype(str)).set_index("customerID")
        new_idx = new_idx.loc[raw_idx.index]
        diffs = 0
        for col in raw_idx.columns:
            if col == "TotalCharges":
                keep = ~(_blank_mask(raw_idx[col]) | raw_idx[col].isna())
                a = pd.to_numeric(raw_idx.loc[keep, col]).to_numpy()
                b = new_idx.loc[keep, col].astype("float64").to_numpy()
            elif pd.api.types.is_numeric_dtype(raw_idx[col]):
                a = raw_idx[col].to_numpy()
                b = new_idx[col].astype(raw_idx[col].dtype).to_numpy()
            else:
                a = raw_idx[col].astype(str).str.strip().to_numpy()
                b = new_idx[col].astype(str).to_numpy()
            diffs += int((a != b).sum())
        fixed = 0 if strategy == "drop" else n_blank
        return diffs == 0, f"{diffs} unintended changes; {fixed} TotalCharges cells intentionally filled"

    rules = [
        (1, "Shape, column names and order", rule_shape),
        (2, "No NaN in any column", rule_no_nan),
        (3, "No blank text in any column", rule_no_blank),
        (4, "Every column has its DTYPE_SCHEMA type", rule_dtypes),
        (5, "Value ranges", rule_ranges),
        (6, "TotalCharges vs tenure (dataset-specific rule)", rule_tenure_zero),
        (7, "customerID unique, same IDs as raw", rule_ids),
        (8, "Same label values as raw; Churn only Yes/No", rule_labels),
        (9, "Every cell outside the fixed cells equals raw", rule_unchanged),
    ]
    results = []
    for number, name, check in rules:
        try:
            passed, detail = check()
        except Exception as exc:  # a rule that cannot be evaluated counts as failed
            passed, detail = False, f"could not be checked: {type(exc).__name__}: {exc}"
        results.append(RuleResult(number, name, bool(passed), detail))
    return results


# ---------------------------------------------------------------------------
# Saving / loading the cleaned data
# ---------------------------------------------------------------------------
def save_cleaned_dataset(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH,
                         raw_path: Path = RAW_DATA_PATH) -> Path:
    """Save the cleaned data as CSV. Refuses to overwrite the raw CSV."""
    path = Path(path)
    if path.resolve() == Path(raw_path).resolve():
        raise ValueError("Refusing to write cleaned data over the raw CSV.")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_cleaned_dataset(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Read the cleaned CSV and re-apply DTYPE_SCHEMA (CSV files do not store types)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found at: {path}\nRun: python day2_preprocessing.py"
        )
    return apply_dtype_schema(pd.read_csv(path))


def total_to_expected_ratio(df: pd.DataFrame) -> pd.Series:
    """TotalCharges / (tenure x MonthlyCharges) for tenure > 0 (information only)."""
    keep = df["tenure"] > 0
    return df.loc[keep, "TotalCharges"] / (df.loc[keep, "tenure"] * df.loc[keep, "MonthlyCharges"])
