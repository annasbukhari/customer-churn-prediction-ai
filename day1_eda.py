"""
Customer Churn Prediction AI - Day 1
Dataset Loading & Exploratory Data Analysis (EDA)

What this script does (Day 1 only):
    1. Loads the IBM Telco Customer Churn CSV (read-only, never modified).
    2. Prints a dataset overview (head, tail, shape, columns, dtypes, info).
    3. Runs a data quality analysis (missing values, duplicates, blank
       strings, data type problems, numerical vs categorical columns,
       unique values of important columns).
    4. Computes descriptive statistics and frequency distributions.
    5. Saves six EDA charts into the reports/ folder.
    6. Writes a structured text report to reports/day1_eda_report.txt.

What this script deliberately does NOT do (later phases):
    No cleaning, no imputation, no encoding, no scaling,
    no feature engineering, no model training.

Run from the project root:
    python day1_eda.py
"""

from __future__ import annotations

import io
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

# "Agg" is a non-interactive backend: charts are saved to files and no
# windows pop up. This makes the script safe to run from PyCharm,
# PowerShell, or automated tests.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration (all paths are built relative to this file with pathlib,
# so the script works no matter which folder you launch it from)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_DIR / "day1_eda_report.txt"

# Reference values published for this dataset. They are only used to
# CHECK the real file; every number in the report is computed from data.
EXPECTED_ROWS = 7043
EXPECTED_COLUMN_COUNT = 21
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

TARGET_COLUMN = "Churn"
IMPORTANT_COLUMNS = ["customerID", "TotalCharges", "MonthlyCharges", "tenure", "Churn"]

# File names of the six charts (saved inside reports/)
CHART_FILES = {
    "churn_distribution": "01_churn_distribution.png",
    "monthly_charges": "02_monthly_charges_histogram.png",
    "total_charges": "03_total_charges_histogram.png",
    "tenure": "04_tenure_histogram.png",
    "churn_by_contract": "05_churn_by_contract.png",
    "churn_by_internet": "06_churn_by_internet_service.png",
}

CHURN_PALETTE = {"No": "#4C72B0", "Yes": "#DD8452"}


def print_section(title: str) -> None:
    """Print a clearly visible section header in the console."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


# ---------------------------------------------------------------------------
# B. Dataset loading
# ---------------------------------------------------------------------------
def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the Telco churn CSV into a DataFrame without changing the file.

    Args:
        path: Location of the CSV file.

    Returns:
        A pandas DataFrame with the raw data exactly as stored in the CSV.

    Raises:
        FileNotFoundError: If the CSV file does not exist (with download help).
        ValueError: If the file exists but is empty or cannot be parsed.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "How to fix:\n"
            "  1. Download the dataset from "
            "https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
            "  2. Unzip it and copy 'WA_Fn-UseC_-Telco-Customer-Churn.csv'\n"
            f"     into the folder: {path.parent}\n"
            "  3. Run the script again from the project root: python day1_eda.py"
        )
    try:
        # Read only - pandas never writes back to the source file.
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The dataset file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"The dataset file could not be parsed as CSV: {path}") from exc


def get_info_text(df: pd.DataFrame) -> str:
    """Return the output of DataFrame.info() as a string (for printing/reporting)."""
    buffer = io.StringIO()
    df.info(buf=buffer)
    return buffer.getvalue()


def display_overview(df: pd.DataFrame) -> None:
    """Print head, tail, shape, column names, data types and info()."""
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print_section("FIRST 5 RECORDS  (df.head())")
        print(df.head())
        print_section("LAST 5 RECORDS  (df.tail())")
        print(df.tail())

    print_section("DATASET SHAPE  (df.shape)")
    print(f"Rows: {df.shape[0]:,}   Columns: {df.shape[1]}")

    print_section("COLUMN NAMES  (df.columns)")
    for i, col in enumerate(df.columns, start=1):
        print(f"{i:>2}. {col}")

    print_section("DATA TYPES  (df.dtypes)")
    print(df.dtypes.to_string())

    print_section("DATASET INFORMATION  (df.info())")
    print(get_info_text(df))


def validate_structure(df: pd.DataFrame) -> dict:
    """Compare the loaded data against the expected structure.

    Returns:
        Dictionary with the actual shape, whether it matches the expected
        shape, and any missing or unexpected column names.
    """
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "shape_matches": df.shape == (EXPECTED_ROWS, EXPECTED_COLUMN_COUNT),
        "missing_columns": missing_cols,
        "unexpected_columns": extra_cols,
    }


# ---------------------------------------------------------------------------
# C. Data quality analysis
# ---------------------------------------------------------------------------
def count_missing_values(df: pd.DataFrame) -> pd.Series:
    """Count real missing values (NaN / None) per column."""
    return df.isna().sum()


def count_blank_strings(df: pd.DataFrame) -> pd.Series:
    """Count text cells that are empty or contain only spaces, per column.

    pandas does NOT treat a cell containing " " as missing, so these blanks
    are invisible to isna(). We check every text column explicitly.
    """
    counts = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            counts[col] = 0
        else:
            counts[col] = int(df[col].astype(str).str.strip().eq("").sum())
    return pd.Series(counts, name="blank_strings")


def count_duplicates(df: pd.DataFrame) -> dict:
    """Count fully duplicated rows and duplicated customer IDs."""
    result = {"duplicate_rows": int(df.duplicated().sum())}
    if "customerID" in df.columns:
        result["duplicate_customer_ids"] = int(df["customerID"].duplicated().sum())
    return result


def get_column_types(df: pd.DataFrame) -> dict:
    """Split columns into numerical and categorical based on pandas dtype."""
    numerical = df.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in df.columns if c not in numerical]
    return {"numerical": numerical, "categorical": categorical}


def total_charges_as_numeric(df: pd.DataFrame) -> pd.Series:
    """Return a NUMERIC VIEW of TotalCharges for analysis only.

    This creates a new, separate Series. The DataFrame and the CSV are not
    changed. Values that cannot be read as numbers (the blank strings)
    become NaN in this view so that statistics and the histogram can be
    calculated. Proper cleaning is a Day 2 task.
    """
    return pd.to_numeric(df["TotalCharges"], errors="coerce")


def investigate_total_charges(df: pd.DataFrame) -> dict:
    """Investigate why TotalCharges is not loaded as a number."""
    col = df["TotalCharges"]
    stripped = col.astype(str).str.strip()
    blank_mask = stripped.eq("")
    numeric_view = total_charges_as_numeric(df)
    # Values that are neither blank nor convertible would indicate other bad data
    non_numeric_non_blank = int((numeric_view.isna() & ~blank_mask & col.notna()).sum())
    blank_rows = df.loc[blank_mask, ["customerID", "tenure", "MonthlyCharges", "Churn"]]
    return {
        "loaded_dtype": str(col.dtype),
        "is_numeric_dtype": bool(pd.api.types.is_numeric_dtype(col)),
        "blank_count": int(blank_mask.sum()),
        "blank_raw_values": sorted({repr(v) for v in col[blank_mask]}),
        "non_numeric_non_blank_count": non_numeric_non_blank,
        "convertible_count": int(numeric_view.notna().sum()),
        "blank_rows": blank_rows,
        "blank_rows_tenure_values": sorted(blank_rows["tenure"].unique().tolist()),
        "needs_type_correction": not pd.api.types.is_numeric_dtype(col),
    }


def find_dtype_issues(df: pd.DataFrame) -> list[str]:
    """List columns whose stored dtype does not match their real meaning."""
    issues = []
    if "TotalCharges" in df.columns and not pd.api.types.is_numeric_dtype(df["TotalCharges"]):
        issues.append(
            f"TotalCharges is stored as '{df['TotalCharges'].dtype}' (text) but represents "
            "money; it should be numeric (float)."
        )
    if "SeniorCitizen" in df.columns:
        values = sorted(df["SeniorCitizen"].dropna().unique().tolist())
        if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]) and set(values) <= {0, 1}:
            issues.append(
                f"SeniorCitizen is stored as '{df['SeniorCitizen'].dtype}' with values {values}; "
                "it is a Yes/No flag, so it behaves like a categorical feature even though "
                "pandas sees it as a number."
            )
    return issues


def unique_values_summary(df: pd.DataFrame, columns: list[str]) -> dict:
    """Number of unique values (and a small sample) for selected columns."""
    summary = {}
    for col in columns:
        if col not in df.columns:
            continue
        uniques = df[col].dropna().unique()
        summary[col] = {
            "n_unique": int(df[col].nunique(dropna=True)),
            "sample": [str(v) for v in uniques[:6]],
        }
    return summary


def analyze_data_quality(df: pd.DataFrame) -> dict:
    """Run every Day 1 data quality check and collect the results."""
    return {
        "missing": count_missing_values(df),
        "blank": count_blank_strings(df),
        "duplicates": count_duplicates(df),
        "column_types": get_column_types(df),
        "total_charges": investigate_total_charges(df),
        "dtype_issues": find_dtype_issues(df),
        "unique_important": unique_values_summary(df, IMPORTANT_COLUMNS),
        "unique_all": df.nunique(dropna=True),
    }


def display_data_quality(quality: dict) -> None:
    """Print the data quality results in a readable form."""
    print_section("MISSING VALUES PER COLUMN  (df.isna().sum())")
    print(quality["missing"].to_string())
    print(f"\nTotal missing (NaN) cells: {int(quality['missing'].sum())}")

    print_section("EMPTY / BLANK STRING VALUES PER COLUMN")
    blanks = quality["blank"]
    print(blanks[blanks > 0].to_string() if blanks.sum() else "No blank strings found.")
    print(f"\nTotal blank-string cells: {int(blanks.sum())}")

    print_section("DUPLICATE RECORDS")
    for key, value in quality["duplicates"].items():
        print(f"{key}: {value}")

    print_section("NUMERICAL vs CATEGORICAL COLUMNS (by pandas dtype)")
    types = quality["column_types"]
    print(f"Numerical ({len(types['numerical'])}): {types['numerical']}")
    print(f"Categorical ({len(types['categorical'])}): {types['categorical']}")

    print_section("TOTALCHARGES INVESTIGATION")
    tc = quality["total_charges"]
    print(f"Loaded dtype                 : {tc['loaded_dtype']}")
    print(f"Is numeric dtype?            : {tc['is_numeric_dtype']}")
    print(f"Blank string values          : {tc['blank_count']}  (raw values: {tc['blank_raw_values']})")
    print(f"Other non-numeric values     : {tc['non_numeric_non_blank_count']}")
    print(f"Values convertible to number : {tc['convertible_count']}")
    print(f"Tenure of rows with blanks   : {tc['blank_rows_tenure_values']}")
    print(f"Needs type correction?       : {tc['needs_type_correction']}")
    print("\nRows with blank TotalCharges:")
    print(tc["blank_rows"].to_string())

    print_section("INCORRECT / SUSPICIOUS DATA TYPES")
    for issue in quality["dtype_issues"] or ["None found."]:
        print(f"- {issue}")

    print_section("UNIQUE VALUES IN IMPORTANT COLUMNS")
    for col, info in quality["unique_important"].items():
        print(f"{col:<15} unique={info['n_unique']:<6} sample={info['sample']}")

    print_section("UNIQUE VALUE COUNT FOR EVERY COLUMN  (df.nunique())")
    print(quality["unique_all"].to_string())


# ---------------------------------------------------------------------------
# D. Statistical analysis
# ---------------------------------------------------------------------------
def numeric_analysis_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build a temporary frame of the continuous numeric features for statistics.

    Uses the numeric VIEW of TotalCharges (blanks excluded). The original
    DataFrame is not modified.
    """
    return pd.DataFrame(
        {
            "tenure": df["tenure"],
            "MonthlyCharges": df["MonthlyCharges"],
            "TotalCharges": total_charges_as_numeric(df),
        }
    )


def churn_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return churn counts and percentages."""
    counts = df[TARGET_COLUMN].value_counts()
    percents = df[TARGET_COLUMN].value_counts(normalize=True).mul(100).round(2)
    return pd.DataFrame({"count": counts, "percent": percents})


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn counts and churn rate (%) for each category of a column."""
    table = pd.crosstab(df[column], df[TARGET_COLUMN])
    table["total"] = table.sum(axis=1)
    table["churn_rate_%"] = (table.get("Yes", 0) / table["total"] * 100).round(2)
    return table.sort_values("churn_rate_%", ascending=False)


def tenure_buckets(df: pd.DataFrame) -> pd.Series:
    """Count customers per tenure range (in months) for the distribution summary."""
    bins = [-1, 12, 24, 36, 48, 60, 72]
    labels = ["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"]
    return pd.cut(df["tenure"], bins=bins, labels=labels).value_counts().sort_index()


def compute_statistics(df: pd.DataFrame) -> dict:
    """Compute all Day 1 descriptive statistics."""
    numeric = numeric_analysis_frame(df)
    categorical_cols = [
        c for c in get_column_types(df)["categorical"] if c not in ("customerID", "TotalCharges")
    ]
    # SeniorCitizen is a 0/1 flag, so its frequency table is also informative
    if "SeniorCitizen" in df.columns:
        categorical_cols.insert(1, "SeniorCitizen")

    frequencies = {col: df[col].value_counts() for col in categorical_cols}
    by_churn_median = numeric.groupby(df[TARGET_COLUMN]).median().round(2)

    return {
        "describe": numeric.describe().round(2),
        "skewness": numeric.skew().round(3),
        "frequencies": frequencies,
        "churn": churn_distribution(df),
        "tenure_buckets": tenure_buckets(df),
        "median_by_churn": by_churn_median,
        "churn_by_contract": churn_rate_by(df, "Contract"),
        "churn_by_internet": churn_rate_by(df, "InternetService"),
    }


def display_statistics(stats: dict) -> None:
    """Print the statistical analysis."""
    print_section("DESCRIPTIVE STATISTICS - NUMERICAL FEATURES  (describe())")
    print("Note: TotalCharges statistics exclude the blank values (numeric view only).")
    print(stats["describe"].to_string())
    print("\nSkewness (0 = symmetric, >0 = long right tail):")
    print(stats["skewness"].to_string())

    print_section("FREQUENCY DISTRIBUTION - CATEGORICAL FEATURES  (value_counts())")
    for col, counts in stats["frequencies"].items():
        print(f"\n{col}:")
        print(counts.to_string())

    print_section("CHURN DISTRIBUTION (TARGET VARIABLE)")
    print(stats["churn"].to_string())

    print_section("TENURE DISTRIBUTION (months)")
    print(stats["tenure_buckets"].to_string())

    print_section("MONTHLY & TOTAL CHARGES DISTRIBUTION")
    print(stats["describe"][["MonthlyCharges", "TotalCharges"]].to_string())

    print_section("MEDIAN OF NUMERICAL FEATURES BY CHURN")
    print(stats["median_by_churn"].to_string())

    print_section("CHURN BY CONTRACT")
    print(stats["churn_by_contract"].to_string())

    print_section("CHURN BY INTERNET SERVICE")
    print(stats["churn_by_internet"].to_string())


# ---------------------------------------------------------------------------
# E. Visualizations
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, output_dir: Path, key: str) -> Path:
    """Save a figure into output_dir and close it to free memory."""
    path = output_dir / CHART_FILES[key]
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_churn_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Chart 1: count plot of churned vs retained customers."""
    fig, ax = plt.subplots(figsize=(8, 6))
    order = ["No", "Yes"]
    sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, order=order,
                  palette=CHURN_PALETTE, legend=False, ax=ax)
    total = len(df)
    for container in ax.containers:
        labels = [f"{int(b.get_height()):,}\n({b.get_height() / total:.1%})" for b in container]
        ax.bar_label(container, labels=labels, padding=3, fontsize=11)
    ax.set_title("Customer Churn Distribution", fontsize=15, fontweight="bold")
    ax.set_xlabel("Churn (did the customer leave?)", fontsize=12)
    ax.set_ylabel("Number of Customers", fontsize=12)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    return _save(fig, output_dir, "churn_distribution")


def _histogram(values: pd.Series, churn: pd.Series, title: str, xlabel: str,
               bins: int, output_dir: Path, key: str) -> Path:
    """Shared helper: stacked histogram of a numeric feature split by churn."""
    data = pd.DataFrame({"value": values, "Churn": churn}).dropna()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(data=data, x="value", hue="Churn", hue_order=["No", "Yes"],
                 bins=bins, multiple="stack", palette=CHURN_PALETTE,
                 edgecolor="white", ax=ax)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Number of Customers", fontsize=12)
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("Churn")
    return _save(fig, output_dir, key)


def plot_monthly_charges(df: pd.DataFrame, output_dir: Path) -> Path:
    """Chart 2: histogram of MonthlyCharges."""
    return _histogram(df["MonthlyCharges"], df[TARGET_COLUMN],
                      "Distribution of Monthly Charges", "Monthly Charges (USD)",
                      30, output_dir, "monthly_charges")


def plot_total_charges(df: pd.DataFrame, output_dir: Path) -> Path:
    """Chart 3: histogram of TotalCharges (numeric view, blanks excluded)."""
    blanks = int(total_charges_as_numeric(df).isna().sum())
    return _histogram(total_charges_as_numeric(df), df[TARGET_COLUMN],
                      f"Distribution of Total Charges ({blanks} blank values excluded)",
                      "Total Charges (USD)", 30, output_dir, "total_charges")


def plot_tenure(df: pd.DataFrame, output_dir: Path) -> Path:
    """Chart 4: histogram of customer tenure in months."""
    return _histogram(df["tenure"], df[TARGET_COLUMN],
                      "Distribution of Customer Tenure", "Tenure (months with the company)",
                      36, output_dir, "tenure")


def _churn_by_category(df: pd.DataFrame, column: str, title: str, xlabel: str,
                       output_dir: Path, key: str, order: list[str] | None = None) -> Path:
    """Shared helper: grouped count plot of churn per category, with churn rate labels.

    If no order is given, categories are sorted by number of customers.
    """
    rates = churn_rate_by(df, column)
    if order is None or set(order) != set(rates.index):
        order = rates.sort_values("total", ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.countplot(data=df, x=column, hue=TARGET_COLUMN, order=order,
                  hue_order=["No", "Yes"], palette=CHURN_PALETTE, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:,.0f}", padding=2, fontsize=10)
    tick_labels = [f"{cat}\n(churn rate {rates.loc[cat, 'churn_rate_%']:.1f}%)" for cat in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(tick_labels, fontsize=11)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Number of Customers", fontsize=12)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    ax.legend(title="Churn", fontsize=11, title_fontsize=11)
    return _save(fig, output_dir, key)


def plot_churn_by_contract(df: pd.DataFrame, output_dir: Path) -> Path:
    """Chart 5: churn split by contract type."""
    return _churn_by_category(df, "Contract", "Churn Distribution by Contract Type",
                              "Contract Type", output_dir, "churn_by_contract",
                              order=["Month-to-month", "One year", "Two year"])


def plot_churn_by_internet(df: pd.DataFrame, output_dir: Path) -> Path:
    """Chart 6: churn split by internet service type."""
    return _churn_by_category(df, "InternetService", "Churn Distribution by Internet Service",
                              "Internet Service", output_dir, "churn_by_internet")


def create_visualizations(df: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> list[Path]:
    """Create and save all six Day 1 charts. Returns the saved file paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plotters = [
        plot_churn_distribution, plot_monthly_charges, plot_total_charges,
        plot_tenure, plot_churn_by_contract, plot_churn_by_internet,
    ]
    return [plot(df, output_dir) for plot in plotters]


# ---------------------------------------------------------------------------
# F. EDA report
# ---------------------------------------------------------------------------
def build_report(df: pd.DataFrame, structure: dict, quality: dict, stats: dict,
                 chart_paths: list[Path]) -> str:
    """Build the full text report. Every number comes from the data."""
    tc = quality["total_charges"]
    churn = stats["churn"]
    contract = stats["churn_by_contract"]
    internet = stats["churn_by_internet"]
    med = stats["median_by_churn"]
    desc = stats["describe"]
    skew = stats["skewness"]
    buckets = stats["tenure_buckets"]
    types = quality["column_types"]
    blanks = quality["blank"]
    sep = "=" * 78
    sub = "-" * 78

    def block(title: str) -> str:
        return f"\n{sep}\n{title}\n{sep}\n"

    lines: list[str] = []
    add = lines.append

    add(sep)
    add("CUSTOMER CHURN PREDICTION AI - DAY 1 EDA REPORT")
    add(sep)
    add(f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}")
    add(f"Dataset   : {DATASET_PATH.name}")
    add(f"Python    : {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__}")
    add("Scope     : Day 1 only (loading + EDA). The original CSV was read, never modified.")
    add("")
    add("HOW TO READ THIS REPORT")
    add("  [FINDING]    = computed directly from the data by day1_eda.py")
    add("  [ASSUMPTION] = interpretation or hypothesis, NOT proven by Day 1 analysis")

    add(block("1. DATASET OVERVIEW"))
    add(f"[FINDING] Records (rows)  : {structure['rows']:,}")
    add(f"[FINDING] Columns         : {structure['columns']}")
    add(f"[FINDING] Matches expected shape ({EXPECTED_ROWS:,} x {EXPECTED_COLUMN_COUNT}): "
        f"{'Yes' if structure['shape_matches'] else 'No'}")
    add(f"[FINDING] Missing expected columns   : {structure['missing_columns'] or 'None'}")
    add(f"[FINDING] Unexpected extra columns   : {structure['unexpected_columns'] or 'None'}")
    add(f"[FINDING] Target variable            : {TARGET_COLUMN}")
    add("\nColumns and data types as loaded:")
    for col in df.columns:
        add(f"  {col:<18} {str(df[col].dtype)}")

    add(block("2. DATA QUALITY FINDINGS"))
    add("2.1 Missing values (NaN)")
    add(f"[FINDING] Total NaN cells: {int(quality['missing'].sum())}")
    missing_nonzero = quality["missing"][quality["missing"] > 0]
    add("  Columns with NaN: " + (", ".join(f"{c}={v}" for c, v in missing_nonzero.items())
                                  if len(missing_nonzero) else "None"))
    add("\n2.2 Empty / blank string values (hidden missing values)")
    add(f"[FINDING] Total blank-string cells: {int(blanks.sum())}")
    for col, val in blanks[blanks > 0].items():
        add(f"  {col}: {val} blank value(s)")
    add("\n2.3 Duplicate records")
    add(f"[FINDING] Fully duplicated rows   : {quality['duplicates']['duplicate_rows']}")
    add(f"[FINDING] Duplicated customerIDs  : {quality['duplicates'].get('duplicate_customer_ids', 'n/a')}")
    add("\n2.4 TotalCharges investigation")
    add(f"[FINDING] Loaded dtype: '{tc['loaded_dtype']}' (numeric dtype: {tc['is_numeric_dtype']})")
    add(f"[FINDING] Blank values: {tc['blank_count']} (raw content: {', '.join(tc['blank_raw_values']) or 'none'})")
    add(f"[FINDING] Other non-numeric values: {tc['non_numeric_non_blank_count']}")
    add(f"[FINDING] Values that convert to numbers: {tc['convertible_count']:,}")
    add(f"[FINDING] Tenure of the rows with blank TotalCharges: {tc['blank_rows_tenure_values']}")
    add(f"[FINDING] Data type needs correction: {'Yes' if tc['needs_type_correction'] else 'No'}")
    add("[ASSUMPTION] The blanks probably belong to brand-new customers (tenure 0) who have "
        "not been billed yet. This is consistent with the data but not confirmed by the source.")
    add("  Rows affected:")
    for row in tc["blank_rows"].itertuples(index=True):
        add(f"    index={row.Index:<5} customerID={row.customerID}  tenure={row.tenure}  "
            f"MonthlyCharges={row.MonthlyCharges}  Churn={row.Churn}")
    add("  Day 1 action: none (no cleaning). Conversion/handling is planned for Day 2.")
    add("\n2.5 Incorrect / suspicious data types")
    for issue in quality["dtype_issues"] or ["None found."]:
        add(f"[FINDING] {issue}")
    add("\n2.6 Unique values in important columns")
    for col, info in quality["unique_important"].items():
        add(f"[FINDING] {col:<15} unique={info['n_unique']:<6} e.g. {info['sample'][:4]}")
    if "customerID" in quality["unique_important"]:
        is_unique = quality["unique_important"]["customerID"]["n_unique"] == structure["rows"]
        add(f"[FINDING] customerID is unique for every row: {'Yes' if is_unique else 'No'} "
            "(it is an identifier, not a predictive feature).")

    add(block("3. NUMERICAL FEATURE SUMMARY"))
    add(f"Numerical columns by pandas dtype ({len(types['numerical'])}): {types['numerical']}")
    add("Continuous numeric features analysed: tenure, MonthlyCharges, TotalCharges "
        "(TotalCharges via a temporary numeric view, blanks excluded)\n")
    add(desc.to_string())
    add("\nSkewness:")
    add(skew.to_string())
    add("\nTenure distribution (months):")
    for label, count in buckets.items():
        add(f"  {label:>6} months : {count:>5,} customers ({count / structure['rows']:.1%})")

    add(block("4. CATEGORICAL FEATURE SUMMARY"))
    add(f"Categorical columns by pandas dtype ({len(types['categorical'])}): {types['categorical']}")
    add("(customerID = identifier; TotalCharges = numeric stored as text; "
        "SeniorCitizen = 0/1 flag stored as integer)\n")
    for col, counts in stats["frequencies"].items():
        parts = ", ".join(f"{k}={v:,} ({v / structure['rows']:.1%})" for k, v in counts.items())
        add(f"  {col}: {parts}")

    add(block("5. CHURN DISTRIBUTION (TARGET)"))
    for label, row in churn.iterrows():
        add(f"[FINDING] Churn={label}: {int(row['count']):,} customers ({row['percent']:.2f}%)")
    yes_pct = float(churn.loc["Yes", "percent"]) if "Yes" in churn.index else float("nan")
    add(f"[FINDING] The classes are imbalanced: about {yes_pct:.1f}% churned vs "
        f"{100 - yes_pct:.1f}% stayed.")
    add("[ASSUMPTION] Accuracy alone will be a misleading metric for a later model; "
        "precision/recall/F1 should be considered (decided in a later phase).")

    add(block("6. OBSERVATIONS FROM VISUALIZATIONS"))
    add("Charts saved:")
    for p in chart_paths:
        add(f"  reports/{Path(p).name}")
    add("")
    add("6.1 Churn by Contract (chart 05)")
    for cat, row in contract.iterrows():
        add(f"[FINDING] {cat:<15} customers={int(row['total']):>5,}  churn rate={row['churn_rate_%']:.2f}%")
    add("6.2 Churn by Internet Service (chart 06)")
    for cat, row in internet.iterrows():
        add(f"[FINDING] {cat:<15} customers={int(row['total']):>5,}  churn rate={row['churn_rate_%']:.2f}%")
    add("6.3 Tenure, Monthly and Total Charges (charts 02-04) - medians by churn group")
    add(med.to_string())
    if {"Yes", "No"} <= set(med.index):
        add(f"[FINDING] Median tenure: churned={med.loc['Yes', 'tenure']} vs "
            f"stayed={med.loc['No', 'tenure']} months.")
        add(f"[FINDING] Median MonthlyCharges: churned={med.loc['Yes', 'MonthlyCharges']} vs "
            f"stayed={med.loc['No', 'MonthlyCharges']} USD.")
        add(f"[FINDING] Median TotalCharges: churned={med.loc['Yes', 'TotalCharges']} vs "
            f"stayed={med.loc['No', 'TotalCharges']} USD.")
    add(f"[FINDING] TotalCharges skewness = {skew['TotalCharges']} (right-skewed: many small "
        "totals, few large ones).")
    add("\nInterpretations (to be tested later, not proven here):")
    add("[ASSUMPTION] Contract type and tenure look like strong churn signals; "
        "short, flexible contracts appear riskier.")
    add("[ASSUMPTION] Higher monthly charges may contribute to churn (e.g. price sensitivity), "
        "but correlation is not causation.")
    add("[ASSUMPTION] TotalCharges is largely driven by tenure x MonthlyCharges, so it may be "
        "redundant with those features. Not verified on Day 1.")

    add(block("7. LIMITATIONS & NEXT STEPS"))
    add("- Day 1 is descriptive only. No cleaning, encoding, scaling, feature engineering "
        "or modelling was performed.")
    add("- The original CSV was not modified.")
    add("- Open items for Day 2 (pending approval): decide how to handle the blank "
        "TotalCharges values and convert the column to numeric.")
    add(f"\n{sub}\nEnd of report\n{sub}")
    return "\n".join(lines) + "\n"


def save_report(text: str, path: Path = REPORT_PATH) -> Path:
    """Write the report text to disk (UTF-8)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_eda(dataset_path: Path = DATASET_PATH, reports_dir: Path = REPORTS_DIR,
            verbose: bool = True) -> dict:
    """Run the complete Day 1 pipeline and return all results."""
    df = load_dataset(dataset_path)
    structure = validate_structure(df)
    quality = analyze_data_quality(df)
    stats = compute_statistics(df)

    if verbose:
        display_overview(df)
        print_section("STRUCTURE CHECK")
        print(f"Expected {EXPECTED_ROWS:,} x {EXPECTED_COLUMN_COUNT}, "
              f"actual {structure['rows']:,} x {structure['columns']} -> "
              f"{'MATCH' if structure['shape_matches'] else 'MISMATCH'}")
        print(f"Missing expected columns: {structure['missing_columns'] or 'None'}")
        display_data_quality(quality)
        display_statistics(stats)

    chart_paths = create_visualizations(df, reports_dir)
    report_text = build_report(df, structure, quality, stats, chart_paths)
    report_path = save_report(report_text, Path(reports_dir) / REPORT_PATH.name)

    if verbose:
        print_section("OUTPUT FILES")
        for p in chart_paths:
            print(f"Chart saved : {p}")
        print(f"Report saved: {report_path}")

    return {"df": df, "structure": structure, "quality": quality, "stats": stats,
            "charts": chart_paths, "report": report_path}


def main() -> int:
    """Command-line entry point. Returns a process exit code."""
    try:
        run_eda()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print("\nDay 1 EDA completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
