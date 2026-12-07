"""
Focused tests for Day 1 (dataset loading + EDA).

Run from the project root:
    python -m pytest -v

Tests marked "real data" use the actual Telco CSV in dataset/ and are
skipped (not failed) if the file is missing. The small DataFrames built
inside some tests are tiny hand-made test inputs used only to check that
a function counts correctly; they are not part of the dataset.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import day1_eda as eda  # noqa: E402

requires_dataset = pytest.mark.skipif(
    not eda.DATASET_PATH.is_file(), reason="Telco CSV not found in dataset/"
)


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    """Load the real dataset once for all tests in this module."""
    return eda.load_dataset()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Loading -----------------------------------------------------------------
@requires_dataset
def test_csv_loads_successfully(df):
    assert isinstance(df, pd.DataFrame)
    assert not df.empty


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle.com"):
        eda.load_dataset(tmp_path / "does_not_exist.csv")


def test_empty_file_raises_value_error(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        eda.load_dataset(empty)


# --- Structure ---------------------------------------------------------------
@requires_dataset
def test_expected_columns_exist(df):
    missing = [c for c in eda.EXPECTED_COLUMNS if c not in df.columns]
    assert missing == []


@requires_dataset
def test_dimensions_checked_against_actual_data(df):
    structure = eda.validate_structure(df)
    # The check must report the real shape, not a hardcoded one
    assert (structure["rows"], structure["columns"]) == df.shape
    assert structure["shape_matches"] == (df.shape == (7043, 21))
    assert df.shape == (7043, 21)


# --- TotalCharges ------------------------------------------------------------
@requires_dataset
def test_total_charges_dtype_investigated(df):
    tc = eda.investigate_total_charges(df)
    independent_blank_count = int(df["TotalCharges"].astype(str).str.strip().eq("").sum())
    assert tc["is_numeric_dtype"] is False
    assert tc["needs_type_correction"] is True
    assert tc["blank_count"] == independent_blank_count
    assert tc["blank_count"] > 0
    assert tc["non_numeric_non_blank_count"] == 0
    assert tc["convertible_count"] + tc["blank_count"] == len(df)


@requires_dataset
def test_analysis_does_not_modify_dataframe(df):
    before = df.copy()
    eda.analyze_data_quality(df)
    eda.compute_statistics(df)
    pd.testing.assert_frame_equal(df, before)


# --- Missing values / duplicates (logic checks on tiny inputs) ---------------
def test_missing_values_correctly_identified():
    sample = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", None, "z"], "c": [1, 2, 3]})
    result = eda.count_missing_values(sample)
    assert result.to_dict() == {"a": 1, "b": 1, "c": 0}


def test_blank_strings_correctly_identified():
    sample = pd.DataFrame({"t": ["10.5", " ", "", "7"], "n": [1, 2, 3, 4]})
    result = eda.count_blank_strings(sample)
    assert result["t"] == 2
    assert result["n"] == 0


def test_duplicates_correctly_identified():
    sample = pd.DataFrame({"customerID": ["A", "B", "A", "C"], "v": [1, 2, 1, 3]})
    result = eda.count_duplicates(sample)
    assert result["duplicate_rows"] == 1
    assert result["duplicate_customer_ids"] == 1


@requires_dataset
def test_real_data_missing_and_duplicates_match_pandas(df):
    quality = eda.analyze_data_quality(df)
    assert int(quality["missing"].sum()) == int(df.isna().sum().sum())
    assert quality["duplicates"]["duplicate_rows"] == int(df.duplicated().sum())
    assert quality["duplicates"]["duplicate_customer_ids"] == int(df["customerID"].duplicated().sum())


@requires_dataset
def test_churn_distribution_sums_to_total(df):
    churn = eda.churn_distribution(df)
    assert set(churn.index) == {"Yes", "No"}
    assert int(churn["count"].sum()) == len(df)
    assert churn["percent"].sum() == pytest.approx(100, abs=0.05)


# --- Outputs -----------------------------------------------------------------
@requires_dataset
def test_all_six_charts_generated(df, tmp_path):
    paths = eda.create_visualizations(df, tmp_path)
    assert len(paths) == 6
    for p in paths:
        assert p.is_file() and p.stat().st_size > 0
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@requires_dataset
def test_eda_report_generated(tmp_path):
    results = eda.run_eda(reports_dir=tmp_path, verbose=False)
    report = results["report"]
    assert report.is_file()
    text = report.read_text(encoding="utf-8")
    for heading in ["DATASET OVERVIEW", "DATA QUALITY FINDINGS", "NUMERICAL FEATURE SUMMARY",
                    "CATEGORICAL FEATURE SUMMARY", "CHURN DISTRIBUTION",
                    "OBSERVATIONS FROM VISUALIZATIONS", "[FINDING]", "[ASSUMPTION]"]:
        assert heading in text


@requires_dataset
def test_script_runs_from_project_root_and_keeps_csv_unchanged():
    hash_before = _sha256(eda.DATASET_PATH)
    completed = subprocess.run(
        [sys.executable, "day1_eda.py"], cwd=PROJECT_ROOT,
        capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Day 1 EDA completed successfully." in completed.stdout
    assert (PROJECT_ROOT / "reports" / "day1_eda_report.txt").is_file()
    for name in eda.CHART_FILES.values():
        assert (PROJECT_ROOT / "reports" / name).is_file()
    assert _sha256(eda.DATASET_PATH) == hash_before
