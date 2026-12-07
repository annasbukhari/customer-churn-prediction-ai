"""
Focused tests for Day 2 (data cleaning and validation).

Run from the project root:
    python -m pytest -v

The small DataFrames built in the "logic" tests are tiny hand-made inputs
used only to check one function. They are not dataset records.
Tests on the real dataset are skipped (not failed) if the CSV is missing.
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

from src import preprocessing as pp  # noqa: E402

requires_dataset = pytest.mark.skipif(
    not pp.RAW_DATA_PATH.is_file(), reason="Telco CSV not found in dataset/"
)

# Day 1 files that Day 2 must never change
DAY1_FILES = [
    "day1_eda.py",
    "tests/test_day1_eda.py",
    "reports/01_churn_distribution.png",
    "reports/02_monthly_charges_histogram.png",
    "reports/03_total_charges_histogram.png",
    "reports/04_tenure_histogram.png",
    "reports/05_churn_by_contract.png",
    "reports/06_churn_by_internet_service.png",
    "reports/day1_eda_report.txt",
    "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "requirements.txt",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tiny_frame() -> pd.DataFrame:
    """A 4-row hand-made table shaped like the dataset's key columns."""
    return pd.DataFrame({
        "customerID": ["A-1", "B-2", "C-3", "D-4"],
        "tenure": [0, 5, 10, 0],
        "MonthlyCharges": [20.0, 30.0, 40.0, 50.0],
        "TotalCharges": [" ", "150.5", "400", ""],
        "Churn": ["No", "Yes", "No", "No"],
    })


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pp.load_raw_dataset()


@pytest.fixture(scope="module")
def result(raw):
    return pp.clean_dataset(raw, "zero")


# --- Logic tests: blank TotalCharges strategies ------------------------------
def test_strategy_zero_fills_only_blank_cells():
    out, affected = pp.handle_blank_total_charges(_tiny_frame(), "zero")
    assert list(affected["customerID"]) == ["A-1", "D-4"]
    assert list(out["TotalCharges"]) == ["0.0", "150.5", "400", "0.0"]


def test_strategy_drop_removes_only_blank_rows():
    out, _ = pp.handle_blank_total_charges(_tiny_frame(), "drop")
    assert list(out["customerID"]) == ["B-2", "C-3"]


def test_strategy_monthly_copies_monthly_charges():
    out, _ = pp.handle_blank_total_charges(_tiny_frame(), "monthly")
    assert list(pd.to_numeric(out["TotalCharges"])) == [20.0, 150.5, 400.0, 50.0]


def test_unknown_strategy_raises_clear_error():
    with pytest.raises(ValueError, match="Unknown BLANK_TOTALCHARGES_STRATEGY"):
        pp.handle_blank_total_charges(_tiny_frame(), "median")


def test_default_strategy_is_zero():
    assert pp.BLANK_TOTALCHARGES_STRATEGY == "zero"


# --- Logic tests: conversion, trimming, immutability -------------------------
def test_convert_raises_on_non_numeric_text():
    bad = pd.DataFrame({"TotalCharges": ["10.5", "abc"]})
    with pytest.raises(ValueError, match="not a number"):
        pp.convert_total_charges(bad)


def test_convert_gives_float64():
    out = pp.convert_total_charges(pd.DataFrame({"TotalCharges": ["10.5", "0.0"]}))
    assert out["TotalCharges"].dtype == np.float64


def test_strip_whitespace_trims_and_counts():
    df = pd.DataFrame({"a": ["  Yes ", "No"], "n": [1, 2]})
    out, changed = pp.strip_whitespace(df)
    assert list(out["a"]) == ["Yes", "No"]
    assert changed == 1


def test_cleaning_functions_do_not_modify_input():
    df = _tiny_frame()
    before = df.copy()
    pp.strip_whitespace(df)
    pp.handle_blank_total_charges(df, "zero")
    pp.apply_dtype_schema(df.assign(TotalCharges=[0.0, 150.5, 400.0, 0.0]))
    pd.testing.assert_frame_equal(df, before)


# --- Logic tests: the validator catches problems -----------------------------
def _failed_rules(cleaned, raw):
    return {r.number for r in pp.validate_cleaned(cleaned, raw, "zero") if not r.passed}


@requires_dataset
def test_validator_catches_nan(raw, result):
    bad = result.cleaned.copy()
    bad.loc[5, "MonthlyCharges"] = np.nan
    assert 2 in _failed_rules(bad, raw)


@requires_dataset
def test_validator_catches_duplicate_id(raw, result):
    bad = result.cleaned.copy()
    bad.loc[1, "customerID"] = bad.loc[0, "customerID"]
    assert 7 in _failed_rules(bad, raw)


@requires_dataset
def test_validator_catches_negative_total_charges(raw, result):
    bad = result.cleaned.copy()
    bad.loc[3, "TotalCharges"] = -1.0
    assert 5 in _failed_rules(bad, raw)


@requires_dataset
def test_validator_catches_wrong_dtype(raw, result):
    bad = result.cleaned.copy()
    bad["TotalCharges"] = bad["TotalCharges"].astype(str)
    assert 4 in _failed_rules(bad, raw)


@requires_dataset
def test_validator_catches_new_label(raw, result):
    bad = result.cleaned.copy()
    bad["Contract"] = bad["Contract"].cat.add_categories(["Three year"])
    bad.loc[0, "Contract"] = "Three year"
    assert 8 in _failed_rules(bad, raw)


# --- Real dataset tests ------------------------------------------------------
@requires_dataset
def test_full_cleaning_passes_all_rules(raw, result):
    rules = pp.validate_cleaned(result.cleaned, raw, "zero")
    assert result.cleaned.shape == (7043, 21)
    assert [r.number for r in rules if not r.passed] == []


@requires_dataset
def test_total_charges_numeric_with_11_zeros_at_tenure_0(raw, result):
    tc = result.cleaned["TotalCharges"]
    blank_in_raw = raw["TotalCharges"].astype(str).str.strip().eq("")
    assert tc.dtype == np.float64
    assert tc.isna().sum() == 0
    assert int(blank_in_raw.sum()) == 11
    assert (tc[blank_in_raw] == 0.0).all()
    assert (result.cleaned.loc[blank_in_raw, "tenure"] == 0).all()
    assert int((tc == 0).sum()) == 11


@requires_dataset
def test_other_cells_equal_raw(raw, result):
    blank_in_raw = raw["TotalCharges"].astype(str).str.strip().eq("")
    cleaned = result.cleaned
    for col in raw.columns:
        if col == "TotalCharges":
            a = pd.to_numeric(raw.loc[~blank_in_raw, col]).to_numpy()
            b = cleaned.loc[~blank_in_raw, col].to_numpy()
        else:
            a = raw[col].astype(str).to_numpy()
            b = cleaned[col].astype(str).to_numpy()
        assert (a == b).all(), col


@requires_dataset
def test_senior_citizen_is_category_with_original_values(result):
    col = result.cleaned["SeniorCitizen"]
    assert isinstance(col.dtype, pd.CategoricalDtype)
    assert set(col.cat.categories) == {0, 1}


@requires_dataset
def test_saved_csv_round_trip(result, tmp_path):
    path = pp.save_cleaned_dataset(result.cleaned, tmp_path / "cleaned.csv")
    reloaded = pp.load_cleaned_dataset(path)
    pd.testing.assert_frame_equal(reloaded, result.cleaned, check_categorical=False)
    assert all(str(reloaded[c].dtype) == str(result.cleaned[c].dtype) for c in reloaded.columns)


def test_save_refuses_raw_path(tmp_path):
    fake_raw = tmp_path / "raw.csv"
    fake_raw.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing"):
        pp.save_cleaned_dataset(pd.DataFrame({"a": [2]}), fake_raw, raw_path=fake_raw)
    assert fake_raw.read_text(encoding="utf-8") == "a\n1\n"


# --- Script + protection tests -----------------------------------------------
@requires_dataset
def test_script_runs_from_root_and_protects_day1_and_raw():
    before = {f: _sha(PROJECT_ROOT / f) for f in DAY1_FILES if (PROJECT_ROOT / f).is_file()}
    completed = subprocess.run(
        [sys.executable, "day2_preprocessing.py"], cwd=PROJECT_ROOT,
        capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Day 2 data cleaning completed successfully." in completed.stdout
    assert pp.PROCESSED_DATA_PATH.is_file()
    assert pp.CLEANING_REPORT_PATH.is_file()
    report = pp.CLEANING_REPORT_PATH.read_text(encoding="utf-8")
    assert "ALL 10 VALIDATION RULES PASSED" in report
    assert "DATASET-SPECIFIC" in report and "NOT a confirmed fact" in report
    after = {f: _sha(PROJECT_ROOT / f) for f in before}
    assert after == before
