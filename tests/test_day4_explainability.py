"""
Tests for Day 4 (model explainability and business intelligence).

Run from the project root:
    python -m pytest -v

The Day 4 pipeline runs once per session (module fixture) with fewer shuffles
(n_repeats=3) and writes into a temporary folder, so the project's own Day 4
outputs are not overwritten by the fixture. It reads the approved Day 3 model
without changing it. One test runs the real script from the project root and
checks that Day 1-3 files, the model and the raw CSV are unchanged.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import day4_explain  # noqa: E402
from src import explainability as ex  # noqa: E402
from src import model_training as mt  # noqa: E402
from src import preprocessing as pp  # noqa: E402

RAW_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

requires_model = pytest.mark.skipif(
    not (mt.BEST_MODEL_PATH.is_file() and pp.PROCESSED_DATA_PATH.is_file()),
    reason="Run day2_preprocessing.py and day3_train.py first",
)

# Day 1-3 files that Day 4 must not change
EARLIER_FILES = [
    "day1_eda.py", "day2_preprocessing.py", "day3_train.py",
    "src/__init__.py", "src/preprocessing.py", "src/model_training.py",
    "tests/test_day1_eda.py", "tests/test_day2_preprocessing.py", "tests/test_day3_model_training.py",
    "requirements.txt",
    "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv", "dataset/processed/telco_churn_cleaned.csv",
    "models/best_model.joblib", "models/best_model_metadata.json",
    "outputs/day3_model_comparison.csv", "outputs/roc_curve_comparison.png",
    "outputs/model_comparison.png", "reports/day3_model_comparison.txt",
    "reports/day2_cleaning_report.txt", "reports/day1_eda_report.txt",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def model_hash_before():
    return _sha(mt.BEST_MODEL_PATH)


@pytest.fixture(scope="module")
def run(tmp_path_factory, model_hash_before):
    out = tmp_path_factory.mktemp("day4")
    ctx = day4_explain.run_explainability(
        importance_csv=out / "imp.csv", chart_path=out / "imp.png",
        segments_csv=out / "seg.csv", report_path=out / "report.md",
        n_repeats=3, verbose=False,
    )
    return ctx | {"tmp": out}


@pytest.fixture(scope="module")
def test_set():
    return ex.load_day3_test_set()


# --- Model -------------------------------------------------------------------
@requires_model
def test_saved_model_loads():
    model = ex.load_model(mt.BEST_MODEL_PATH)
    assert isinstance(model, Pipeline)
    assert list(model.feature_names_in_) == ex.MODEL_FEATURES


@requires_model
def test_test_set_matches_day3(test_set):
    df, X_test, y_test = test_set
    assert (len(X_test), int(y_test.sum())) == (1409, 374)
    assert "customerID" not in X_test.columns


@requires_model
def test_baseline_score_matches_day3_report(run):
    day3 = pd.read_csv(PROJECT_ROOT / "outputs" / "day3_model_comparison.csv")
    rf = day3.loc[day3["recommended"]].iloc[0]
    assert run["baseline"] == pytest.approx(rf["test_roc_auc"], abs=1e-4)


# --- Permutation importance --------------------------------------------------
@requires_model
def test_permutation_importance_runs_with_valid_output(run):
    imp = run["importance"]
    assert len(imp) == 19
    assert set(imp["feature"]) == set(ex.MODEL_FEATURES)
    assert imp["feature"].is_unique
    assert np.isfinite(imp["importance_mean"]).all()
    assert (imp["importance_std"] >= 0).all()
    assert set(imp["feature_type"]) == {"numerical", "categorical"}


@requires_model
def test_importance_sorted_descending_with_ranks(run):
    imp = run["importance"]
    assert imp["importance_mean"].is_monotonic_decreasing
    assert list(imp["rank"]) == list(range(1, 20))


@requires_model
def test_importance_is_reproducible(test_set):
    _, X_test, y_test = test_set
    model = ex.load_model(mt.BEST_MODEL_PATH)
    X, y = X_test.iloc[:400], y_test.iloc[:400]
    a = ex.compute_permutation_importance(model, X, y, n_repeats=2)
    b = ex.compute_permutation_importance(model, X, y, n_repeats=2)
    pd.testing.assert_frame_equal(a, b)


@requires_model
def test_shuffling_contract_hurts_the_score(run):
    imp = run["importance"].set_index("feature")
    assert imp.loc["Contract", "importance_mean"] > 0


# --- Invalid inputs ------------------------------------------------------------
@requires_model
def test_empty_input_raises(test_set):
    _, X_test, y_test = test_set
    model = ex.load_model(mt.BEST_MODEL_PATH)
    with pytest.raises(ValueError, match="Empty input"):
        ex.compute_permutation_importance(model, X_test.iloc[:0], y_test.iloc[:0])


@requires_model
def test_mismatched_lengths_raise(test_set):
    _, X_test, y_test = test_set
    with pytest.raises(ValueError, match="rows"):
        ex.validate_inputs(X_test.iloc[:10], y_test.iloc[:9])


@requires_model
def test_missing_feature_column_raises(test_set):
    _, X_test, y_test = test_set
    with pytest.raises(ValueError, match="missing model feature columns"):
        ex.validate_inputs(X_test.drop(columns=["Contract"]), y_test)


@requires_model
def test_single_class_target_raises(test_set):
    _, X_test, y_test = test_set
    only_churners = y_test[y_test == 1]
    with pytest.raises(ValueError, match="both classes"):
        ex.validate_inputs(X_test.loc[only_churners.index], only_churners)


@requires_model
def test_invalid_n_repeats_raises(test_set):
    _, X_test, y_test = test_set
    model = ex.load_model(mt.BEST_MODEL_PATH)
    with pytest.raises(ValueError, match="n_repeats"):
        ex.compute_permutation_importance(model, X_test, y_test, n_repeats=0)


def test_plot_rejects_empty_table(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        ex.plot_importance(pd.DataFrame(columns=["feature", "feature_type",
                                                 "importance_mean", "importance_std"]),
                           tmp_path / "x.png")


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ex.load_model(tmp_path / "no_model.joblib")


# --- Segment analysis ----------------------------------------------------------
@requires_model
def test_segment_group_sizes_add_up(run, test_set):
    df, X_test, _ = test_set
    seg = run["segments"]
    for _, g in seg.groupby("segment"):
        assert g["n_full"].sum() == len(df)
        assert g["n_test"].sum() == len(X_test)
    assert seg[["churn_rate_full", "churn_rate_test", "mean_predicted_prob_test"]].apply(
        lambda c: c.between(0, 1)).all().all()


@requires_model
def test_segment_analysis_does_not_modify_data(test_set):
    df, X_test, y_test = test_set
    before_df, before_x = df.copy(), X_test.copy()
    ex.segment_analysis(df, X_test, y_test, np.full(len(X_test), 0.5))
    pd.testing.assert_frame_equal(df, before_df)
    pd.testing.assert_frame_equal(X_test, before_x)
    assert "tenure_band" not in df.columns


# --- Outputs -------------------------------------------------------------------
@requires_model
def test_output_files_generated(run):
    out = run["tmp"]
    for name in ["imp.csv", "imp.png", "seg.csv", "report.md"]:
        assert (out / name).is_file() and (out / name).stat().st_size > 0, name
    assert (out / "imp.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    saved = pd.read_csv(out / "imp.csv")
    assert list(saved["feature"]) == list(run["importance"]["feature"])
    report = (out / "report.md").read_text(encoding="utf-8")
    for text in ["not causation", "## 3. Feature importance results", "## 7. Limitations",
                 "[IDEA]", "[FINDING]"]:
        assert text in report, text


# --- Protection ----------------------------------------------------------------
@requires_model
def test_model_not_overwritten_and_raw_unchanged(run, model_hash_before):
    assert run["model_hash_before"] == run["model_hash_after"] == model_hash_before
    assert _sha(mt.BEST_MODEL_PATH) == model_hash_before
    assert run["raw_hash_before"] == run["raw_hash_after"] == RAW_SHA256


@requires_model
def test_script_runs_from_root_and_keeps_day1_to_day3_unchanged():
    before = {f: _sha(PROJECT_ROOT / f) for f in EARLIER_FILES if (PROJECT_ROOT / f).is_file()}
    completed = subprocess.run([sys.executable, "day4_explain.py"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, completed.stderr
    assert "Day 4 explainability completed successfully." in completed.stdout
    for p in [ex.IMPORTANCE_CSV_PATH, ex.IMPORTANCE_CHART_PATH, ex.SEGMENTS_CSV_PATH,
              ex.EXPLAIN_REPORT_PATH]:
        assert p.is_file()
    assert {f: _sha(PROJECT_ROOT / f) for f in before} == before
    assert _sha(pp.RAW_DATA_PATH) == RAW_SHA256
