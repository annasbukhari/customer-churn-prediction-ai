"""
Customer Churn Prediction AI - Day 6
Run the FULL Day 1-6 regression suite in a disposable temporary copy.

Why: the historical test files (Days 1-5) each re-run their day's script, which
rewrites that day's outputs; the Day 3 test re-trains the model and saves
models/best_model.joblib again. Running them inside the real project would
overwrite approved files. This script never runs them there.

What it does:
    1. Records the SHA-256 of every file in the real project (before).
    2. Copies the project to a new temporary folder (skipping .venv, caches).
    3. Runs pytest in the copy. The Day 6 tests run FIRST, while the copy still
       holds the approved model, then the Day 1-5 tests.
    4. Saves the full pytest output and a summary report to a results folder
       OUTSIDE the project, and checks the files were written.
    5. Re-hashes the real project (after) and confirms nothing changed.
    6. Only then deletes the temporary copy (unless --keep-temp).

Usage (PowerShell, project root, .venv active):
    python day6_isolated_regression.py
    python day6_isolated_regression.py --results-dir "C:\\Customer Churn AI\\day6_regression_results"

Exit code: 0 if every test passed and the real project is unchanged, otherwise 1.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_NAME = PROJECT_ROOT.name
DEFAULT_RESULTS_DIR = PROJECT_ROOT.parent / "day6_regression_results"

SKIP_DIRS = {".venv", "venv", "__pycache__", ".pytest_cache", ".idea", ".git"}
MODEL_RELPATH = "models/best_model.joblib"
APPROVED_MODEL_SHA256 = "b9d330ca10d6c73f26f7e1fde3106312ac9bdd9dc31f711a89be6d4daed0f397"

TEST_ORDER = [
    "tests/test_day6_dashboard.py",       # first: needs the approved model untouched
    "tests/test_day1_eda.py",
    "tests/test_day2_preprocessing.py",
    "tests/test_day3_model_training.py",
    "tests/test_day4_explainability.py",
    "tests/test_day5_prediction.py",
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _skipped(rel: Path) -> bool:
    return any(part in SKIP_DIRS for part in rel.parts)


def manifest(root: Path) -> dict[str, str]:
    """SHA-256 of every file under root (relative posix path -> hash), caches excluded."""
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_file() and not _skipped(rel):
            out[rel.as_posix()] = sha256_of(path)
    return out


def copy_project(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*SKIP_DIRS))


def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def compare(before: dict, after: dict) -> list[str]:
    problems = []
    for rel in sorted(set(before) | set(after)):
        if rel not in after:
            problems.append(f"deleted: {rel}")
        elif rel not in before:
            problems.append(f"added: {rel}")
        elif before[rel] != after[rel]:
            problems.append(f"changed: {rel}")
    return problems


def summary_line(output: str) -> str:
    lines = [l for l in output.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        if " passed" in line or " failed" in line or " error" in line:
            return line.strip("= ").strip()
    return lines[-1] if lines else "(no output)"


def run(results_root: Path, keep_temp: bool = False, python: str = sys.executable) -> int:
    if is_inside(results_root, PROJECT_ROOT):
        print(f"ERROR: results folder must be outside the project: {results_root}", file=sys.stderr)
        return 1
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = results_root / f"run_{stamp}"
    results_dir.mkdir(parents=True, exist_ok=False)
    output_path = results_dir / "full_regression_pytest_output.txt"
    report_path = results_dir / "full_regression_report.md"

    print(f"Project: {PROJECT_ROOT}")
    print("Hashing the real project (before)...")
    before = manifest(PROJECT_ROOT)

    temp_parent = Path(tempfile.mkdtemp(prefix="churn_day6_regression_"))
    copy_dir = temp_parent / PROJECT_NAME
    print(f"Copying to disposable folder: {copy_dir}")
    copy_project(PROJECT_ROOT, copy_dir)
    copy_before = manifest(copy_dir)
    if copy_before != before:
        print("ERROR: the temporary copy does not match the project.", file=sys.stderr)
        return 1

    tests = [t for t in TEST_ORDER if (copy_dir / t).is_file()]
    cmd = [python, "-m", "pytest", "-v", "-p", "no:cacheprovider", *tests]
    print("Running in the copy:", " ".join(cmd))
    completed = subprocess.run(cmd, cwd=copy_dir, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
    output = completed.stdout + ("\n--- stderr ---\n" + completed.stderr if completed.stderr else "")
    output_path.write_text(output, encoding="utf-8")

    copy_after = manifest(copy_dir)
    copy_model_sha = copy_after.get(MODEL_RELPATH, "missing")
    changed_in_copy = compare(copy_before, copy_after)

    print("Hashing the real project (after)...")
    after = manifest(PROJECT_ROOT)
    project_changes = compare(before, after)

    tests_ok = completed.returncode == 0
    project_ok = not project_changes
    lines = [
        "# Day 6 full regression (isolated copy)",
        "",
        f"- Date: {datetime.now().isoformat(timespec='seconds')}",
        f"- Python: {platform.python_version()} on {platform.system()} {platform.release()}",
        f"- Real project: {PROJECT_ROOT}",
        f"- Temporary copy: {copy_dir} ({'kept' if keep_temp else 'deleted after this report'})",
        f"- Test order: {', '.join(tests)}",
        f"- pytest exit code: {completed.returncode}",
        f"- pytest summary: {summary_line(completed.stdout)}",
        f"- Real project files hashed: {len(before)}; unchanged after the run: "
        f"{'YES' if project_ok else 'NO'}",
        "",
        "## Files the historical tests rewrote inside the temporary copy",
        "",
        *([f"- {c}" for c in changed_in_copy] or ["- none"]),
        "",
        f"Model in the copy after the run: {copy_model_sha} "
        f"({'same as approved' if copy_model_sha == APPROVED_MODEL_SHA256 else 'DIFFERENT from approved: the Day 3 test re-trained it in the copy only'})",
        "",
        "## Real project",
        "",
        *([f"- {c}" for c in project_changes] or ["- No file was added, changed or deleted."]),
        "",
        f"Full pytest output: {output_path.name}",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    saved = output_path.is_file() and report_path.is_file() \
        and output_path.read_text(encoding="utf-8") == output
    if saved and not keep_temp:
        shutil.rmtree(temp_parent)
    elif not saved:
        print(f"WARNING: results could not be confirmed; temporary copy kept at {copy_dir}",
              file=sys.stderr)

    print(f"pytest: {summary_line(completed.stdout)}")
    print(f"Real project unchanged: {'YES' if project_ok else 'NO'}")
    for change in project_changes:
        print(f"  {change}")
    print(f"Results saved outside the project: {results_dir}")
    return 0 if (tests_ok and project_ok and saved) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full Day 1-6 regression in a temporary copy.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                        help=f"folder outside the project for results (default: {DEFAULT_RESULTS_DIR})")
    parser.add_argument("--keep-temp", action="store_true", help="keep the temporary copy")
    args = parser.parse_args(argv)
    return run(args.results_dir, keep_temp=args.keep_temp)


if __name__ == "__main__":
    sys.exit(main())
