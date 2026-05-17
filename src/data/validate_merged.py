"""
validate_merged.py
------------------
AquaGuard Phase 1B — Validate the merged real+synthetic dataset.

Hard gates (PASS/FAIL):
  - real_weather coverage >= 90%
  - row count within ±100 of expected (219,180)
  - 60 unique systems
  - no duplicate (system_id, date) pairs
  - required new columns present

Informational (logged but not gating):
  - NRE river flow coverage
  - confirmed BWA event count

Run from aquaguard/ directory:
    python src/data/validate_merged.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

from config import DATA_PROCESSED, ROOT

MERGED_PATH = DATA_PROCESSED / "aquaguard_merged.csv"
REPORT_PATH = ROOT / "data_merged_report.txt"

EXPECTED_ROWS = 219_180
EXPECTED_SYSTEMS = 60
REAL_WEATHER_THRESHOLD = 0.90
NEW_COLUMNS = ["real_weather", "real_river_flow", "bwa_confirmed"]


def _result(check: str, passed: bool, detail: str) -> dict:
    return {"check": check, "passed": bool(passed), "detail": detail}


def check_real_weather_coverage(df: pd.DataFrame) -> dict:
    pct = df["real_weather"].mean() * 100
    passed = (pct / 100) >= REAL_WEATHER_THRESHOLD
    return _result(
        "real_weather coverage >= 90%",
        passed,
        f"{pct:.1f}% of rows have real SILO weather",
    )


def check_row_count(df: pd.DataFrame, expected: int = EXPECTED_ROWS) -> dict:
    n = len(df)
    passed = abs(n - expected) <= 100
    return _result(
        f"Row count within ±100 of {expected:,}",
        passed,
        f"{n:,} rows",
    )


def check_system_count(df: pd.DataFrame) -> dict:
    n = df["system_id"].nunique()
    passed = n == EXPECTED_SYSTEMS
    return _result(
        f"Exactly {EXPECTED_SYSTEMS} systems",
        passed,
        f"{n} unique system_ids",
    )


def check_no_duplicates(df: pd.DataFrame) -> dict:
    dupes = df.duplicated(subset=["system_id", "date"]).sum()
    passed = dupes == 0
    return _result(
        "No duplicate (system_id, date) pairs",
        passed,
        f"{dupes:,} duplicates" if not passed else "no duplicates",
    )


def check_new_columns_present(df: pd.DataFrame) -> dict:
    missing = [c for c in NEW_COLUMNS if c not in df.columns]
    passed = len(missing) == 0
    return _result(
        "New columns present",
        passed,
        "all present" if passed else f"missing: {missing}",
    )


def build_report(df: pd.DataFrame) -> str:
    real_wx_pct = df["real_weather"].mean() * 100 if "real_weather" in df.columns else 0.0
    real_flow_pct = df["real_river_flow"].mean() * 100 if "real_river_flow" in df.columns else 0.0
    confirmed_bwa = int(df["bwa_confirmed"].sum()) if "bwa_confirmed" in df.columns else 0
    n_rows = len(df)
    n_cols = len(df.columns)

    lines = [
        "Phase 1B complete.",
        f"Real weather: {real_wx_pct:.1f}% of rows",
        f"Real river flow: {real_flow_pct:.1f}% of surface systems",
        f"Confirmed BWA events from PDFs: {confirmed_bwa}",
        f"Merged dataset: {n_rows:,} rows, {n_cols} columns",
        "Ready for Phase 2 — feature engineering.",
    ]
    return "\n".join(lines)


def run_validation(merged_path: Path = MERGED_PATH) -> bool:
    if not merged_path.exists():
        raise FileNotFoundError(
            f"Merged file not found: {merged_path}\n"
            "Run src/data/merge_real_data.py first."
        )

    print(f"Loading merged dataset ({merged_path})...")
    df = pd.read_csv(merged_path, parse_dates=["date"])
    print(f"  -> {len(df):,} rows x {len(df.columns)} columns\n")

    hard_checks = [
        check_real_weather_coverage(df),
        check_row_count(df),
        check_system_count(df),
        check_no_duplicates(df),
        check_new_columns_present(df),
    ]

    print("--- Hard Gate Checks ---")
    for r in hard_checks:
        tag = "[PASS]" if r["passed"] else "[FAIL]"
        print(f"{tag} {r['check']} — {r['detail']}")

    print("\n--- Informational ---")
    real_flow_pct = df["real_river_flow"].mean() * 100 if "real_river_flow" in df.columns else 0.0
    confirmed_bwa = int(df["bwa_confirmed"].sum()) if "bwa_confirmed" in df.columns else 0
    print(f"  NRE river flow coverage: {real_flow_pct:.1f}% of rows")
    print(f"  Confirmed BWA system-days: {confirmed_bwa:,}")

    n_passed = sum(1 for r in hard_checks if r["passed"])
    n_failed = len(hard_checks) - n_passed

    print(f"\n=== VALIDATION SUMMARY ===")
    print(f"Hard checks: {n_passed}/{len(hard_checks)} passed")
    if n_failed > 0:
        print("SOME CHECKS FAILED — see details above")

    report = build_report(df)
    print(f"\n{report}")

    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nReport saved to: {REPORT_PATH}")

    return n_failed == 0


if __name__ == "__main__":
    try:
        all_passed = run_validation()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    sys.exit(0 if all_passed else 1)
