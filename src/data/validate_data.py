"""
validate_data.py
----------------
AquaGuard Phase 1 – Data Validation Script

Loads the synthetic TasWater CSVs and runs a comprehensive suite of
schema, completeness, value-range, and statistical checks.

Run from the aquaguard/ directory:
    python src/data/validate_data.py
"""

import sys
import io
from pathlib import Path
from typing import Any

# Allow imports from the aquaguard/ root (where config.py lives)
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

# ---------------------------------------------------------------------------
# Config import – fall back gracefully if config.py is not present yet
# ---------------------------------------------------------------------------
try:
    import config  # type: ignore
    ROOT: Path = config.ROOT
    DAILY_CSV: Path = config.DAILY_CSV if hasattr(config, "DAILY_CSV") else ROOT / "data" / "raw" / "synthetic_taswater_daily.csv"
    SYSTEMS_CSV: Path = config.SYSTEMS_CSV if hasattr(config, "SYSTEMS_CSV") else ROOT / "data" / "raw" / "synthetic_taswater_systems.csv"
except ModuleNotFoundError:
    ROOT = Path(__file__).parent.parent.parent
    DAILY_CSV = ROOT / "data" / "raw" / "synthetic_taswater_daily.csv"
    SYSTEMS_CSV = ROOT / "data" / "raw" / "synthetic_taswater_systems.csv"

REPORT_PATH: Path = ROOT / "data_summary_report.txt"

# ---------------------------------------------------------------------------
# Expected schema
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS: list[str] = [
    "system_id", "system_name", "region", "date",
    "year", "month", "day_of_year",
    "season", "is_summer", "is_winter",
    "rainfall_mm", "max_temp_c", "min_temp_c",
    "rainfall_3day_mm", "rainfall_7day_mm", "rainfall_14day_mm", "rainfall_30day_mm",
    "river_flow_ml_day", "turbidity_ntu",
    "chlorine_residual_mg_l", "ph_level", "ecoli_cfu_100ml",
    "population", "catchment_type", "system_age_years", "treatment_type",
    "infra_score", "bwa_next_7d", "risk_score_latent",
]

NUMERIC_COLUMNS: list[str] = [
    "year", "month", "day_of_year",
    "is_summer", "is_winter",
    "rainfall_mm", "max_temp_c", "min_temp_c",
    "rainfall_3day_mm", "rainfall_7day_mm", "rainfall_14day_mm", "rainfall_30day_mm",
    "river_flow_ml_day", "turbidity_ntu",
    "chlorine_residual_mg_l", "ph_level", "ecoli_cfu_100ml",
    "population", "system_age_years",
    "infra_score", "bwa_next_7d", "risk_score_latent",
]

# Columns excluded from the feature-correlation analysis
CORR_EXCLUDE: set[str] = {
    "bwa_next_7d", "risk_score_latent", "bwa_issued",
    "year", "month", "day_of_year",
    "season", "is_summer", "is_winter", "population",
}


# ---------------------------------------------------------------------------
# Tee writer – captures output for the report file while echoing to stdout
# ---------------------------------------------------------------------------
class _Tee(io.StringIO):
    """Write to both an internal buffer and the real stdout."""

    def __init__(self, real_stdout: Any) -> None:
        super().__init__()
        self._real = real_stdout

    def write(self, s: str) -> int:  # type: ignore[override]
        self._real.write(s)
        return super().write(s)

    def flush(self) -> None:
        self._real.flush()
        super().flush()


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def load_daily_csv(path: Path) -> pd.DataFrame:
    """Load the daily observations CSV with a progress message."""
    print(f"Loading daily CSV ({path})...")
    df = pd.read_csv(path, low_memory=False)
    print(f"  -> loaded {len(df):,} rows x {len(df.columns)} columns")
    return df


def load_systems_csv(path: Path) -> pd.DataFrame:
    """Load the systems metadata CSV."""
    df = pd.read_csv(path)
    print(f"Loaded systems CSV ({path}): {len(df)} systems")
    return df


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------
Result = dict[str, Any]  # {"check": str, "passed": bool, "detail": str}


def _result(check: str, passed: bool, detail: str) -> Result:
    return {"check": check, "passed": passed, "detail": detail}


def _print_result(r: Result) -> None:
    tag = "[PASS]" if r["passed"] else "[FAIL]"
    print(f"{tag} {r['check']} — {r['detail']}")


# ---------------------------------------------------------------------------
# Schema checks
# ---------------------------------------------------------------------------
def check_expected_columns(df: pd.DataFrame) -> Result:
    """All expected columns are present in the daily CSV."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    passed = len(missing) == 0
    detail = "all present" if passed else f"missing: {missing}"
    return _result("Expected columns present", passed, detail)


def check_no_extra_columns(df: pd.DataFrame) -> Result:
    """No unexpected columns in the daily CSV."""
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    passed = len(extra) == 0
    detail = "none extra" if passed else f"extra: {extra}"
    return _result("No unexpected columns", passed, detail)


def check_date_parseable(df: pd.DataFrame) -> Result:
    """date column is parseable as datetime."""
    try:
        pd.to_datetime(df["date"], errors="raise")
        return _result("date column parseable", True, "OK")
    except Exception as exc:  # noqa: BLE001
        return _result("date column parseable", False, str(exc))


def check_numeric_dtypes(df: pd.DataFrame) -> Result:
    """Numeric columns have a numeric dtype."""
    bad = [c for c in NUMERIC_COLUMNS if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
    passed = len(bad) == 0
    detail = "all numeric" if passed else f"non-numeric: {bad}"
    return _result("Numeric columns are numeric dtype", passed, detail)


# ---------------------------------------------------------------------------
# Completeness checks
# ---------------------------------------------------------------------------
def check_row_count(df: pd.DataFrame) -> Result:
    """Row count is between 200,000 and 250,000 (60 systems x ~3,653 days)."""
    n = len(df)
    passed = 200_000 <= n <= 250_000
    detail = f"{n:,} rows"
    return _result("Row count 200K–250K", passed, detail)


def check_system_count(df: pd.DataFrame) -> Result:
    """Exactly 60 unique systems present."""
    n = df["system_id"].nunique()
    passed = n == 60
    detail = f"{n} unique system_ids"
    return _result("All 60 systems present", passed, detail)


def check_no_duplicate_pairs(df: pd.DataFrame) -> Result:
    """No duplicate (system_id, date) pairs."""
    dupes = df.duplicated(subset=["system_id", "date"]).sum()
    passed = dupes == 0
    detail = f"{dupes:,} duplicates" if not passed else "no duplicates"
    return _result("No duplicate (system_id, date) pairs", passed, detail)


def check_date_range(df: pd.DataFrame) -> Result:
    """Date range is exactly 2015-01-01 to 2024-12-31 for all systems."""
    dates = pd.to_datetime(df["date"])
    actual_min = dates.min()
    actual_max = dates.max()
    expected_min = pd.Timestamp("2015-01-01")
    expected_max = pd.Timestamp("2024-12-31")
    passed = actual_min == expected_min and actual_max == expected_max
    detail = f"min={actual_min.date()}, max={actual_max.date()}"
    return _result("Date range 2015-01-01 to 2024-12-31", passed, detail)


# ---------------------------------------------------------------------------
# Value-range checks
# ---------------------------------------------------------------------------
def _range_check(
    df: pd.DataFrame, col: str, lo: float, hi: float, allow_nan: bool = False
) -> Result:
    """Generic inclusive range check."""
    series = df[col].dropna() if allow_nan else df[col]
    out_of_range = ((series < lo) | (series > hi)).sum()
    passed = out_of_range == 0
    nan_count = df[col].isna().sum()
    nan_note = f", {nan_count:,} NaN" if allow_nan and nan_count else ""
    detail = f"all in [{lo}, {hi}]{nan_note}" if passed else f"{out_of_range:,} values outside [{lo}, {hi}]"
    return _result(f"{col} range [{lo}, {hi}]", passed, detail)


def check_bwa_binary(df: pd.DataFrame) -> Result:
    """bwa_next_7d contains only 0 or 1, no NaN."""
    nan_count = df["bwa_next_7d"].isna().sum()
    bad_values = (~df["bwa_next_7d"].isin([0, 1])).sum()
    passed = nan_count == 0 and bad_values == 0
    detail = "binary 0/1, no NaN" if passed else f"{nan_count} NaN, {bad_values} non-binary values"
    return _result("bwa_next_7d binary 0/1 no NaN", passed, detail)


# ---------------------------------------------------------------------------
# Statistical checks
# ---------------------------------------------------------------------------
def check_global_bwa_rate(df: pd.DataFrame) -> Result:
    """Global BWA positive rate is between 2.0% and 4.0%."""
    rate = df["bwa_next_7d"].mean() * 100
    passed = 2.0 <= rate <= 4.0
    detail = f"{rate:.2f}%"
    return _result("Global BWA rate 2%–4%", passed, detail)


def check_no_zero_bwa_systems(df: pd.DataFrame) -> Result:
    """No system has 0 BWA events."""
    system_totals = df.groupby("system_id")["bwa_next_7d"].sum()
    zero_systems = (system_totals == 0).sum()
    passed = zero_systems == 0
    detail = f"{zero_systems} systems with 0 BWA events" if not passed else "all systems have >= 1 BWA event"
    return _result("No system with 0 BWA events", passed, detail)


def check_max_bwa_rate(df: pd.DataFrame) -> Result:
    """No system has BWA rate > 15%."""
    system_rates = df.groupby("system_id")["bwa_next_7d"].mean() * 100
    over = (system_rates > 15.0).sum()
    passed = over == 0
    max_rate = system_rates.max()
    detail = f"max system rate: {max_rate:.2f}%" if passed else f"{over} systems exceed 15% (max: {max_rate:.2f}%)"
    return _result("No system BWA rate > 15%", passed, detail)


def check_turbidity_correlation(df: pd.DataFrame) -> Result:
    """Correlation between turbidity_ntu and bwa_next_7d > 0.15."""
    corr = df[["turbidity_ntu", "bwa_next_7d"]].corr().iloc[0, 1]
    passed = corr > 0.15
    detail = f"corr = {corr:.4f}"
    return _result("turbidity_ntu vs bwa_next_7d corr > 0.15", passed, detail)


def check_chlorine_correlation(df: pd.DataFrame) -> Result:
    """Correlation between chlorine_residual_mg_l and bwa_next_7d < -0.10."""
    corr = df[["chlorine_residual_mg_l", "bwa_next_7d"]].corr().iloc[0, 1]
    passed = corr < -0.10
    detail = f"corr = {corr:.4f}"
    return _result("chlorine_residual_mg_l vs bwa_next_7d corr < -0.10", passed, detail)


def check_surface_vs_groundwater_turbidity(df: pd.DataFrame) -> Result:
    """Surface catchment systems have higher mean turbidity than groundwater systems."""
    surface_mask = df["catchment_type"].str.lower() == "surface"
    ground_mask = df["catchment_type"].str.lower() == "groundwater"
    mean_surface = df.loc[surface_mask, "turbidity_ntu"].mean()
    mean_ground = df.loc[ground_mask, "turbidity_ntu"].mean()
    passed = mean_surface > mean_ground
    detail = f"surface={mean_surface:.2f} NTU, groundwater={mean_ground:.2f} NTU"
    return _result("Surface turbidity > groundwater turbidity", passed, detail)


# ---------------------------------------------------------------------------
# Per-system BWA rates table
# ---------------------------------------------------------------------------
def print_bwa_rates_table(df: pd.DataFrame) -> None:
    """Print a formatted per-system BWA rates table sorted descending."""
    print("\n=== Per-System BWA Rates (sorted descending) ===")
    # Keep one row per system for metadata
    meta = df.drop_duplicates(subset="system_id")[["system_id", "system_name", "region"]].copy()
    agg = df.groupby("system_id")["bwa_next_7d"].agg(
        bwa_rate="mean", total_bwa_events="sum"
    ).reset_index()
    table = meta.merge(agg, on="system_id").sort_values("bwa_rate", ascending=False)

    # Header
    print(
        f"{'system_id':<12} {'system_name':<35} {'region':<20} {'bwa_rate':>10} {'total_bwa_events':>18}"
    )
    print("-" * 100)
    for _, row in table.iterrows():
        rate_str = f"{row['bwa_rate'] * 100:.2f}%"
        print(
            f"{row['system_id']:<12} {str(row['system_name']):<35} {str(row['region']):<20}"
            f" {rate_str:>10} {int(row['total_bwa_events']):>18,}"
        )


# ---------------------------------------------------------------------------
# Feature correlations
# ---------------------------------------------------------------------------
def print_top_correlations(df: pd.DataFrame) -> None:
    """Print the top 5 positively and negatively correlated features with bwa_next_7d."""
    print("\n=== Top Correlations with bwa_next_7d ===")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in CORR_EXCLUDE]

    subset = df[feature_cols + ["bwa_next_7d"]]
    corr_series = subset.corr()["bwa_next_7d"].drop("bwa_next_7d").sort_values(ascending=False)

    print("\nTop 5 positive:")
    for feat, corr in corr_series.head(5).items():
        print(f"  {feat}: {corr:.4f}")

    print("\nTop 5 negative:")
    for feat, corr in corr_series.tail(5).sort_values().items():
        print(f"  {feat}: {corr:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_validation() -> bool:
    """Run all validation checks and return True if all pass."""

    # Verify CSVs exist
    for path in (DAILY_CSV, SYSTEMS_CSV):
        if not path.exists():
            print(f"ERROR: CSV not found: {path}")
            print("Run src/data/generate_data.py first to create the synthetic dataset.")
            sys.exit(1)

    # Load data
    df = load_daily_csv(DAILY_CSV)
    _systems = load_systems_csv(SYSTEMS_CSV)  # loaded for completeness / future use

    results: list[Result] = []

    # ---- Schema checks ----
    print("\n--- Schema Checks ---")
    schema_checks = [
        check_expected_columns(df),
        check_no_extra_columns(df),
        check_date_parseable(df),
        check_numeric_dtypes(df),
    ]
    for r in schema_checks:
        _print_result(r)
    results.extend(schema_checks)

    # ---- Completeness checks ----
    print("\n--- Completeness Checks ---")
    completeness_checks = [
        check_row_count(df),
        check_system_count(df),
        check_no_duplicate_pairs(df),
        check_date_range(df),
    ]
    for r in completeness_checks:
        _print_result(r)
    results.extend(completeness_checks)

    # ---- Value-range checks ----
    print("\n--- Value Range Checks ---")
    range_checks = [
        _range_check(df, "rainfall_mm", 0, 120, allow_nan=True),
        _range_check(df, "max_temp_c", -5, 45),
        _range_check(df, "turbidity_ntu", 0, 150),
        _range_check(df, "chlorine_residual_mg_l", 0, 1.5),
        _range_check(df, "ph_level", 6.0, 8.5),
        _range_check(df, "ecoli_cfu_100ml", 0, 200),
        check_bwa_binary(df),
        _range_check(df, "infra_score", 1, 10),
    ]
    for r in range_checks:
        _print_result(r)
    results.extend(range_checks)

    # ---- Statistical checks ----
    print("\n--- Statistical Checks ---")
    stat_checks = [
        check_global_bwa_rate(df),
        check_no_zero_bwa_systems(df),
        check_max_bwa_rate(df),
        check_turbidity_correlation(df),
        check_chlorine_correlation(df),
        check_surface_vs_groundwater_turbidity(df),
    ]
    for r in stat_checks:
        _print_result(r)
    results.extend(stat_checks)

    # ---- Per-system table ----
    print_bwa_rates_table(df)

    # ---- Feature correlations ----
    print_top_correlations(df)

    # ---- Summary ----
    n_total = len(results)
    n_passed = sum(1 for r in results if r["passed"])
    n_failed = n_total - n_passed

    print("\n=== VALIDATION SUMMARY ===")
    print(f"Total checks: {n_total}")
    print(f"Passed: {n_passed}")
    print(f"Failed: {n_failed}")
    if n_failed == 0:
        print("ALL CHECKS PASSED")
    else:
        print("SOME CHECKS FAILED — see details above")

    return n_failed == 0


def main() -> None:
    """Entry point: set up tee logging, run validation, save report, exit."""
    real_stdout = sys.stdout
    tee = _Tee(real_stdout)
    sys.stdout = tee  # type: ignore[assignment]

    try:
        all_passed = run_validation()
    finally:
        sys.stdout = real_stdout
        report_content = tee.getvalue()
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(report_content, encoding="utf-8")
        print(f"\nReport saved to: {REPORT_PATH}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
