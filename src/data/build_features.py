"""
build_features.py
-----------------
AquaGuard Phase 2 — Feature Engineering

Loads data/processed/aquaguard_merged.csv and engineers 63 new features
across 6 groups. Drops warmup rows (date < 2015-02-01), validates zero NaN,
saves data/features/aquaguard_features.csv and feature_metadata.json.

Run from aquaguard/ directory:
    python src/data/build_features.py
"""

import sys
import json
from pathlib import Path
from math import pi

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_FEATURES, ROOT

MERGED_PATH = DATA_PROCESSED / "aquaguard_merged.csv"
FEATURES_PATH = DATA_FEATURES / "aquaguard_features.csv"
METADATA_PATH = DATA_FEATURES / "feature_metadata.json"

WARMUP_CUTOFF = pd.Timestamp("2015-02-01")


# ---------------------------------------------------------------------------
# Helper: days-since counter
# ---------------------------------------------------------------------------

def _days_since_flag(series: pd.Series) -> pd.Series:
    """Within a boolean/0-1 series, count days since the last True/1 value.

    Returns NaN for all rows before the first True. Operates on a single
    system's time-ordered series.
    """
    result = pd.Series(np.nan, index=series.index)
    last_true = None
    for i, (idx, val) in enumerate(series.items()):
        if val == 1:
            last_true = i
            result.iloc[i] = 0
        elif last_true is not None:
            result.iloc[i] = i - last_true
    return result


# ---------------------------------------------------------------------------
# Group 1: Weather Features
# ---------------------------------------------------------------------------

def weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 9 new weather-derived features. Requires sort by (system_id, date)."""

    # Per-system thresholds
    p95_rain = df.groupby("system_id")["rainfall_mm"].transform(lambda x: x.quantile(0.95))
    p75_rain7 = df.groupby("system_id")["rainfall_7day_mm"].transform(lambda x: x.quantile(0.75))

    # Rolling within system groups
    g = df.groupby("system_id", group_keys=False)

    df["rainfall_90day_mm"] = g["rainfall_mm"].transform(
        lambda x: x.rolling(90, min_periods=1).sum()
    )
    df["extreme_rain_flag"] = (df["rainfall_mm"] > p95_rain).astype(int)
    df["heavy_rain_flag"] = (df["rainfall_7day_mm"] > p75_rain7).astype(int)

    # Consecutive dry days: reset to 0 on days with rainfall > 1mm
    def _consecutive_dry(series: pd.Series) -> pd.Series:
        result = []
        count = 0
        for val in series:
            if val > 1.0:
                count = 0
            else:
                count += 1
            result.append(count)
        return pd.Series(result, index=series.index)

    df["consecutive_dry_days"] = g["rainfall_mm"].transform(_consecutive_dry)

    df["temp_range_c"] = df["max_temp_c"] - df["min_temp_c"]
    df["heat_stress_flag"] = (df["max_temp_c"] > 28).astype(int)

    df["evap_7day_mm"] = g["evaporation_mm"].transform(
        lambda x: x.rolling(7, min_periods=1).sum()
    )
    df["radiation_7day"] = g["radiation_mj_m2"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )

    # Tetens formula (kPa). vapour_pressure_hpa is in hPa → divide by 10 to match units.
    t = df["max_temp_c"]
    svp_kpa = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    df["vapour_pressure_deficit"] = (svp_kpa - df["vapour_pressure_hpa"] / 10).clip(lower=0)

    return df


# ---------------------------------------------------------------------------
# Group 2: River & Catchment Features
# ---------------------------------------------------------------------------

def river_catchment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 11 river and catchment features. Requires sort by (system_id, date)."""

    # Fill NaN river flow with per-system median for rolling (don't modify original).
    # Systems with all-NaN flow (groundwater) get 0 as final fallback.
    median_flow = df.groupby("system_id")["river_flow_ml_day"].transform("median")
    flow_filled = df["river_flow_ml_day"].fillna(median_flow).fillna(0)

    g = df.groupby("system_id", group_keys=False)

    df["flow_7day_avg"] = flow_filled.groupby(df["system_id"]).transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    df["flow_30day_avg"] = flow_filled.groupby(df["system_id"]).transform(
        lambda x: x.rolling(30, min_periods=1).mean()
    )
    df["flow_change_pct"] = (flow_filled - df["flow_7day_avg"]) / (df["flow_7day_avg"] + 1)

    # Per-system fractional rank as percentile approximation
    df["flow_percentile"] = flow_filled.groupby(df["system_id"]).rank(pct=True)

    df["high_flow_flag"] = (df["flow_percentile"] > 0.90).astype(int)
    df["low_flow_flag"] = (df["flow_percentile"] < 0.10).astype(int)

    # days_since_* filled with 9999 for systems that never hit the threshold
    df["days_since_high_flow"] = (
        g["high_flow_flag"].transform(_days_since_flag).fillna(9999)
    )

    # Turbidity features
    p90_turb = df.groupby("system_id")["turbidity_ntu"].transform(
        lambda x: x.quantile(0.90)
    )
    df["turbidity_7day_avg"] = g["turbidity_ntu"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    df["turbidity_spike_flag"] = (df["turbidity_ntu"] > p90_turb).astype(int)
    df["turbidity_change"] = df["turbidity_ntu"] - df["turbidity_7day_avg"]
    df["days_since_turbidity_spike"] = (
        g["turbidity_spike_flag"].transform(_days_since_flag).fillna(9999)
    )

    return df


# ---------------------------------------------------------------------------
# Group 3: Water Quality Features
# ---------------------------------------------------------------------------

def water_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 10 water quality features. Requires sort by (system_id, date)."""

    g = df.groupby("system_id", group_keys=False)

    df["chlorine_7day_avg"] = g["chlorine_residual_mg_l"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    df["chlorine_below_02"] = (df["chlorine_residual_mg_l"] < 0.2).astype(int)
    df["chlorine_below_03"] = (df["chlorine_residual_mg_l"] < 0.3).astype(int)
    df["chlorine_trend"] = df["chlorine_residual_mg_l"] - df["chlorine_7day_avg"]

    df["ph_deviation"] = (df["ph_level"] - 7.0).abs()
    df["ph_out_of_range"] = ((df["ph_level"] < 6.5) | (df["ph_level"] > 8.0)).astype(int)

    df["ecoli_detected"] = (df["ecoli_cfu_100ml"] > 0).astype(int)
    df["ecoli_30day_count"] = g["ecoli_detected"].transform(
        lambda x: x.rolling(30, min_periods=1).sum()
    )
    # compliance_7day: 1 - ecoli_detected is equivalent to (ecoli_cfu_100ml == 0)
    df["compliance_7day"] = g["ecoli_detected"].transform(
        lambda x: (1 - x).rolling(7, min_periods=1).mean()
    )
    df["days_since_ecoli"] = (
        g["ecoli_detected"].transform(_days_since_flag).fillna(9999)
    )

    return df


# ---------------------------------------------------------------------------
# Group 4: Interaction & Domain Features
# ---------------------------------------------------------------------------

def interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 10 interaction and domain-knowledge features. No rolling required."""

    df["turbidity_x_rain"] = df["turbidity_ntu"] * df["rainfall_7day_mm"]
    df["chlorine_x_flow"] = df["chlorine_residual_mg_l"] * df["flow_percentile"]
    df["age_x_surface"] = df["system_age_years"] * (df["catchment_type"] == "surface").astype(int)
    df["infra_risk_score"] = (10 - df["infra_score"]) * df["system_age_years"] / 10

    treatment_map = {"chlorination_only": 0, "filtration+chlorination": 1}
    df["treatment_strength"] = df["treatment_type"].map(treatment_map).fillna(0).astype(int)

    df["remote_flag"] = (df["population"] < 2000).astype(int)
    df["island_flag"] = (df["region"] == "islands").astype(int)
    df["chlorine_turbidity_ratio"] = df["chlorine_residual_mg_l"] / (df["turbidity_ntu"] + 0.1)
    df["rain_turbidity_lag3"] = df["rainfall_3day_mm"] * df["turbidity_ntu"]
    df["flow_turbidity_interaction"] = df["flow_percentile"] * df["turbidity_ntu"]

    return df


# ---------------------------------------------------------------------------
# Group 5: Lag Features
# ---------------------------------------------------------------------------

def lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 16 lag features. Must run after river_catchment_features (needs turbidity_spike_flag)
    and water_quality_features (needs ecoli_detected)."""

    g = df.groupby("system_id", group_keys=False)

    # Lag 1
    for col, lag_name in [
        ("rainfall_mm", "rainfall_mm_lag1"),
        ("turbidity_ntu", "turbidity_ntu_lag1"),
        ("chlorine_residual_mg_l", "chlorine_residual_mg_l_lag1"),
        ("ecoli_detected", "ecoli_detected_lag1"),
        ("river_flow_ml_day", "river_flow_ml_day_lag1"),
    ]:
        df[lag_name] = g[col].transform(lambda x: x.shift(1))

    # Lag 3
    for col, lag_name in [
        ("rainfall_mm", "rainfall_mm_lag3"),
        ("turbidity_ntu", "turbidity_ntu_lag3"),
        ("chlorine_residual_mg_l", "chlorine_residual_mg_l_lag3"),
        ("rainfall_7day_mm", "rainfall_7day_mm_lag3"),
    ]:
        df[lag_name] = g[col].transform(lambda x: x.shift(3))

    # Lag 7 — bwa_next_7d_lag7 is the target from 7 days ago (autoregressive signal).
    # No leakage: prediction is for day T, this feature reflects day T-7.
    for col, lag_name in [
        ("rainfall_mm", "rainfall_mm_lag7"),
        ("turbidity_ntu", "turbidity_ntu_lag7"),
        ("chlorine_residual_mg_l", "chlorine_residual_mg_l_lag7"),
        ("river_flow_ml_day", "river_flow_ml_day_lag7"),
        ("turbidity_spike_flag", "turbidity_spike_flag_lag7"),
        ("ecoli_detected", "ecoli_detected_lag7"),
        ("bwa_next_7d", "bwa_next_7d_lag7"),
    ]:
        df[lag_name] = g[col].transform(lambda x: x.shift(7))

    return df


# ---------------------------------------------------------------------------
# Group 6: Temporal Features
# ---------------------------------------------------------------------------

def temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 7 new temporal features. Existing month/season/day_of_year/is_summer verified."""

    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["month_sin"] = np.sin(2 * pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * pi * df["month"] / 12)
    df["day_of_year_sin"] = np.sin(2 * pi * df["day_of_year"] / 365)
    df["day_of_year_cos"] = np.cos(2 * pi * df["day_of_year"] / 365)
    df["year_index"] = df["year"] - 2015

    return df


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

ENGINEERED_COLS = [
    # Group 1: Weather
    "rainfall_90day_mm", "extreme_rain_flag", "heavy_rain_flag",
    "consecutive_dry_days", "temp_range_c", "heat_stress_flag",
    "evap_7day_mm", "radiation_7day", "vapour_pressure_deficit",
    # Group 2: River & Catchment
    "flow_7day_avg", "flow_30day_avg", "flow_change_pct",
    "flow_percentile", "high_flow_flag", "low_flow_flag",
    "days_since_high_flow", "turbidity_7day_avg", "turbidity_spike_flag",
    "turbidity_change", "days_since_turbidity_spike",
    # Group 3: Water Quality
    "chlorine_7day_avg", "chlorine_below_02", "chlorine_below_03",
    "chlorine_trend", "ph_deviation", "ph_out_of_range",
    "ecoli_detected", "ecoli_30day_count", "compliance_7day",
    "days_since_ecoli",
    # Group 4: Interaction
    "turbidity_x_rain", "chlorine_x_flow", "age_x_surface",
    "infra_risk_score", "treatment_strength", "remote_flag",
    "island_flag", "chlorine_turbidity_ratio", "rain_turbidity_lag3",
    "flow_turbidity_interaction",
    # Group 5: Lag
    "rainfall_mm_lag1", "turbidity_ntu_lag1", "chlorine_residual_mg_l_lag1",
    "ecoli_detected_lag1", "river_flow_ml_day_lag1",
    "rainfall_mm_lag3", "turbidity_ntu_lag3", "chlorine_residual_mg_l_lag3",
    "rainfall_7day_mm_lag3",
    "rainfall_mm_lag7", "turbidity_ntu_lag7", "chlorine_residual_mg_l_lag7",
    "river_flow_ml_day_lag7", "turbidity_spike_flag_lag7",
    "ecoli_detected_lag7", "bwa_next_7d_lag7",
    # Group 6: Temporal
    "week_of_year", "quarter", "month_sin", "month_cos",
    "day_of_year_sin", "day_of_year_cos", "year_index",
]

GROUP_COLS = {
    "weather": [
        "rainfall_90day_mm", "extreme_rain_flag", "heavy_rain_flag",
        "consecutive_dry_days", "temp_range_c", "heat_stress_flag",
        "evap_7day_mm", "radiation_7day", "vapour_pressure_deficit",
    ],
    "river_catchment": [
        "flow_7day_avg", "flow_30day_avg", "flow_change_pct",
        "flow_percentile", "high_flow_flag", "low_flow_flag",
        "days_since_high_flow", "turbidity_7day_avg", "turbidity_spike_flag",
        "turbidity_change", "days_since_turbidity_spike",
    ],
    "water_quality": [
        "chlorine_7day_avg", "chlorine_below_02", "chlorine_below_03",
        "chlorine_trend", "ph_deviation", "ph_out_of_range",
        "ecoli_detected", "ecoli_30day_count", "compliance_7day",
        "days_since_ecoli",
    ],
    "interaction": [
        "turbidity_x_rain", "chlorine_x_flow", "age_x_surface",
        "infra_risk_score", "treatment_strength", "remote_flag",
        "island_flag", "chlorine_turbidity_ratio", "rain_turbidity_lag3",
        "flow_turbidity_interaction",
    ],
    "lag": [
        "rainfall_mm_lag1", "turbidity_ntu_lag1", "chlorine_residual_mg_l_lag1",
        "ecoli_detected_lag1", "river_flow_ml_day_lag1",
        "rainfall_mm_lag3", "turbidity_ntu_lag3", "chlorine_residual_mg_l_lag3",
        "rainfall_7day_mm_lag3",
        "rainfall_mm_lag7", "turbidity_ntu_lag7", "chlorine_residual_mg_l_lag7",
        "river_flow_ml_day_lag7", "turbidity_spike_flag_lag7",
        "ecoli_detected_lag7", "bwa_next_7d_lag7",
    ],
    "temporal": [
        "week_of_year", "quarter", "month_sin", "month_cos",
        "day_of_year_sin", "day_of_year_cos", "year_index",
    ],
}

REQUIRED_IN_TOP20 = {
    "turbidity_ntu", "chlorine_residual_mg_l", "turbidity_x_rain",
    "rainfall_7day_mm", "turbidity_spike_flag",
}


def main() -> None:
    DATA_FEATURES.mkdir(parents=True, exist_ok=True)

    print(f"Loading merged dataset ({MERGED_PATH})...")
    df = pd.read_csv(MERGED_PATH, parse_dates=["date"])
    print(f"  -> {len(df):,} rows x {len(df.columns)} columns")

    # Sort once — required for all rolling ops
    df = df.sort_values(["system_id", "date"]).reset_index(drop=True)

    # Groundwater systems legitimately have no river_flow_ml_day (NaN throughout).
    # Fill with 0 so downstream rolling/lag/interaction features stay NaN-free
    # after the warmup drop. This is semantically correct: a system with no
    # surface river has zero river flow.
    n_flow_nan = int(df["river_flow_ml_day"].isnull().sum())
    if n_flow_nan:
        df["river_flow_ml_day"] = df["river_flow_ml_day"].fillna(0)
        print(f"  Filled {n_flow_nan:,} NaN river_flow_ml_day values with 0 (groundwater systems)")

    print("Applying feature groups...")
    df = weather_features(df)
    print(f"  Group 1 (weather): done, {len(df.columns)} cols total")
    df = river_catchment_features(df)
    print(f"  Group 2 (river/catchment): done, {len(df.columns)} cols total")
    df = water_quality_features(df)
    print(f"  Group 3 (water quality): done, {len(df.columns)} cols total")
    df = interaction_features(df)
    print(f"  Group 4 (interaction): done, {len(df.columns)} cols total")
    df = lag_features(df)
    print(f"  Group 5 (lag): done, {len(df.columns)} cols total")
    df = temporal_features(df)
    print(f"  Group 6 (temporal): done, {len(df.columns)} cols total")

    # Drop warmup rows
    n_before = len(df)
    df = df[df["date"] >= WARMUP_CUTOFF].reset_index(drop=True)
    n_dropped = n_before - len(df)
    print(f"\nWarmup rows dropped: {n_dropped:,} (date < {WARMUP_CUTOFF.date()})")
    print(f"Rows remaining: {len(df):,}")

    # Assert zero NaN in engineered columns
    nan_counts = df[ENGINEERED_COLS].isnull().sum()
    bad_cols = nan_counts[nan_counts > 0]
    if not bad_cols.empty:
        print("ERROR: NaN found in engineered columns:")
        print(bad_cols)
        raise AssertionError("NaN values remain after warmup drop")
    print("NaN check: PASS (0 NaN in all engineered columns)")

    # Correlation analysis
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    corr = df[numeric_cols].corr()["bwa_next_7d"].drop("bwa_next_7d")
    top20 = corr.abs().sort_values(ascending=False).head(20)
    print("\nTop 20 features by |correlation| with bwa_next_7d:")
    for feat, val in top20.items():
        print(f"  {feat}: {val:.4f}")

    top20_names = set(top20.index.tolist())
    found = REQUIRED_IN_TOP20 & top20_names
    assert len(found) >= 3, (
        f"Correlation check FAILED: only {len(found)} required features in top 20: {found}"
    )
    print(f"Correlation check: PASS ({len(found)} required features in top 20)")

    # Positive rate
    pos_rate = df["bwa_next_7d"].mean() * 100
    assert 2.0 <= pos_rate <= 4.0, f"Positive rate out of range: {pos_rate:.2f}%"
    print(f"Positive rate: {pos_rate:.2f}% — PASS")

    # Save features CSV
    df.to_csv(FEATURES_PATH, index=False)
    print(f"\nFeatures saved to: {FEATURES_PATH}")
    print(f"Shape: {df.shape}")

    # Save metadata
    top10_corr = [
        {"feature": feat, "correlation": round(float(corr.abs()[feat]), 4)}
        for feat in top20.head(10).index
    ]
    metadata = {
        "total_features": len(ENGINEERED_COLS),
        "target": "bwa_next_7d",
        "feature_groups": GROUP_COLS,
        "rows_after_warmup_drop": len(df),
        "positive_rate": round(pos_rate / 100, 6),
        "top_10_correlations": top10_corr,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Metadata saved to: {METADATA_PATH}")

    # Completion summary
    top3 = list(top20.head(3).index)
    print(f"\nPhase 2 complete.")
    print(f"Features: {len(ENGINEERED_COLS)} new engineered columns across 6 groups")
    print(f"Dataset: {len(df):,} rows x {len(df.columns)} columns")
    print(f"Top 3 features by correlation with bwa_next_7d: {top3[0]}, {top3[1]}, {top3[2]}")
    print(f"Positive rate: {pos_rate:.2f}%")
    print("Ready for Phase 3 — model training.")


if __name__ == "__main__":
    main()
