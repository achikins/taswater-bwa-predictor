"""
src/data/export_powerbi.py
--------------------------
AquaGuard Phase 4 — Power BI Data Export

Runs the trained XGBoost model on all 217,320 rows and writes:
  data/powerbi/predictions.csv       — one row per system per day
  data/powerbi/system_summary.csv    — one row per system (60 rows)
  data/powerbi/feature_importance.csv — 66 feature rows
  data/powerbi/README.txt

Run from aquaguard/ directory:
    source .venv/bin/activate && python src/data/export_powerbi.py
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import joblib
import numpy as np
import pandas as pd

from config import DATA_FEATURES, MODELS_DIR
from src.models.train_model import select_features
from src.data.fetch_silo import SYSTEM_COORDS

DATA_POWERBI = Path(__file__).parent.parent.parent / "data" / "powerbi"
FEATURES_CSV = DATA_FEATURES / "aquaguard_features.csv"

SEASON_MAP = {0: "Summer", 1: "Autumn", 2: "Winter", 3: "Spring"}


def assign_risk_level(score: float) -> str:
    if score < 0.20:
        return "LOW"
    if score < 0.35:
        return "MEDIUM"
    if score < 0.50:
        return "HIGH"
    return "CRITICAL"


def assign_feature_group(feature_name: str) -> str:
    f = feature_name
    if f.endswith("_lag1") or f.endswith("_lag3") or f.endswith("_lag7"):
        return "Lag"
    temporal_prefixes = ("month_", "day_of_year_", "week_", "year_")
    if f.startswith(temporal_prefixes) or f == "quarter":
        return "Temporal"
    weather_prefixes = (
        "rainfall_", "temp_", "evap_", "radiation_", "heat_",
        "extreme_", "heavy_", "consecutive_", "vapour_",
    )
    if f.startswith(weather_prefixes):
        return "Weather"
    river_prefixes = (
        "flow_", "turbidity_", "days_since_high", "days_since_turbidity",
        "high_flow_", "low_flow_",
    )
    if f.startswith(river_prefixes):
        return "River/Catchment"
    interaction_prefixes = (
        "turbidity_x_", "chlorine_x_", "rain_turbidity_", "flow_turbidity_",
        "age_x_", "infra_risk_", "treatment_", "remote_", "island_",
        "chlorine_turbidity_",
    )
    if f.startswith(interaction_prefixes):
        return "Interaction"
    wq_prefixes = ("chlorine_", "ecoli_", "ph_", "compliance_", "days_since_ecoli")
    if f.startswith(wq_prefixes):
        return "Water Quality"
    if f in ("population", "system_age_years", "infra_score"):
        return "System"
    return "Other"


def build_predictions_df(df: pd.DataFrame, model, threshold: float) -> pd.DataFrame:
    X, _ = select_features(df)
    risk_score = model.predict_proba(X)[:, 1]
    return pd.DataFrame({
        "system_id":          df["system_id"].values,
        "system_name":        df["system_name"].values,
        "region":             df["region"].values,
        "date":               pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
        "year":               df["year"].values,
        "month":              df["month"].values,
        "quarter":            df["quarter"].values,
        "season":             pd.to_numeric(df["season"]).map(SEASON_MAP).values,
        "risk_score":         risk_score,
        "risk_level":         [assign_risk_level(s) for s in risk_score],
        "predicted_bwa":      (risk_score >= threshold).astype(int),
        "actual_bwa":         df["bwa_next_7d"].values,
        "correct_prediction": np.where(
            (risk_score >= threshold).astype(int) == df["bwa_next_7d"].values, 1, 0
        ),
        "population":         df["population"].values,
        "catchment_type":     df["catchment_type"].values,
        "system_age_years":   df["system_age_years"].values,
        "treatment_type":     df["treatment_type"].values,
        "infra_score":        df["infra_score"].values,
        "rainfall_7day_mm":   df["rainfall_7day_mm"].values,
        "turbidity_7day_avg": df["turbidity_7day_avg"].values,
        "chlorine_7day_avg":  df["chlorine_7day_avg"].values,
        "is_summer":          df["is_summer"].values,
        "is_winter":          df["is_winter"].values,
    })


def _build_system_summary(pred_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system_id, grp in pred_df.groupby("system_id"):
        tp = int(((grp["predicted_bwa"] == 1) & (grp["actual_bwa"] == 1)).sum())
        fp = int(((grp["predicted_bwa"] == 1) & (grp["actual_bwa"] == 0)).sum())
        fn = int(((grp["predicted_bwa"] == 0) & (grp["actual_bwa"] == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        total_days      = len(grp)
        total_predicted = int(grp["predicted_bwa"].sum())
        total_actual    = int(grp["actual_bwa"].sum())
        bwa_rate_pred   = total_predicted / total_days * 100
        bwa_rate_actual = total_actual / total_days * 100
        if bwa_rate_pred > 5:
            risk_tier = "Very High Risk"
        elif bwa_rate_pred > 3:
            risk_tier = "High Risk"
        elif bwa_rate_pred > 1.5:
            risk_tier = "Moderate Risk"
        else:
            risk_tier = "Low Risk"
        coords = SYSTEM_COORDS.get(system_id, {})
        rows.append({
            "system_id":              system_id,
            "system_name":            grp["system_name"].iloc[0],
            "region":                 grp["region"].iloc[0],
            "population":             int(grp["population"].iloc[0]),
            "catchment_type":         grp["catchment_type"].iloc[0],
            "system_age_years":       int(grp["system_age_years"].iloc[0]),
            "treatment_type":         grp["treatment_type"].iloc[0],
            "infra_score":            grp["infra_score"].iloc[0],
            "latitude":               coords.get("lat"),
            "longitude":              coords.get("lon"),
            "total_days":             total_days,
            "total_predicted_bwas":   total_predicted,
            "total_actual_bwas":      total_actual,
            "bwa_rate_predicted_pct": round(bwa_rate_pred, 4),
            "bwa_rate_actual_pct":    round(bwa_rate_actual, 4),
            "avg_risk_score":         round(float(grp["risk_score"].mean()), 6),
            "max_risk_score":         round(float(grp["risk_score"].max()), 6),
            "high_risk_days":         int(grp["risk_level"].isin({"HIGH", "CRITICAL"}).sum()),
            "critical_risk_days":     int((grp["risk_level"] == "CRITICAL").sum()),
            "avg_rainfall_7day":      round(float(grp["rainfall_7day_mm"].mean()), 4),
            "avg_turbidity":          round(float(grp["turbidity_7day_avg"].mean()), 4),
            "avg_chlorine":           round(float(grp["chlorine_7day_avg"].mean()), 4),
            "precision":              round(precision, 4),
            "recall":                 round(recall, 4),
            "risk_tier":              risk_tier,
        })
    return pd.DataFrame(rows)


def _build_feature_importance(fi_json_path: Path) -> pd.DataFrame:
    with open(fi_json_path) as f:
        fi_list = json.load(f)
    total_importance = sum(item["importance"] for item in fi_list)
    rows = []
    cumulative = 0.0
    for rank, item in enumerate(fi_list, start=1):
        pct = item["importance"] / total_importance * 100 if total_importance > 0 else 0.0
        cumulative += pct
        rows.append({
            "rank":             rank,
            "feature_name":     item["feature"],
            "importance_score": item["importance"],
            "importance_pct":   round(pct, 4),
            "feature_group":    assign_feature_group(item["feature"]),
            "cumulative_pct":   round(cumulative, 4),
            "top_20_flag":      1 if rank <= 20 else 0,
        })
    return pd.DataFrame(rows)


README_CONTENT = """\
AQUAGUARD — Power BI Data Files
================================
predictions.csv    217,320 rows. One row per system per day.
                   Use for: time series charts, risk heatmaps,
                   prediction accuracy over time.
                   Key columns: risk_score, risk_level, predicted_bwa,
                   actual_bwa, date, system_name.

system_summary.csv 60 rows. One row per TasWater supply system.
                   Use for: system comparison tables, map visuals
                   (use latitude/longitude), risk tier matrix.
                   Key columns: risk_tier, bwa_rate_predicted_pct,
                   high_risk_days, avg_risk_score.

feature_importance.csv 66 rows. ML feature importance rankings.
                   Use for: bar chart showing which factors drive
                   BWA risk predictions.
                   Key columns: feature_name, importance_pct,
                   feature_group.

DATA FRESHNESS: Generated from model trained on 2015-2022 data,
evaluated on 2024 holdout. Refresh by re-running:
  python src/data/export_powerbi.py
"""


def main():
    DATA_POWERBI.mkdir(parents=True, exist_ok=True)
    print(f"Loading {FEATURES_CSV} ...")
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    print(f"  Loaded {len(df):,} rows x {df.shape[1]} cols")
    print("Loading model artifacts ...")
    model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    threshold = float((MODELS_DIR / "threshold.txt").read_text().strip())
    print(f"  threshold = {threshold}")
    print("Running model.predict_proba on all rows ...")
    pred_df = build_predictions_df(df, model, threshold)
    assert len(pred_df) == len(df), f"Row count mismatch: pred_df={len(pred_df)}, df={len(df)}"
    assert pred_df["risk_score"].isnull().sum() == 0, "NaN values in risk_score"
    assert set(pred_df["risk_level"].unique()).issubset({"LOW", "MEDIUM", "HIGH", "CRITICAL"}), \
        f"Unexpected risk_level values: {pred_df['risk_level'].unique()}"
    pred_df.to_csv(DATA_POWERBI / "predictions.csv", index=False)
    print(f"predictions.csv saved — {len(pred_df):,} rows")
    print("Building system_summary.csv ...")
    summary_df = _build_system_summary(pred_df)
    assert len(summary_df) == 60, f"Expected 60 systems, got {len(summary_df)}"
    summary_df.to_csv(DATA_POWERBI / "system_summary.csv", index=False)
    print("system_summary.csv saved — 60 rows")
    print("Building feature_importance.csv ...")
    fi_df = _build_feature_importance(MODELS_DIR / "feature_importance.json")
    fi_df.to_csv(DATA_POWERBI / "feature_importance.csv", index=False)
    print(f"feature_importance.csv saved — {len(fi_df)} features")
    (DATA_POWERBI / "README.txt").write_text(README_CONTENT)
    print("README.txt written")
    print("\nExport complete. Files written to data/powerbi/")


if __name__ == "__main__":
    main()
