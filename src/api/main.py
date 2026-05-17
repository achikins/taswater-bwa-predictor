"""
src/api/main.py
---------------
AquaGuard Phase 4 — FastAPI application, 7 endpoints.

Start with:
    source .venv/bin/activate && uvicorn src.api.main:app --port 8000 --reload
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.api.predict import get_loader
from src.api.schemas import (
    DashboardSummary,
    HealthCheck,
    SystemRisk,
    SystemSummary,
)

_ROOT = Path(__file__).parent.parent.parent
DATA_POWERBI = _ROOT / "data" / "powerbi"


@asynccontextmanager
async def lifespan(app: FastAPI):
    loader = get_loader()
    n = len(loader.summary_df)
    pr = loader.metadata["metrics"]["pr_auc"]
    print(f"AquaGuard API started. {n} systems loaded. Model PR-AUC: {pr:.4f}")
    yield


app = FastAPI(
    title="AquaGuard API",
    description="Boil Water Alert prediction system for TasWater",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _most_recent_date(df: pd.DataFrame) -> str:
    return df["date"].max()


def _row_to_system_risk(row: pd.Series, loader) -> SystemRisk:
    return SystemRisk(
        system_id=row["system_id"],
        system_name=row["system_name"],
        region=row["region"],
        risk_score=float(row["risk_score"]),
        risk_level=row["risk_level"],
        predicted_bwa=bool(row["predicted_bwa"]),
        top_risk_factors=loader.get_top_risk_factors(),
        as_of_date=row["date"],
    )


@app.get("/health", response_model=HealthCheck)
def health():
    """Return API health status and model metadata."""
    loader = get_loader()
    return HealthCheck(
        status="ok",
        model_loaded=True,
        pr_auc=loader.metadata["metrics"]["pr_auc"],
        roc_auc=loader.metadata["metrics"]["roc_auc"],
        threshold=loader.threshold,
    )


@app.get("/systems", response_model=list[SystemSummary])
def list_systems(
    region: str | None = Query(default=None, description="Filter by region name"),
    risk_tier: str | None = Query(default=None, description="Filter by risk_tier value"),
):
    """Return all systems with optional region/risk_tier filters."""
    loader = get_loader()
    df = loader.summary_df.copy()

    if region:
        df = df[df["region"].str.lower() == region.lower()]
    if risk_tier:
        df = df[df["risk_tier"].str.lower() == risk_tier.lower()]

    return [
        SystemSummary(
            system_id=row["system_id"],
            system_name=row["system_name"],
            region=row["region"],
            population=int(row["population"]),
            risk_tier=row["risk_tier"],
            avg_risk_score=float(row["avg_risk_score"]),
            high_risk_days=int(row["high_risk_days"]),
            bwa_rate_pct=float(row["bwa_rate_predicted_pct"]),
        )
        for _, row in df.iterrows()
    ]


@app.get("/systems/{system_id}", response_model=SystemRisk)
def get_system(system_id: str):
    """Return SystemRisk for the most recent date for the given system_id."""
    loader = get_loader()
    subset = loader.predictions_df[loader.predictions_df["system_id"] == system_id]
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"System '{system_id}' not found")
    most_recent = subset.loc[subset["date"].idxmax()]
    return _row_to_system_risk(most_recent, loader)


@app.get("/predictions/{system_id}", response_model=list[dict])
def get_predictions(
    system_id: str,
    days: int = Query(default=90, ge=1, le=365, description="Number of days (1-365)"),
):
    """Return the last `days` rows for a system, sorted by date descending."""
    loader = get_loader()
    subset = loader.predictions_df[
        loader.predictions_df["system_id"] == system_id
    ].copy()
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"System '{system_id}' not found")

    subset = subset.sort_values("date", ascending=False).head(days)

    return [
        {
            "date":               row["date"],
            "risk_score":         float(row["risk_score"]),
            "risk_level":         row["risk_level"],
            "predicted_bwa":      bool(row["predicted_bwa"]),
            "actual_bwa":         bool(row["actual_bwa"]),
            "rainfall_7day_mm":   float(row["rainfall_7day_mm"]),
            "turbidity_7day_avg": float(row["turbidity_7day_avg"]),
        }
        for _, row in subset.iterrows()
    ]


@app.get("/dashboard", response_model=DashboardSummary)
def get_dashboard():
    """Return summary statistics for the most recent date across all systems."""
    loader = get_loader()
    pred_df = loader.predictions_df
    most_recent = _most_recent_date(pred_df)
    today = pred_df[pred_df["date"] == most_recent]

    return DashboardSummary(
        total_systems=int(today["system_id"].nunique()),
        high_risk_today=int(today["risk_level"].isin({"HIGH", "CRITICAL"}).sum()),
        critical_risk_today=int((today["risk_level"] == "CRITICAL").sum()),
        avg_risk_score_today=float(today["risk_score"].mean()),
        most_recent_date=most_recent,
    )


@app.get("/alerts/current", response_model=list[SystemRisk])
def get_alerts():
    """Return HIGH and CRITICAL systems for the most recent date, sorted by risk_score desc."""
    loader = get_loader()
    pred_df = loader.predictions_df
    most_recent = _most_recent_date(pred_df)
    today = pred_df[pred_df["date"] == most_recent]
    alerts = today[today["risk_level"].isin({"HIGH", "CRITICAL"})].copy()
    alerts = alerts.sort_values("risk_score", ascending=False)
    return [_row_to_system_risk(row, loader) for _, row in alerts.iterrows()]


@app.get("/feature-importance", response_model=list[dict])
def get_feature_importance(
    top_n: int = Query(default=20, ge=1, le=66, description="Number of features to return"),
):
    """Return feature importance rows, optionally limited to top_n."""
    fi_df = pd.read_csv(DATA_POWERBI / "feature_importance.csv")
    return fi_df.head(top_n).to_dict(orient="records")
