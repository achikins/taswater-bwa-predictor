"""
src/api/schemas.py
------------------
AquaGuard Phase 4 — Pydantic v2 response models.
"""

from pydantic import BaseModel, ConfigDict


class SystemRisk(BaseModel):
    system_id: str
    system_name: str
    region: str
    risk_score: float
    risk_level: str          # LOW | MEDIUM | HIGH | CRITICAL
    predicted_bwa: bool
    top_risk_factors: list[dict]  # top 5 features by importance
    as_of_date: str


class SystemSummary(BaseModel):
    system_id: str
    system_name: str
    region: str
    population: int
    risk_tier: str
    avg_risk_score: float
    high_risk_days: int
    bwa_rate_pct: float


class DashboardSummary(BaseModel):
    total_systems: int
    high_risk_today: int
    critical_risk_today: int
    avg_risk_score_today: float
    most_recent_date: str


class HealthCheck(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    pr_auc: float
    roc_auc: float
    threshold: float
