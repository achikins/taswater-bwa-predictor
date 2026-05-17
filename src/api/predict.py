"""
src/api/predict.py
------------------
AquaGuard Phase 4 — ModelLoader singleton.

Loads model artifacts and Power BI CSVs into memory at first call to
get_loader(). The FastAPI lifespan hook calls get_loader() at startup so
all subsequent endpoint calls hit the in-memory cache.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import joblib
import numpy as np
import pandas as pd

from config import MODELS_DIR

_ROOT = Path(__file__).parent.parent.parent
DATA_POWERBI = _ROOT / "data" / "powerbi"


class ModelLoader:
    """Holds all model artifacts and cached DataFrames in memory."""

    def __init__(self):
        self.model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
        self.threshold = float((MODELS_DIR / "threshold.txt").read_text().strip())
        self.metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text())
        self.feature_importance = json.loads(
            (MODELS_DIR / "feature_importance.json").read_text()
        )
        self.predictions_df = pd.read_csv(DATA_POWERBI / "predictions.csv")
        self.summary_df = pd.read_csv(DATA_POWERBI / "system_summary.csv")

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """Return predicted probabilities for the positive class."""
        return self.model.predict_proba(features_df)[:, 1]

    def get_top_risk_factors(self) -> list[dict]:
        """Return the global top-5 features by XGBoost gain importance."""
        return [
            {
                "feature":          fi["feature"],
                "importance_rank":  i + 1,
                "importance_score": fi["importance"],
            }
            for i, fi in enumerate(self.feature_importance[:5])
        ]


_loader: ModelLoader | None = None


def get_loader() -> ModelLoader:
    """Return the cached ModelLoader, creating it on first call."""
    global _loader
    if _loader is None:
        _loader = ModelLoader()
    return _loader
