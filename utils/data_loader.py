import streamlit as st
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/powerbi")


@st.cache_data
def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "predictions.csv", parse_dates=["date"])
    return df


@st.cache_data
def load_system_summary() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "system_summary.csv")


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "feature_importance.csv")


def get_latest_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return most recent date's rows for all 60 systems."""
    latest_date = predictions["date"].max()
    return predictions[predictions["date"] == latest_date].copy()


def get_system_history(predictions: pd.DataFrame, system_id: str, days: int = 90) -> pd.DataFrame:
    """Return last N days for one system, sorted by date ascending."""
    df = predictions[predictions["system_id"] == system_id].copy()
    return df.sort_values("date").tail(days)
