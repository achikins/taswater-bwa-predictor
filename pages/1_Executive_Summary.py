from datetime import date as dt_date
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.data_loader import (
    load_predictions,
    load_system_summary,
    get_latest_predictions,
)
from utils.chart_helpers import risk_map, risk_distribution_chart, regional_bar

st.set_page_config(page_title="Executive Summary", page_icon="📊", layout="wide")

with st.sidebar:
    st.title("💧 AquaGuard")
    st.caption(f"Today: {dt_date.today().strftime('%d %b %Y')}")
    st.caption("ML Model: XGBoost | Threshold: 0.400")
    st.divider()
    st.markdown("Predicting Boil Water Alert risk 7 days ahead for 60 TasWater supply systems across Tasmania.")

st.title("📊 Executive Summary")

predictions = load_predictions()
summary = load_system_summary()
latest = get_latest_predictions(predictions)

# --- Section A: KPI cards ---
latest_date = latest["date"].iloc[0]
prev_date = predictions["date"].drop_duplicates().sort_values().iloc[-2]
prev = predictions[predictions["date"] == prev_date]

critical_today = int((latest["risk_level"] == "CRITICAL").sum())
critical_prev  = int((prev["risk_level"] == "CRITICAL").sum())
high_today     = int((latest["risk_level"] == "HIGH").sum())
avg_risk       = latest["risk_score"].mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "🔴 Critical Risk Systems",
    critical_today,
    delta=critical_today - critical_prev,
    delta_color="inverse",
)
col2.metric("🟠 High Risk Systems", high_today)
col3.metric("📊 Avg Risk Score Today", f"{avg_risk:.1%}")
col4.metric("📅 Data As Of", latest_date.strftime("%d %b %Y"))

st.divider()

# --- Section B: Map + Top-10 table ---
st.subheader("🗺️ Tasmania Supply System Risk Map")
map_col, table_col = st.columns([55, 45])

with map_col:
    fig_map = risk_map(summary)
    st.plotly_chart(fig_map, use_container_width=True)
    st.caption("Circle size = population served. Colour = risk tier.")

with table_col:
    st.subheader("⚠️ Top 10 Highest Risk Systems")
    top10 = (
        latest.sort_values("risk_score", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    top10["Rank"] = top10.index + 1
    display_cols = {
        "Rank": "Rank",
        "system_name": "System Name",
        "region": "Region",
        "risk_level": "Risk Level",
        "risk_score": "Risk Score",
        "population": "Population",
        "catchment_type": "Catchment Type",
    }
    table_df = top10[list(display_cols.keys())].rename(columns=display_cols)
    table_df["Risk Score"] = table_df["Risk Score"].round(3)

    def _color_risk(val):
        colors = {
            "CRITICAL": "background-color: #FF4444; color: white",
            "HIGH":     "background-color: #FF8800; color: white",
            "MEDIUM":   "background-color: #CC9900; color: white",
            "LOW":      "background-color: #00AA44; color: white",
        }
        return colors.get(val, "")

    styled = table_df.style.applymap(_color_risk, subset=["Risk Level"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

st.divider()

# --- Section C: Risk distribution over time ---
st.subheader("📈 Risk Level Distribution — All Systems (2024)")
pred_2024 = predictions[predictions["date"].dt.year == 2024]
fig_dist = risk_distribution_chart(pred_2024)
st.plotly_chart(fig_dist, use_container_width=True)

st.divider()

# --- Section D: Regional breakdown ---
st.subheader("🗾 Risk by Region")
fig_region = regional_bar(summary)
st.plotly_chart(fig_region, use_container_width=True)
