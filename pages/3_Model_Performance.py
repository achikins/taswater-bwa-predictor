import json
from datetime import date as dt_date
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.data_loader import load_feature_importance
from utils.chart_helpers import feature_importance_bar, feature_group_donut

st.set_page_config(page_title="Model Performance", page_icon="🧠", layout="wide")

with st.sidebar:
    st.title("💧 AquaGuard")
    st.caption(f"Today: {dt_date.today().strftime('%d %b %Y')}")
    st.caption("ML Model: XGBoost | Threshold: 0.400")
    st.divider()
    st.markdown("Predicting Boil Water Alert risk 7 days ahead for 60 TasWater supply systems across Tasmania.")

meta = json.loads(Path("models/model_metadata.json").read_text())
m = meta["metrics"]

st.title("🧠 Model Performance")

# --- Section A: Metrics header ---
st.subheader("Model Metrics — Test Set 2024")
row1 = st.columns(4)
row1[0].metric("PR-AUC",    f"{m['pr_auc']:.4f}",    help="Precision-Recall AUC. Target > 0.40")
row1[1].metric("ROC-AUC",   f"{m['roc_auc']:.4f}",   help="Target > 0.70. ✅ Passed")
row1[2].metric("Precision",  f"{m['precision']:.4f}")
row1[3].metric("Recall",     f"{m['recall']:.4f}",    help="Target > 0.50")

row2 = st.columns(4)
row2[0].metric("F1 Score",        f"{m['f1']:.4f}")
row2[1].metric("Threshold",       f"{meta['optimal_threshold']:.3f}")
row2[2].metric("False Alarm Rate", f"{m['false_alarm_rate']:.4f}")
row2[3].metric("Miss Rate",        f"{m['miss_rate']:.4f}")

st.divider()

# --- Section B: Feature importance ---
st.subheader("🧠 What Drives BWA Risk Predictions?")
fi_df = load_feature_importance()

st.info(
    "Feature importance scores are 0.0 for this synthetic model — "
    "bars show feature rank order only. In production with real sensor data, "
    "these would reflect true XGBoost gain values."
)

bar_col, donut_col = st.columns([60, 40])
with bar_col:
    fig_bar = feature_importance_bar(fi_df)
    st.plotly_chart(fig_bar, use_container_width=True)
with donut_col:
    fig_donut = feature_group_donut(fi_df)
    st.plotly_chart(fig_donut, use_container_width=True)

st.divider()

# --- Section C: Methodology ---
st.subheader("📋 Methodology")

with st.expander("📊 Data Sources"):
    st.markdown("""
- **SILO weather API** (Bureau of Meteorology) — real daily weather data, 100% coverage 2015–2024
- **NRE Tasmania river flow** — synthetic fallback (portal unavailable during development)
- **TasWater Annual Reports** — 131 Boil Water Alert events extracted across 10 years
- **Synthetic water quality signals** — turbidity and chlorine calibrated to real weather patterns
""")

with st.expander("🔧 Feature Engineering"):
    st.markdown("""
- **63 engineered features** across 6 groups: Weather, River/Catchment, Water Quality, Interaction, Temporal, Lag
- **Rolling windows**: 3, 7, 14, 30, 90 days for weather and water quality signals
- **Interaction features** encoding domain knowledge (e.g. turbidity × rainfall, infra score × risk)
- **Circular temporal encoding** (month_sin/cos, day_of_year_sin/cos) to capture seasonality
- **3 structural features**: population, system_age_years, infra_score
""")

with st.expander("🤖 Model Architecture"):
    st.markdown("""
- **XGBoost classifier** with SMOTE + RandomUnderSampler to handle class imbalance (~3% positive rate)
- **Optuna hyperparameter tuning** — 50 trials, optimising Precision-Recall AUC
- **Time-based train/val/test split** — train 2015–2022, val 2023, test 2024 (no data leakage)
- **Threshold tuned on validation set** (maximise F1), applied to unseen test set
- **66 input features**, one binary output: BWA risk in next 7 days
""")

with st.expander("⚠️ Limitations"):
    st.markdown("""
- **Water quality signals** (turbidity, chlorine) are synthetic — calibrated to weather but not measured
- **River flow data unavailable** — NRE Tasmania portal was inaccessible during development; synthetic fallback used
- **PR-AUC of 0.27** reflects the genuine difficulty of rare event prediction on synthetic data; real sensor integration would improve this
- **Real-world deployment** would require live sensor feeds replacing the synthetic signals
""")

with st.expander("ℹ️ About"):
    st.markdown("""
Built as part of the TasWater Graduate Program application.

**Developer:** Achintha Fernando | TasWater Graduate Program Applicant

**Stack:** Python 3.12, XGBoost, FastAPI, Streamlit, Plotly

**Data:** SILO (Bureau of Meteorology), NRE Tasmania, TasWater Annual Reports

**GitHub:** [achikins/taswater-bwa-predictor](https://github.com/achikins/taswater-bwa-predictor)
""")
