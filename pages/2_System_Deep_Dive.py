from datetime import date as dt_date
import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.data_loader import load_predictions, load_system_summary, get_system_history
from utils.chart_helpers import risk_trend_chart, signal_chart

st.set_page_config(page_title="System Deep Dive", page_icon="🔬", layout="wide")

with st.sidebar:
    st.title("💧 AquaGuard")
    st.caption(f"Today: {dt_date.today().strftime('%d %b %Y')}")
    st.caption("ML Model: XGBoost | Threshold: 0.400")
    st.divider()
    st.markdown("Predicting Boil Water Alert risk 7 days ahead for 60 TasWater supply systems across Tasmania.")

summary = load_system_summary()
predictions = load_predictions()

system_options = sorted(summary["system_name"].tolist())
selected_name = st.sidebar.selectbox("Select Supply System", system_options)
days = st.sidebar.slider("History (days)", 30, 365, 90)

selected_row = summary[summary["system_name"] == selected_name].iloc[0]
system_id = selected_row["system_id"]
history = get_system_history(predictions, system_id, days)

st.title(f"🔬 System Deep Dive")

# --- Section A: System header ---
st.header(selected_name)

TIER_BADGE_COLORS = {
    "Very High Risk": "#FF0000",
    "High Risk":      "#FF6600",
    "Moderate Risk":  "#FFB300",
    "Low Risk":       "#00CC44",
}
risk_tier = selected_row["risk_tier"]
badge_color = TIER_BADGE_COLORS.get(risk_tier, "#888888")
st.markdown(
    f'<span style="background:{badge_color};color:white;padding:4px 14px;'
    f'border-radius:12px;font-weight:bold">{risk_tier}</span>',
    unsafe_allow_html=True,
)
st.markdown("")

hcol1, hcol2, hcol3, hcol4 = st.columns(4)
hcol1.metric("Region", selected_row["region"].title())
hcol2.metric("Population", f"{int(selected_row['population']):,}")
hcol3.metric("Catchment Type", selected_row["catchment_type"].title())
hcol4.metric("Treatment Type", selected_row["treatment_type"].replace("_", " ").title())

infra = float(selected_row["infra_score"])
infra_delta_color = "normal" if infra >= 6 else ("inverse" if infra < 5 else "off")
st.metric("Infrastructure Score", f"{infra:.1f} / 10", delta_color=infra_delta_color)

st.divider()

# --- Section B: Risk trend (dominant) ---
st.subheader(f"📉 Risk Score — Last {days} Days")
if len(history) == 0:
    st.warning(f"No data found for system '{selected_name}'.")
else:
    fig_trend = risk_trend_chart(history, selected_name)
    st.plotly_chart(fig_trend, use_container_width=True)

st.divider()

# --- Section C: Signal charts ---
st.subheader("🔬 Key Risk Signals")
sig1, sig2, sig3 = st.columns(3)
with sig1:
    st.plotly_chart(
        signal_chart(history, "rainfall_7day_mm", "#4A90D9", "7-day Rainfall (mm)"),
        use_container_width=True,
    )
with sig2:
    st.plotly_chart(
        signal_chart(history, "turbidity_7day_avg", "#A0522D", "7-day Turbidity (NTU)"),
        use_container_width=True,
    )
with sig3:
    st.plotly_chart(
        signal_chart(history, "chlorine_7day_avg", "#50C878", "7-day Chlorine (mg/L)"),
        use_container_width=True,
    )

st.divider()

# --- Section D: Accuracy panel ---
st.subheader(f"🎯 Model Accuracy — {selected_name}")
acc1, acc2, acc3, acc4, acc5 = st.columns(5)
acc1.metric("Precision", f"{selected_row['precision']:.3f}")
acc2.metric("Recall",    f"{selected_row['recall']:.3f}")
acc3.metric("Predicted BWAs", int(selected_row["total_predicted_bwas"]))
acc4.metric("Actual BWAs",    int(selected_row["total_actual_bwas"]))
acc5.metric("BWA Rate (%)",   f"{selected_row['bwa_rate_predicted_pct']:.2f}%")
