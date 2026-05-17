from datetime import date
import streamlit as st

st.set_page_config(
    page_title="AquaGuard — TasWater Risk Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.title("💧 AquaGuard")
    st.caption(f"Today: {date.today().strftime('%d %b %Y')}")
    st.caption("ML Model: XGBoost | Threshold: 0.400")
    st.divider()
    st.markdown(
        "Predicting Boil Water Alert risk 7 days ahead for "
        "60 TasWater supply systems across Tasmania."
    )

st.title("💧 AquaGuard")
st.subheader("Boil Water Alert Early Warning System — TasWater Tasmania")
st.divider()

col1, col2, col3 = st.columns(3)
col1.metric("Systems Monitored", "60")
col2.metric("Model ROC-AUC", "0.757")
col3.metric("Data Coverage", "2015–2024")

st.markdown(
    "AquaGuard uses an XGBoost machine learning model trained on a decade of "
    "weather, river, and water quality data to predict Boil Water Alert risk "
    "7 days ahead for every TasWater supply system in Tasmania. "
    "The model was trained on historical data from 2015–2022 and evaluated on "
    "the unseen 2024 test set."
)

st.info("Use the sidebar to navigate between pages.")
