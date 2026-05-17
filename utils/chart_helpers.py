import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

RISK_TIER_COLORS = {
    "Very High Risk": "#FF0000",
    "High Risk":      "#FF6600",
    "Moderate Risk":  "#FFB300",
    "Low Risk":       "#00CC44",
}

FEATURE_GROUP_COLORS = {
    "Weather":         "#4A90D9",
    "River/Catchment": "#7B68EE",
    "Water Quality":   "#50C878",
    "Interaction":     "#FF6B6B",
    "Lag":             "#FFD700",
    "Temporal":        "#DDA0DD",
    "System":          "#98D8C8",
    "Other":           "#AAAAAA",
}


def risk_map(summary_df: pd.DataFrame) -> go.Figure:
    """Scatter mapbox of all 60 systems coloured by risk tier, sized by population."""
    fig = px.scatter_mapbox(
        summary_df,
        lat="latitude",
        lon="longitude",
        color="risk_tier",
        size="population",
        hover_name="system_name",
        hover_data={
            "region": True,
            "population": True,
            "avg_risk_score": ":.3f",
            "high_risk_days": True,
            "risk_tier": True,
            "bwa_rate_predicted_pct": ":.2f",
            "latitude": False,
            "longitude": False,
        },
        color_discrete_map=RISK_TIER_COLORS,
        mapbox_style="carto-darkmatter",
        zoom=6,
        center={"lat": -41.8, "lon": 146.8},
        height=500,
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title_text="Risk Tier")
    return fig


def risk_trend_chart(history_df: pd.DataFrame, system_name: str, threshold: float = 0.400) -> go.Figure:
    """Line chart of daily risk score for one system with BWA event markers."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=history_df["date"],
        y=history_df["risk_score"],
        mode="lines",
        name="Risk Score",
        line=dict(color="#4A90D9", width=2),
    ))

    actual_bwa = history_df[history_df["actual_bwa"] == 1]
    fig.add_trace(go.Scatter(
        x=actual_bwa["date"],
        y=actual_bwa["risk_score"],
        mode="markers",
        name="Actual BWA",
        marker=dict(color="#FF0000", size=8, symbol="circle"),
    ))

    pred_bwa = history_df[history_df["predicted_bwa"] == 1]
    fig.add_trace(go.Scatter(
        x=pred_bwa["date"],
        y=pred_bwa["risk_score"],
        mode="markers",
        name="Predicted BWA",
        marker=dict(color="#FF8800", size=8, symbol="triangle-up"),
    ))

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#FF4444",
        annotation_text=f"Alert threshold ({threshold})",
        annotation_position="top right",
    )
    fig.add_hline(
        y=0.20,
        line_dash="dash",
        line_color="#00CC44",
        annotation_text="Low risk boundary (0.20)",
        annotation_position="bottom right",
    )
    fig.add_hrect(y0=threshold, y1=1.0, fillcolor="red", opacity=0.05, line_width=0)

    fig.update_layout(
        title=f"{system_name} — BWA Risk Score Trend",
        xaxis_title="Date",
        yaxis_title="Risk Score",
        yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
    )
    return fig


def signal_chart(history_df: pd.DataFrame, col: str, color: str, title: str) -> go.Figure:
    """Compact line chart for a single environmental signal."""
    fig = px.line(
        history_df,
        x="date",
        y=col,
        title=title,
        color_discrete_sequence=[color],
    )
    fig.update_layout(
        height=180,
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0),
        yaxis_title="",
        xaxis_title="",
    )
    return fig


def risk_distribution_chart(predictions_2024_df: pd.DataFrame) -> go.Figure:
    """Stacked area chart — daily risk level distribution across all systems in 2024."""
    risk_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    color_map = {
        "CRITICAL": "#FF0000",
        "HIGH":     "#FF6600",
        "MEDIUM":   "#FFB300",
        "LOW":      "#00CC44",
    }

    daily = (
        predictions_2024_df.groupby(["date", "risk_level"])
        .size()
        .reset_index(name="count")
    )

    fig = px.area(
        daily,
        x="date",
        y="count",
        color="risk_level",
        color_discrete_map=color_map,
        category_orders={"risk_level": risk_order},
        title="Daily Risk Level Distribution Across 60 Systems",
        labels={"count": "Number of Systems", "date": "Date", "risk_level": "Risk Level"},
    )
    fig.update_layout(height=350, legend_title_text="Risk Level")
    return fig


def regional_bar(summary_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of mean risk score by region, sorted descending."""
    regional = (
        summary_df.groupby("region")["avg_risk_score"]
        .mean()
        .reset_index()
        .sort_values("avg_risk_score", ascending=True)
    )

    fig = px.bar(
        regional,
        x="avg_risk_score",
        y="region",
        orientation="h",
        color="avg_risk_score",
        color_continuous_scale="RdYlGn_r",
        title="Average Risk Score by Region",
        labels={"avg_risk_score": "Avg Risk Score", "region": "Region"},
    )
    fig.update_layout(height=350, coloraxis_showscale=False)
    return fig


def feature_importance_bar(fi_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of top-20 features by rank order (equal-width bars)."""
    top20 = fi_df[fi_df["top_20_flag"] == 1].copy()
    top20 = top20.sort_values("rank", ascending=False)
    top20["bar_value"] = 21 - top20["rank"]

    fig = px.bar(
        top20,
        x="bar_value",
        y="feature_name",
        color="feature_group",
        orientation="h",
        color_discrete_map=FEATURE_GROUP_COLORS,
        title="Top 20 Features by XGBoost Rank",
        labels={"bar_value": "Relative Rank (20 = highest)", "feature_name": "Feature", "feature_group": "Group"},
        height=600,
    )
    fig.update_layout(
        xaxis=dict(showticklabels=False, title="Relative Importance (longer bar = higher rank)"),
        legend_title_text="Feature Group",
    )
    return fig


def feature_group_donut(fi_df: pd.DataFrame) -> go.Figure:
    """Donut chart showing count of features per group."""
    group_counts = (
        fi_df.groupby("feature_group")
        .size()
        .reset_index(name="count")
    )

    fig = px.pie(
        group_counts,
        names="feature_group",
        values="count",
        hole=0.4,
        color="feature_group",
        color_discrete_map=FEATURE_GROUP_COLORS,
        title="Features by Group",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(showlegend=False, height=400)
    return fig
