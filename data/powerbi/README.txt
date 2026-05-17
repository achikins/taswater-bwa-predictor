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
