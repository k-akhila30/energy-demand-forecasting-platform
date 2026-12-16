"""Streamlit dashboard: load analytics, segments and held-out forecasts."""
from pathlib import Path

import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Energy Demand Forecasting", layout="wide")
st.title("⚡ Energy Demand Forecasting Platform")
st.caption("Day-ahead hourly load forecasts for a 120-client cohort "
           "(UCI ElectricityLoadDiagrams20112014, Portugal, CC BY 4.0)")

metrics = pl.read_csv(PROCESSED / "model_metrics.csv").filter(pl.col("slice") == "overall")
cols = st.columns(len(metrics))
for col, row in zip(cols, metrics.iter_rows(named=True)):
    col.metric(row["model"], f"WAPE {row['wape_pct']:.2f}%", f"MAE {row['mae_kw']:.1f} kW")

st.subheader("Held-out test period: actual vs forecast (cohort total, Nov–Dec 2014)")
forecast = pl.read_csv(PROCESSED / "forecast_test_hourly.csv", try_parse_dates=True)
st.line_chart(forecast.to_pandas().set_index("ts")[["actual_kw", "lightgbm_kw", "seasonal_naive_168_kw"]])

threshold = st.slider("Peak-alert threshold (cohort total kW)",
                      float(forecast["actual_kw"].quantile(0.5)),
                      float(forecast["actual_kw"].max()),
                      float(forecast["actual_kw"].quantile(0.95)))
alerts = forecast.filter(pl.col("lightgbm_kw") >= threshold)
st.write(f"**{alerts.height} forecast hours** at or above the alert threshold "
         f"out of {forecast.height} test hours.")
st.dataframe(alerts.head(50))

st.subheader("Client segments (normalised load shape)")
st.dataframe(pl.read_csv(PROCESSED / "cluster_summary.csv"))
st.image(str(ROOT / "reports" / "figures" / "cluster_profiles.svg"))

st.subheader("Daily load profile: weekday vs weekend")
st.image(str(ROOT / "reports" / "figures" / "hourly_profile.svg"))
st.subheader("Seasonality")
st.image(str(ROOT / "reports" / "figures" / "monthly_trend.svg"))
