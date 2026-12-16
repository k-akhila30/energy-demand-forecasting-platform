# ⚡ Energy Demand Forecasting Platform

**Day-ahead hourly electricity demand forecasting and load analytics** for a
120-client cohort, built end to end: reproducible data pipeline → load-profile
analytics → client segmentation → backtested ML forecaster → Streamlit
dashboard + FastAPI service.

> **Headline result:** on the untouched Nov–Dec 2014 test period, a global
> LightGBM forecaster cuts client-level WAPE to **7.24%** vs **9.51%** for a
> seasonal-naive (same hour last week) baseline — a **23.8% error reduction**.
> Aggregated to portfolio level, WAPE is **2.52% vs 4.13%**.

![Actual vs forecast](reports/figures/actual_vs_forecast.svg)

## The decision this informs

A utility / energy retailer planning tomorrow's supply, staffing and
demand-response calls needs (1) a reliable day-ahead load forecast per client
and for the portfolio, and (2) to know *which* clients drive the peak and
*when* their load shapes peak. This platform answers both: it forecasts every
client-hour 24 hours ahead using only information available today, and
segments clients by normalised load shape so peak-shaving programmes can
target the right segment at the right hour.

## Key findings (measured, 2013–2014)

- **Summer drives the peak.** Cohort mean load rises from 36,487 kW in
  Jan 2014 to 47,497 kW in Jul 2013 (+30%). The all-time cohort peak is
  **77,506 kW on 2013-07-06 17:00**; every one of the top-20 peak days falls
  in June–August. Load factor (mean ÷ peak) is **0.51**, so capacity sized
  for the peak sits half-idle on average.
- **Weekends bring no relief.** Mean load per client is 331.5 kW on weekdays
  vs 330.4 kW on weekends — this is continuous, industrial-style demand, not
  office load. Planning assumptions borrowed from commercial buildings would
  under-forecast every Saturday and Sunday.
- **A long evening plateau, not a spike.** Weekday load troughs at 04:00
  (171 kW/client) and peaks at 18:00 (449 kW/client, 2.6×), staying above
  430 kW from 13:00 to 20:00. Demand response must shave a plateau, not clip
  a needle.
- **Load is highly concentrated.** Among the 327 stable clients in the source
  data, the top 10 alone account for **55.2%** of mean load. A handful of
  mega-consumers (>5,000 kW mean) are therefore analysed for concentration
  but excluded from the client-level model cohort (see Data).
- **Four load-shape segments** (K-Means on normalised 24h profiles):
  *Evening peaking (flat)* — 63 clients, 56.2% of cohort load;
  *Evening peaking (sharp)* — 18 large clients, 31.5% of load, the prime
  demand-response target; *Late-evening peaking (sharp)* — 30 clients, 9.5%;
  *Midday peaking (flat)* — 9 clients, 2.8%.

![Load profile](reports/figures/hourly_profile.svg)
![Client segments](reports/figures/cluster_profiles.svg)

## Model results

Forecast task: predict hourly mean kW **24 hours ahead** for each client.
All lag/rolling features are ≥24h old at prediction time (no leakage).
Train: Jan 2013–Sep 2014 · early-stopping validation: Oct 2014 · refit
through Oct · **test: Nov–Dec 2014 (175,680 client-hours), touched once.**

| Model | MAE (kW) | RMSE (kW) | WAPE | sMAPE | Bias |
|---|---:|---:|---:|---:|---:|
| Seasonal naive (lag 24h) | 29.42 | 90.52 | 9.44% | 12.76% | +0.30% |
| Seasonal naive (lag 168h) | 29.63 | 86.30 | 9.51% | 11.33% | +1.89% |
| **LightGBM (global, log-target)** | **22.57** | **60.55** | **7.24%** | **9.27%** | **−0.45%** |

- **Backtesting:** expanding-window monthly folds (Jun/Jul/Aug 2014) give
  LightGBM WAPE 8.36% / 7.35% / 6.45% vs seasonal-naive 11.74% / 8.95% /
  8.68% — the improvement is consistent, not a lucky test window.
- **Error where it matters:** WAPE is lowest during the evening peak
  (6.09% at 20:00, 6.18% at 18:00) and on the highest-load decile of hours
  (6.57%); it is highest overnight (9.31% at 00:00), when absolute load — and
  the cost of error — is smallest. Slight peak under-forecast bias (−0.71%
  on the top decile) is documented in the model card.
- **What drives the forecast:** lag 168h (same hour last week) contributes
  67.4% of gain, lag 336h 17.9%, lag 24h 13.0% — weekly seasonality is the
  dominant signal, exactly as the analytics suggest.

![Error by hour](reports/figures/error_by_hour.svg)

## Architecture

```mermaid
flowchart LR
    A[UCI dataset<br/>15-min kW, 370 clients] --> B[Polars pipeline<br/>hourly aggregation]
    B --> C[Cohort selection<br/>120 stable clients]
    C --> D[Analytics<br/>profiles · peaks · K-Means segments]
    C --> E[Features<br/>lags ≥24h · rolling · calendar]
    E --> F[Seasonal-naive baselines]
    E --> G[Global LightGBM<br/>log1p target]
    F --> H[Backtests + held-out test]
    G --> H
    G --> I[FastAPI /forecast]
    D --> J[Streamlit dashboard]
    H --> J
```

## Data

- **Source:** Trindade, A. (2015). *ElectricityLoadDiagrams20112014*
  [Dataset]. UCI Machine Learning Repository.
  DOI [10.24432/C58C86](https://doi.org/10.24432/C58C86). Licence **CC BY 4.0**.
- 15-minute mean power (kW) for 370 clients in Portugal, 2011–2014. Raw data
  (~249 MB zip) is **not committed**; `scripts/download_data.py` fetches it.
- Timestamps mark interval end; they are shifted back 15 minutes and averaged
  to hourly mean kW labelled by hour start. Analysis window: 2013–2014.
- **Cohort:** 327 clients are non-zero ≥99% of hours in 2013–2014. The model
  cohort is a deterministic stratified sample of 120 stable clients with mean
  load 5–5,000 kW, evenly spaced across the load ranking. Mega-consumers and
  inactive clients are excluded from client-level modelling (they would
  dominate every aggregate) but counted in the concentration analytics.
- Refresh path: re-run the pipeline against a newer extract with the same
  schema; cohort selection, features and evaluation are fully scripted.
  See `reports/data_notes.md` for caveats (naive timestamps, no weather).

## How to run

```bash
pip install -e ".[dev]"          # Python >= 3.11
python scripts/download_data.py  # fetch UCI data into data/raw/
python -m energy_forecasting.pipeline   # analytics + training + reports
pytest -q                        # 4 tests
streamlit run app/streamlit_app.py      # dashboard
uvicorn energy_forecasting.api:app --port 8000   # forecast API
docker build -t energy-forecast . && docker run -p 8000:8000 energy-forecast
```

The committed `data/processed/` tables, figures and trained model let the
dashboard and API run immediately without the raw download. A GitHub Actions
workflow template is in `docs/ci.yml.template` (copy to
`.github/workflows/ci.yml` to enable CI).

### API example

```bash
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' -d '{
  "client_code": 0, "client_mean_kw": 120.0, "hour": 11, "dow": 2,
  "month": 11, "dayofyear": 310, "is_weekend": 0,
  "hour_sin": -0.26, "hour_cos": -0.97, "doy_sin": -0.85, "doy_cos": 0.53,
  "lag_24": 150.0, "lag_48": 145.0, "lag_72": 140.0, "lag_168": 148.0,
  "lag_336": 142.0, "roll_mean_24_lag24": 120.0, "roll_std_24_lag24": 35.0,
  "roll_mean_168_lag24": 118.0, "roll_max_168_lag24": 210.0,
  "lag24_over_lag168": 1.01, "lag24_over_roll168": 1.27}'
# {"predicted_kw": ..., "horizon_hours": 24}
```

## Repository structure

```
src/energy_forecasting/  data.py · features.py · analytics.py · modeling.py · pipeline.py · api.py
app/streamlit_app.py     dashboard (metrics, forecast, peak alerts, segments)
scripts/download_data.py UCI download
data/processed/          committed analytics + metrics tables (CSV)
models/                  trained LightGBM model + feature schema
reports/                 metrics.json, model card, data notes, figures (SVG)
tests/                   feature-leakage, metrics, cohort and API tests
```

## Limitations & next steps

- No weather, holiday or price covariates — the obvious next accuracy lever,
  especially for summer peaks (temperature-driven load).
- Point forecasts only; add quantile regression for prediction intervals and
  reserve-margin planning.
- `client_code` does not generalise to unseen clients; cold-start clients
  need a fallback (client-mean + lag features only) or retraining.
- 2013–2014 Portuguese load patterns are not today's grid; treat absolute
  levels as historical, the method as transferable.
- Log-target training slightly under-forecasts peaks (−0.45% overall bias);
  a bias-correction or Tweedie objective is a measured next experiment.

See `reports/model_card.md` for the full evaluation and error analysis.
