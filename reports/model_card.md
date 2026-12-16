# Model card — Global LightGBM day-ahead load forecaster

## Task
Predict hourly mean power (kW) 24 hours ahead for each of 120 cohort clients
(UCI ElectricityLoadDiagrams20112014, Portugal). One global model across all
clients; target trained as log1p(kW) so large clients cannot dominate the
loss, predictions back-transformed with expm1 and clipped at 0.

## Features (all available ≥24h before the target hour)
Calendar (hour, weekday, month, day-of-year, weekend flag, sin/cos
encodings), client identity code and 2013 client mean load, lags at
24/48/72/168/336h, rolling mean/std/max over the 24h and 168h windows ending
24h before the target, and lag ratios. No same-day information is used.

## Training / evaluation protocol
- Train Jan 2013–Sep 2014, early stopping on Oct 2014 (best iteration 495),
  refit through Oct 2014, single evaluation on Nov–Dec 2014
  (175,680 client-hours).
- Expanding-window backtests on Jun, Jul, Aug 2014 (fixed 500 rounds).
- Baselines: seasonal naive lag-24h and lag-168h.

## Results (held-out test, client-hour level)
| Model | MAE kW | RMSE kW | WAPE | sMAPE | Bias |
|---|---:|---:|---:|---:|---:|
| Seasonal naive 24h | 29.42 | 90.52 | 9.44% | 12.76% | +0.30% |
| Seasonal naive 168h | 29.63 | 86.30 | 9.51% | 11.33% | +1.89% |
| LightGBM | 22.57 | 60.55 | 7.24% | 9.27% | −0.45% |

Portfolio-aggregated WAPE: LightGBM 2.52% vs seasonal-naive-168 4.13%.
Backtest WAPE (LightGBM vs naive-168): Jun 8.36/11.74, Jul 7.35/8.95,
Aug 6.45/8.68.

## Error analysis
- Best accuracy during the evening peak (WAPE 6.09–6.18% at 18:00–20:00)
  and on the top load decile (6.57%); worst overnight (9.31% at 00:00),
  where absolute error is small (MAE 19.1 kW).
- Weekend WAPE 6.62% beats weekday 7.51%, consistent with steadier
  continuous-process load.
- Slight systematic under-forecast (−0.45% bias, −0.71% on top decile),
  typical of log-target training without bias correction; acceptable for
  planning, flagged for reserve-margin use.
- Gain importance: lag_168 67.4%, lag_336 17.9%, lag_24 13.0%; calendar and
  rolling features contribute the remainder.

## Limitations
No weather/holiday/price covariates; point forecasts only (no intervals);
client_code does not transfer to unseen clients; mega-consumers
(>5,000 kW mean) and inactive clients are outside the modelled cohort;
2013–2014 patterns may not reflect the current grid. Not suitable as the
sole input to safety-critical grid operations.
