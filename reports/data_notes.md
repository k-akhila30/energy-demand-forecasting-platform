# Data notes

- Source: UCI ElectricityLoadDiagrams20112014 (DOI 10.24432/C58C86),
  CC BY 4.0. 15-minute mean kW, 370 clients, Portugal, 2011-01-01 to
  2015-01-01 (interval-end timestamps).
- Processing: timestamps shifted back 15 minutes, averaged to hourly mean kW
  labelled by hour start; analysis window 2013-01-01–2014-12-31.
  Timestamps are naive local time with no daylight-saving adjustment in the
  source (the hourly index is continuous); hour-of-day effects should be
  read with that caveat.
- Zero readings are treated as genuine zero consumption; client stability is
  measured as the share of non-zero hours. 327/370 clients are non-zero in
  ≥99% of 2013–2014 hours.
- Cohort: deterministic stratified sample of 120 stable clients with mean
  load 5–5,000 kW, evenly spaced across the mean-load ranking. Six clients
  above 5,000 kW mean (largest ≈48,500 kW) dominate population aggregates
  (top-10 stable clients = 55.2% of load) and are excluded from client-level
  modelling but included in concentration analytics.
- No weather, holiday, tariff or client-metadata fields exist in the source;
  segments are inferred from load shape only and labelled descriptively.
- Raw data is not committed (249 MB); `scripts/download_data.py` reproduces
  it. Processed tables in `data/processed/` are derived aggregates.
