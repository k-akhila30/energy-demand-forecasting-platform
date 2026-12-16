from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from energy_forecasting.data import select_cohort
from energy_forecasting.features import FEATURES, add_features
from energy_forecasting.modeling import regression_metrics


def _synthetic_long(hours=24 * 30):
    start = datetime(2014, 1, 1)
    rows = []
    for client, base in [("MT_001", 100.0), ("MT_002", 50.0)]:
        for h in range(hours):
            rows.append({"ts": start + timedelta(hours=h), "client_id": client,
                         "kw": base + (h % 24)})
    return pl.DataFrame(rows)


def test_lag_features_use_only_past_24h_plus():
    long = _synthetic_long()
    means = long.group_by("client_id").agg(pl.col("kw").mean().alias("client_mean_kw"))
    featured = add_features(long, means)
    row = featured.filter((pl.col("client_id") == "MT_001")).row(0, named=True)
    # First surviving row is 14 days in (lag_336); lag_24 is exactly yesterday.
    assert row["lag_24"] == pytest.approx(row["kw"])
    assert row["lag_168"] == pytest.approx(row["kw"])
    assert set(FEATURES) <= set(featured.columns)
    assert featured.height == 2 * (24 * 30 - 336)


def test_metrics_known_values():
    m = regression_metrics(np.array([100.0, 200.0]), np.array([110.0, 190.0]))
    assert m["mae_kw"] == pytest.approx(10.0)
    assert m["wape_pct"] == pytest.approx(20 / 300 * 100)
    assert m["bias_pct"] == pytest.approx(0.0)


def test_cohort_selection_is_stratified_and_filtered():
    stats = pl.DataFrame({
        "client_id": [f"MT_{i:03d}" for i in range(50)],
        "mean_kw": [float(10 * (i + 1)) for i in range(50)],
        "nonzero_share": [1.0] * 48 + [0.5, 1.0],
        "max_kw": [1000.0] * 50,
    })
    cohort = select_cohort(stats, n_clients=10, max_mean_kw=400)
    assert len(cohort) == 10
    assert "MT_048" not in cohort  # inactive
    assert "MT_049" not in cohort  # above max mean


def test_api_health_and_forecast():
    from pathlib import Path

    from fastapi.testclient import TestClient

    from energy_forecasting.api import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    if not (Path(__file__).parents[1] / "models" / "lightgbm_forecaster.txt").exists():
        pytest.skip("model not trained")
    payload = {
        "client_code": 0, "client_mean_kw": 120.0, "hour": 11, "dow": 2,
        "month": 11, "dayofyear": 310, "is_weekend": 0,
        "hour_sin": -0.26, "hour_cos": -0.97, "doy_sin": -0.85, "doy_cos": 0.53,
        "lag_24": 150.0, "lag_48": 145.0, "lag_72": 140.0, "lag_168": 148.0,
        "lag_336": 142.0, "roll_mean_24_lag24": 120.0, "roll_std_24_lag24": 35.0,
        "roll_mean_168_lag24": 118.0, "roll_max_168_lag24": 210.0,
        "lag24_over_lag168": 1.01, "lag24_over_roll168": 1.27,
    }
    response = client.post("/forecast", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_kw"] > 0
