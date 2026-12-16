"""FastAPI day-ahead forecast service.

POST /forecast with the lag/calendar features for one client-hour (all lags
at least 24h old, exactly as in training) and get predicted mean kW.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import FEATURES
from .modeling import predict_kw

ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(title="Energy Demand Forecasting API", version="0.1.0")


class ForecastRequest(BaseModel):
    client_code: int = Field(ge=0)
    client_mean_kw: float = Field(gt=0)
    hour: int = Field(ge=0, le=23)
    dow: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    dayofyear: int = Field(ge=1, le=366)
    is_weekend: int = Field(ge=0, le=1)
    hour_sin: float
    hour_cos: float
    doy_sin: float
    doy_cos: float
    lag_24: float = Field(ge=0)
    lag_48: float = Field(ge=0)
    lag_72: float = Field(ge=0)
    lag_168: float = Field(ge=0)
    lag_336: float = Field(ge=0)
    roll_mean_24_lag24: float = Field(ge=0)
    roll_std_24_lag24: float = Field(ge=0)
    roll_mean_168_lag24: float = Field(ge=0)
    roll_max_168_lag24: float = Field(ge=0)
    lag24_over_lag168: float = Field(ge=0)
    lag24_over_roll168: float = Field(ge=0)


@lru_cache(maxsize=1)
def _model():
    import lightgbm as lgb

    path = ROOT / "models" / "lightgbm_forecaster.txt"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Model not trained yet; run the pipeline.")
    return lgb.Booster(model_file=str(path))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_file_present": (ROOT / "models" / "lightgbm_forecaster.txt").exists()}


@app.get("/model-info")
def model_info() -> dict:
    schema_path = ROOT / "models" / "feature_schema.json"
    schema = json.loads(schema_path.read_text()) if schema_path.exists() else {}
    return {"features": FEATURES, "target": "hourly mean kW, 24h horizon", **schema}


@app.post("/forecast")
def forecast(request: ForecastRequest) -> dict:
    values = request.model_dump()
    x = np.array([[values[name] for name in FEATURES]], dtype=np.float32)
    prediction = float(predict_kw(_model(), x)[0])
    return {"predicted_kw": round(prediction, 3), "horizon_hours": 24}
