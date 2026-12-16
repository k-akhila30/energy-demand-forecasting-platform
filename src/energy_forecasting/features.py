"""Day-ahead (24h horizon) forecasting features.

Every lag/rolling feature uses only information available at least 24 hours
before the target hour, so a forecast for tomorrow can be produced today
without leakage.
"""
from __future__ import annotations

import polars as pl

FEATURES = [
    "client_code",
    "client_mean_kw",
    "hour",
    "dow",
    "month",
    "dayofyear",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "lag_24",
    "lag_48",
    "lag_72",
    "lag_168",
    "lag_336",
    "roll_mean_24_lag24",
    "roll_std_24_lag24",
    "roll_mean_168_lag24",
    "roll_max_168_lag24",
    "lag24_over_lag168",
    "lag24_over_roll168",
]


def add_features(long: pl.DataFrame, client_mean: pl.DataFrame) -> pl.DataFrame:
    df = long.sort(["client_id", "ts"]).join(client_mean, on="client_id", how="left")
    codes = {c: i for i, c in enumerate(sorted(long["client_id"].unique().to_list()))}
    df = df.with_columns(
        pl.col("client_id").replace_strict(codes, return_dtype=pl.Int32).alias("client_code"),
        pl.col("ts").dt.hour().alias("hour"),
        (pl.col("ts").dt.weekday() - 1).alias("dow"),  # Monday=0
        pl.col("ts").dt.month().alias("month"),
        pl.col("ts").dt.ordinal_day().alias("dayofyear"),
    )
    df = df.with_columns(
        (pl.col("dow") >= 5).cast(pl.Int8).alias("is_weekend"),
        (2 * 3.141592653589793 * pl.col("hour") / 24).sin().alias("hour_sin"),
        (2 * 3.141592653589793 * pl.col("hour") / 24).cos().alias("hour_cos"),
        (2 * 3.141592653589793 * pl.col("dayofyear") / 365.25).sin().alias("doy_sin"),
        (2 * 3.141592653589793 * pl.col("dayofyear") / 365.25).cos().alias("doy_cos"),
    )
    lag_exprs = [pl.col("kw").shift(h).over("client_id").alias(f"lag_{h}") for h in (24, 48, 72, 168, 336)]
    df = df.with_columns(lag_exprs)
    shifted = pl.col("kw").shift(24)
    df = df.with_columns(
        shifted.rolling_mean(24).over("client_id").alias("roll_mean_24_lag24"),
        shifted.rolling_std(24).over("client_id").alias("roll_std_24_lag24"),
        shifted.rolling_mean(168).over("client_id").alias("roll_mean_168_lag24"),
        shifted.rolling_max(168).over("client_id").alias("roll_max_168_lag24"),
    )
    df = df.with_columns(
        (pl.col("lag_24") / (pl.col("lag_168") + 1.0)).alias("lag24_over_lag168"),
        (pl.col("lag_24") / (pl.col("roll_mean_168_lag24") + 1.0)).alias("lag24_over_roll168"),
    )
    return df.drop_nulls(subset=FEATURES)
