"""Download and load the UCI ElectricityLoadDiagrams20112014 dataset.

Source: Trindade, A. (2015). ElectricityLoadDiagrams20112014 [Dataset].
UCI Machine Learning Repository. DOI: 10.24432/C58C86. Licence: CC BY 4.0.
15-minute mean power (kW) for 370 clients in Portugal, 2011-2014.
Timestamps mark the end of each 15-minute interval; we shift them back
15 minutes and average to hourly mean kW labelled by hour start.
"""
from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import polars as pl

DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
RAW_NAME = "LD2011_2014.txt"


def download_dataset(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / RAW_NAME
    if target.exists() and target.stat().st_size > 100_000_000:
        return target
    archive = raw_dir / "electricityloaddiagrams20112014.zip"
    request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response, open(archive, "wb") as fh:
        shutil.copyfileobj(response, fh, length=1 << 20)
    with zipfile.ZipFile(archive) as zf:
        with zf.open(RAW_NAME) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    return target


def load_hourly_wide(raw_path: Path, start_year: int = 2012) -> pl.DataFrame:
    """Hourly mean kW per client (wide), from ``start_year`` onwards."""
    with open(raw_path, encoding="utf-8") as fh:
        header = fh.readline().strip().replace('"', "").split(";")
    clients = header[1:]
    lf = pl.scan_csv(
        raw_path,
        separator=";",
        decimal_comma=True,
        schema_overrides={c: pl.Float64 for c in clients},
    )
    lf = lf.rename({header[0]: "ts"}).with_columns(
        (pl.col("ts").str.to_datetime("%Y-%m-%d %H:%M:%S") - pl.duration(minutes=15))
        .dt.truncate("1h")
        .alias("ts")
    )
    hourly = (
        lf.filter(pl.col("ts") >= pl.datetime(start_year, 1, 1))
        .group_by("ts")
        .agg([pl.col(c).mean() for c in clients])
        .sort("ts")
        .collect()
    )
    return hourly


def client_stats(hourly: pl.DataFrame, since: str = "2013-01-01") -> pl.DataFrame:
    """Per-client mean load and non-zero coverage in the analysis window."""
    window = hourly.filter(pl.col("ts") >= pl.lit(since).str.to_datetime())
    rows = []
    for client in [c for c in hourly.columns if c != "ts"]:
        series = window[client]
        rows.append(
            {
                "client_id": client,
                "mean_kw": float(series.mean()),
                "nonzero_share": float((series > 0).mean()),
                "max_kw": float(series.max()),
            }
        )
    return pl.DataFrame(rows).sort("mean_kw")


def select_cohort(
    stats: pl.DataFrame,
    n_clients: int = 120,
    min_mean_kw: float = 5.0,
    max_mean_kw: float = 5000.0,
    min_nonzero_share: float = 0.99,
) -> list[str]:
    """Deterministic stratified cohort of stable small/mid-size clients.

    Clients above ``max_mean_kw`` (a handful of mega-consumers that would
    dominate every aggregate) and near-zero/inactive clients are excluded
    from the client-level model; they are still counted in the population
    concentration analytics. The cohort is evenly spaced across the
    mean-load ranking so small, medium and large clients are all present.
    """
    eligible = stats.filter(
        (pl.col("nonzero_share") >= min_nonzero_share)
        & (pl.col("mean_kw") >= min_mean_kw)
        & (pl.col("mean_kw") <= max_mean_kw)
    ).sort("mean_kw")
    if eligible.height <= n_clients:
        return eligible["client_id"].to_list()
    step = eligible.height / n_clients
    indices = [int(i * step) for i in range(n_clients)]
    return [eligible["client_id"][i] for i in indices]


def to_long(hourly: pl.DataFrame, clients: list[str], since: str = "2013-01-01") -> pl.DataFrame:
    long = (
        hourly.filter(pl.col("ts") >= pl.lit(since).str.to_datetime())
        .select(["ts", *clients])
        .unpivot(index="ts", on=clients, variable_name="client_id", value_name="kw")
        .sort(["client_id", "ts"])
    )
    return long
