"""Load-profile analytics and client segmentation."""
from __future__ import annotations

import numpy as np
import polars as pl


def hourly_profile(long: pl.DataFrame) -> pl.DataFrame:
    return (
        long.with_columns(
            pl.col("ts").dt.hour().alias("hour"),
            (pl.col("ts").dt.weekday() >= 6).alias("is_weekend"),
        )
        .group_by(["hour", "is_weekend"])
        .agg(pl.col("kw").mean().alias("mean_kw_per_client"))
        .sort(["is_weekend", "hour"])
    )


def heatmap_table(long: pl.DataFrame) -> pl.DataFrame:
    return (
        long.with_columns(
            pl.col("ts").dt.hour().alias("hour"),
            (pl.col("ts").dt.weekday() - 1).alias("dow"),
        )
        .group_by(["dow", "hour"])
        .agg(pl.col("kw").mean().alias("mean_kw_per_client"))
        .sort(["dow", "hour"])
    )


def monthly_summary(long: pl.DataFrame) -> pl.DataFrame:
    hourly_total = long.group_by("ts").agg(pl.col("kw").sum().alias("total_kw")).sort("ts")
    return (
        hourly_total.group_by_dynamic("ts", every="1mo")
        .agg(
            pl.col("total_kw").mean().alias("mean_total_kw"),
            pl.col("total_kw").max().alias("peak_total_kw"),
            (pl.col("total_kw").sum() / 1000).alias("energy_mwh"),
        )
        .rename({"ts": "month"})
    )


def peak_days(long: pl.DataFrame, n: int = 20) -> pl.DataFrame:
    hourly_total = long.group_by("ts").agg(pl.col("kw").sum().alias("total_kw")).sort("ts")
    return (
        hourly_total.group_by_dynamic("ts", every="1d")
        .agg(
            pl.col("total_kw").max().alias("daily_peak_kw"),
            (pl.col("total_kw").sum() / 1000).alias("daily_energy_mwh"),
        )
        .rename({"ts": "date"})
        .sort("daily_peak_kw", descending=True)
        .head(n)
    )


def _cluster_label(centroid_profile: np.ndarray, used: set[str]) -> str:
    peak_hour = int(np.argmax(centroid_profile))
    if peak_hour < 7:
        base = "Night / early-morning peaking"
    elif peak_hour < 11:
        base = "Morning peaking"
    elif peak_hour < 16:
        base = "Midday peaking"
    elif peak_hour < 20:
        base = "Evening peaking"
    else:
        base = "Late-evening peaking"
    flatness = "flat" if centroid_profile.max() < 1.35 else "sharp"
    label = f"{base} ({flatness})"
    if label in used:
        label = f"{label} #{len(used) + 1}"
    used.add(label)
    return label


def cluster_clients(long: pl.DataFrame, k: int = 4, seed: int = 42):
    """K-Means on each client's normalised 24h load shape.

    Normalising by the client's own mean separates *when* a client uses
    power from *how much* it uses, which is what demand-response and
    time-of-use programmes actually target.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    profile = (
        long.with_columns(pl.col("ts").dt.hour().alias("hour"))
        .group_by(["client_id", "hour"])
        .agg(pl.col("kw").mean().alias("mean_kw"))
        .sort(["client_id", "hour"])
    )
    clients = sorted(profile["client_id"].unique().to_list())
    matrix = np.zeros((len(clients), 24))
    for i, client in enumerate(clients):
        values = profile.filter(pl.col("client_id") == client).sort("hour")["mean_kw"].to_numpy()
        matrix[i] = values / values.mean()
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(
        StandardScaler().fit_transform(matrix)
    )
    used: set[str] = set()
    names = {}
    for cluster in range(k):
        names[cluster] = _cluster_label(matrix[labels == cluster].mean(axis=0), used)
    client_clusters = pl.DataFrame(
        {
            "client_id": clients,
            "cluster": [int(x) for x in labels],
            "segment": [names[int(x)] for x in labels],
        }
    )
    stats = (
        long.group_by("client_id")
        .agg(pl.col("kw").mean().alias("mean_kw"), pl.col("kw").max().alias("peak_kw"))
        .join(client_clusters, on="client_id")
    )
    summary = (
        stats.group_by(["cluster", "segment"])
        .agg(
            pl.len().alias("clients"),
            pl.col("mean_kw").mean().alias("avg_mean_kw"),
            pl.col("mean_kw").sum().alias("segment_mean_kw"),
            pl.col("peak_kw").mean().alias("avg_peak_kw"),
        )
        .with_columns(
            (pl.col("segment_mean_kw") / pl.col("segment_mean_kw").sum() * 100).alias(
                "share_of_cohort_load_pct"
            )
        )
        .sort("cluster")
    )
    profile_rows = []
    for cluster in range(k):
        centroid = matrix[labels == cluster].mean(axis=0)
        for hour in range(24):
            profile_rows.append(
                {"cluster": cluster, "segment": names[cluster], "hour": hour,
                 "normalised_load": float(centroid[hour])}
            )
    return client_clusters, summary, pl.DataFrame(profile_rows)
