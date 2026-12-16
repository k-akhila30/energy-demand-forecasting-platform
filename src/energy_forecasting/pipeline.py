"""End-to-end pipeline: download -> cohort -> analytics -> models -> reports."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from .analytics import cluster_clients, heatmap_table, hourly_profile, monthly_summary, peak_days
from .data import client_stats, download_dataset, load_hourly_wide, select_cohort, to_long
from .features import FEATURES, add_features
from .modeling import predict_kw, regression_metrics, train_lightgbm

ROOT = Path(__file__).resolve().parents[2]
TEAL, AMBER, SLATE, RED = "#0f766e", "#d97706", "#64748b", "#b91c1c"


def _save_charts(out: Path, profile, heat, monthly, cluster_profiles, forecast, err_hour, importance):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for weekend, label, color in [(False, "Weekday", TEAL), (True, "Weekend", AMBER)]:
        sub = profile.filter(pl.col("is_weekend") == weekend).sort("hour")
        ax.plot(sub["hour"], sub["mean_kw_per_client"], marker="o", ms=3, label=label, color=color)
    ax.set(xlabel="Hour of day", ylabel="Mean kW per client", title="Average daily load profile")
    ax.set_xticks(range(0, 24, 2)); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "hourly_profile.svg"); plt.close(fig)

    grid = np.zeros((7, 24))
    for row in heat.iter_rows(named=True):
        grid[row["dow"], row["hour"]] = row["mean_kw_per_client"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    img = ax.imshow(grid, aspect="auto", cmap="YlGnBu")
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2)); ax.set(xlabel="Hour of day", title="Mean kW per client by weekday and hour")
    fig.colorbar(img, ax=ax, shrink=0.9); fig.tight_layout()
    fig.savefig(out / "weekday_hour_heatmap.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(monthly["month"].to_list(), monthly["mean_total_kw"], color=TEAL, marker="o", ms=3, label="Mean load")
    ax.plot(monthly["month"].to_list(), monthly["peak_total_kw"], color=RED, marker="o", ms=3, label="Monthly peak")
    ax.set(ylabel="Cohort total kW", title="Seasonality: mean vs peak cohort load by month")
    ax.legend(frameon=False); fig.autofmt_xdate(rotation=30); fig.tight_layout()
    fig.savefig(out / "monthly_trend.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for segment in cluster_profiles["segment"].unique(maintain_order=True).to_list():
        sub = cluster_profiles.filter(pl.col("segment") == segment).sort("hour")
        ax.plot(sub["hour"], sub["normalised_load"], marker="o", ms=3, label=segment)
    ax.axhline(1.0, color=SLATE, ls="--", lw=1)
    ax.set(xlabel="Hour of day", ylabel="Load / client mean", title="Client segments by normalised load shape")
    ax.set_xticks(range(0, 24, 2)); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "cluster_profiles.svg"); plt.close(fig)

    tail = forecast.tail(24 * 14)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(tail["ts"].to_list(), tail["actual_kw"], color=SLATE, lw=1.4, label="Actual")
    ax.plot(tail["ts"].to_list(), tail["lightgbm_kw"], color=TEAL, lw=1.4, label="LightGBM day-ahead")
    ax.plot(tail["ts"].to_list(), tail["seasonal_naive_168_kw"], color=AMBER, lw=1, ls="--", label="Seasonal naive (lag 168h)")
    ax.set(ylabel="Cohort total kW", title="Held-out test forecast, final 14 days (Dec 2014)")
    ax.legend(frameon=False); fig.autofmt_xdate(rotation=30); fig.tight_layout()
    fig.savefig(out / "actual_vs_forecast.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(err_hour["hour"].to_list(), err_hour["wape_pct"].to_list(), color=TEAL)
    ax.set(xlabel="Hour of day", ylabel="WAPE (%)", title="LightGBM test error by hour of day")
    ax.set_xticks(range(0, 24, 2)); fig.tight_layout()
    fig.savefig(out / "error_by_hour.svg"); plt.close(fig)

    top = importance.head(12).reverse()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(top["feature"].to_list(), top["gain_share_pct"].to_list(), color=TEAL)
    ax.set(xlabel="Share of total gain (%)", title="LightGBM feature importance (gain)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.svg"); plt.close(fig)


def _xy(df: pl.DataFrame):
    return df.select(FEATURES).to_numpy().astype(np.float32), df["kw"].to_numpy()


def run(root: Path = ROOT) -> dict:
    raw_path = download_dataset(root / "data" / "raw")
    print(f"Raw data: {raw_path}", flush=True)
    hourly = load_hourly_wide(raw_path)
    stats = client_stats(hourly)
    cohort = select_cohort(stats)
    stable = stats.filter(pl.col("nonzero_share") >= 0.99)
    print(f"Clients total={stats.height} stable={stable.height} cohort={len(cohort)}", flush=True)

    long = to_long(hourly, cohort)
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    profile = hourly_profile(long)
    heat = heatmap_table(long)
    monthly = monthly_summary(long)
    peaks = peak_days(long)
    client_clusters, cluster_summary, cluster_profiles = cluster_clients(long)
    for name, frame in [
        ("hourly_profile", profile), ("weekday_hour_heatmap", heat),
        ("monthly_summary", monthly), ("peak_days", peaks),
        ("client_clusters", client_clusters), ("cluster_summary", cluster_summary),
        ("cluster_profiles", cluster_profiles),
    ]:
        frame.write_csv(processed / f"{name}.csv")

    # Client scale feature from 2013 only: known before every backtest/test fold.
    client_mean = (
        long.filter(pl.col("ts") < datetime(2014, 1, 1))
        .group_by("client_id")
        .agg(pl.col("kw").mean().alias("client_mean_kw"))
    )
    featured = add_features(long, client_mean)

    # Expanding-window monthly backtests (fixed rounds) before the final test.
    backtest_rows = []
    for fold_start, fold_end in [(datetime(2014, 6, 1), datetime(2014, 7, 1)),
                                 (datetime(2014, 7, 1), datetime(2014, 8, 1)),
                                 (datetime(2014, 8, 1), datetime(2014, 9, 1))]:
        train = featured.filter(pl.col("ts") < fold_start)
        test = featured.filter((pl.col("ts") >= fold_start) & (pl.col("ts") < fold_end))
        x_tr, y_tr = _xy(train); x_te, y_te = _xy(test)
        model = train_lightgbm(x_tr, y_tr, num_boost_round=500)
        for name, pred in [("seasonal_naive_168", test["lag_168"].to_numpy()),
                           ("lightgbm", predict_kw(model, x_te))]:
            backtest_rows.append({"fold_test_month": fold_start.strftime("%Y-%m"),
                                  "model": name, **regression_metrics(y_te, pred)})
        print(f"Backtest {fold_start:%Y-%m} done", flush=True)
    backtest = pl.DataFrame(backtest_rows)
    backtest.write_csv(processed / "backtest_metrics.csv")

    # Final model: early stopping on Oct 2014, refit through Oct, test Nov-Dec.
    train = featured.filter(pl.col("ts") < datetime(2014, 10, 1))
    valid = featured.filter((pl.col("ts") >= datetime(2014, 10, 1)) & (pl.col("ts") < datetime(2014, 11, 1)))
    test = featured.filter(pl.col("ts") >= datetime(2014, 11, 1))
    x_tr, y_tr = _xy(train); x_va, y_va = _xy(valid); x_te, y_te = _xy(test)
    probe = train_lightgbm(x_tr, y_tr, x_va, y_va)
    best_iter = int(probe.best_iteration or 500)
    print(f"Early stopping best_iteration={best_iter}", flush=True)
    x_full = np.vstack([x_tr, x_va]); y_full = np.concatenate([y_tr, y_va])
    model = train_lightgbm(x_full, y_full, num_boost_round=best_iter)
    pred = predict_kw(model, x_te)

    models_dir = root / "models"; models_dir.mkdir(exist_ok=True)
    model.save_model(str(models_dir / "lightgbm_forecaster.txt"))
    (models_dir / "feature_schema.json").write_text(json.dumps(
        {"features": FEATURES, "target": "kw (hourly mean, day-ahead 24h horizon)",
         "best_iteration": best_iter,
         "client_codes": {c: i for i, c in enumerate(sorted(cohort))}}, indent=2))

    predictions = {
        "seasonal_naive_24": test["lag_24"].to_numpy(),
        "seasonal_naive_168": test["lag_168"].to_numpy(),
        "lightgbm": pred,
    }
    metric_rows = [{"model": name, "slice": "overall", **regression_metrics(y_te, p)}
                   for name, p in predictions.items()]
    dow = test["dow"].to_numpy(); high = y_te >= np.quantile(y_te, 0.9)
    for slice_name, mask in [("weekday", dow < 5), ("weekend", dow >= 5),
                             ("high_load_top_decile", high)]:
        for name, p in predictions.items():
            metric_rows.append({"model": name, "slice": slice_name,
                                **regression_metrics(y_te[mask], p[mask])})
    metrics = pl.DataFrame(metric_rows)
    metrics.write_csv(processed / "model_metrics.csv")

    forecast = (
        test.select(["ts", "kw", "lag_168"])
        .with_columns(pl.Series("lightgbm_kw", pred))
        .group_by("ts")
        .agg(pl.col("kw").sum().alias("actual_kw"),
             pl.col("lightgbm_kw").sum().alias("lightgbm_kw"),
             pl.col("lag_168").sum().alias("seasonal_naive_168_kw"))
        .sort("ts")
    )
    forecast.write_csv(processed / "forecast_test_hourly.csv")
    portfolio_metrics = {
        name: regression_metrics(forecast["actual_kw"].to_numpy(), forecast[col].to_numpy())
        for name, col in [("lightgbm", "lightgbm_kw"),
                          ("seasonal_naive_168", "seasonal_naive_168_kw")]
    }

    err = test.select(["hour", "kw"]).with_columns(pl.Series("pred", pred))
    err_hour = (
        err.group_by("hour")
        .agg((100 * (pl.col("pred") - pl.col("kw")).abs().sum() / pl.col("kw").sum()).alias("wape_pct"),
             (pl.col("pred") - pl.col("kw")).abs().mean().alias("mae_kw"))
        .sort("hour")
    )
    err_hour.write_csv(processed / "error_by_hour.csv")

    gains = model.feature_importance(importance_type="gain")
    importance = pl.DataFrame({"feature": FEATURES, "gain": gains}).with_columns(
        (pl.col("gain") / pl.col("gain").sum() * 100).alias("gain_share_pct")
    ).sort("gain", descending=True)
    importance.write_csv(processed / "feature_importance.csv")

    hourly_total = long.group_by("ts").agg(pl.col("kw").sum().alias("total_kw")).sort("ts")
    peak_row = hourly_total.sort("total_kw", descending=True).row(0, named=True)
    weekday_profile = profile.filter(~pl.col("is_weekend")).sort("mean_kw_per_client", descending=True)
    top10_share = float(stable.sort("mean_kw", descending=True).head(10)["mean_kw"].sum()
                        / stable["mean_kw"].sum() * 100)
    overall = {r["model"]: r for r in metric_rows if r["slice"] == "overall"}
    kpis = {
        "clients_in_source": int(stats.height),
        "stable_clients_nonzero_ge_99pct": int(stable.height),
        "cohort_clients_modelled": len(cohort),
        "analysis_window": "2013-01-01 to 2014-12-31 (hourly)",
        "cohort_mean_total_kw": float(hourly_total["total_kw"].mean()),
        "cohort_peak_total_kw": float(peak_row["total_kw"]),
        "cohort_peak_timestamp": str(peak_row["ts"]),
        "cohort_load_factor": float(hourly_total["total_kw"].mean() / peak_row["total_kw"]),
        "cohort_energy_mwh_2013_2014": float(hourly_total["total_kw"].sum() / 1000),
        "weekday_peak_hour": int(weekday_profile["hour"][0]),
        "weekday_mean_kw_per_client": float(profile.filter(~pl.col("is_weekend"))["mean_kw_per_client"].mean()),
        "weekend_mean_kw_per_client": float(profile.filter(pl.col("is_weekend"))["mean_kw_per_client"].mean()),
        "top10_stable_clients_share_of_load_pct": top10_share,
        "test_window": "2014-11-01 to 2014-12-31",
        "test_rows_client_hours": int(test.height),
        "lightgbm_test": overall["lightgbm"],
        "seasonal_naive_168_test": overall["seasonal_naive_168"],
        "seasonal_naive_24_test": overall["seasonal_naive_24"],
        "portfolio_level_test": portfolio_metrics,
        "best_iteration": best_iter,
    }
    pl.DataFrame({"metric": list(kpis.keys()),
                  "value": [json.dumps(v) if isinstance(v, dict) else str(v) for v in kpis.values()]}
                 ).write_csv(processed / "kpis.csv")
    reports = root / "reports"; reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(kpis, indent=2, default=str))
    _save_charts(reports / "figures", profile, heat, monthly, cluster_profiles,
                 forecast, err_hour, importance)
    print(json.dumps(kpis, indent=2, default=str))
    return kpis


def main() -> None:
    run()


if __name__ == "__main__":
    main()
