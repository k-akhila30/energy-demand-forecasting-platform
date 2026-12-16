"""Seasonal-naive baselines vs a global LightGBM day-ahead forecaster."""
from __future__ import annotations

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    err = y_pred - y_true
    return {
        "mae_kw": float(np.mean(np.abs(err))),
        "rmse_kw": float(np.sqrt(np.mean(err**2))),
        "wape_pct": float(100 * np.sum(np.abs(err)) / np.sum(y_true)),
        "smape_pct": float(
            100 * np.mean(2 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred) + 1e-9))
        ),
        "bias_pct": float(100 * np.sum(err) / np.sum(y_true)),
    }


def train_lightgbm(x_train, y_train_kw, x_valid=None, y_valid_kw=None, num_boost_round: int = 800):
    """Global model on log1p(kW) so mega-clients cannot dominate the loss."""
    import lightgbm as lgb

    params = {
        "objective": "regression",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": 42,
        "num_threads": 4,
        "verbose": -1,
    }
    train_set = lgb.Dataset(x_train, label=np.log1p(y_train_kw))
    callbacks = []
    valid_sets = None
    if x_valid is not None:
        valid_sets = [lgb.Dataset(x_valid, label=np.log1p(y_valid_kw), reference=train_set)]
        callbacks.append(lgb.early_stopping(60, verbose=False))
    model = lgb.train(params, train_set, num_boost_round=num_boost_round,
                      valid_sets=valid_sets, callbacks=callbacks)
    return model


def predict_kw(model, x) -> np.ndarray:
    return np.clip(np.expm1(model.predict(x)), 0, None)
