"""Baseline and metrics used to score every model the same way.

    from member_b.metrics import baseline_log_rv, regression_metrics

Proposed definitions, to be confirmed by Ricky. All metrics are computed on
y = log(RV + eps), so errors are differences in log volatility.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def baseline_log_rv(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Historical-volatility baseline: log RV of the preceding `horizon` minutes."""
    return df[f"log_rv_{horizon}"]


def regression_metrics(y_true, y_pred, y_base=None) -> dict:
    """MAE, RMSE, QLIKE and rank correlation on log volatility.

    QLIKE is computed on variance: with d = y_true - y_pred (log-vol error),
    the realized-to-forecast variance ratio is exp(2d) and
    QLIKE = ratio - log(ratio) - 1, averaged. Zero means a perfect forecast.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    out = {
        "n": len(err),
        "mae": np.abs(err).mean(),
        "rmse": np.sqrt((err ** 2).mean()),
        "qlike": (np.exp(2 * err) - 2 * err - 1).mean(),
        "rank_corr": spearmanr(y_true, y_pred).statistic,
    }
    if y_base is not None:
        base_err = y_true - np.asarray(y_base, float)
        out["r2_vs_baseline"] = 1 - (err ** 2).sum() / (base_err ** 2).sum()
    return out
