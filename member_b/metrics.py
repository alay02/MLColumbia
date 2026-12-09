"""Baseline and metrics used to score every model the same way.

    from member_b.metrics import baseline_log_rv, regression_metrics

All metrics are computed on y = log(RV + eps), so errors are differences in log
volatility. Definitions confirmed by Ricky (Member E), Dec 2026.

The five plan metrics (RMSE, MAE, R2 vs baseline, QLIKE, pooled rank
correlation) need only y_true and y_pred. The extra columns below need to know
which stock and which trading day each row belongs to, so they are added only
when `asset` and/or `day` are passed:

    bias                    mean of e = y_true - y_pred (negative: forecasts too high)
    rank_corr_within_asset  Spearman inside each stock, averaged over stocks
                            (the pooled value is inflated by level differences
                            between stocks)
    rmse_ci_low/high        95 % interval for RMSE from resampling whole days
    dm_t_vs_baseline        Diebold-Mariano t-statistic on daily mean squared-error
                            differences, model minus baseline (negative: model better)
    dm_t_qlike_vs_baseline  the same on QLIKE
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

N_BOOT = 1000
SEED = 42
DM_LAGS = 5  # Newey-West lags, in trading days


def baseline_log_rv(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Historical-volatility baseline: log RV of the preceding `horizon` minutes."""
    return df[f"log_rv_{horizon}"]


def qlike_loss(err) -> np.ndarray:
    """Row-wise QLIKE from log-volatility errors e = y_true - y_pred.

    RV is a volatility, so exp(2e) is the realized-to-forecast variance ratio r,
    and QLIKE = r - log(r) - 1 (zero for a perfect forecast). No bias correction
    is applied to forecasts made on the log scale (see member_e metric review).
    """
    err = np.asarray(err, float)
    return np.exp(2 * err) - 2 * err - 1


def within_group_rank_corr(y_true, y_pred, group) -> float:
    """Spearman correlation computed inside each group, then averaged over groups."""
    df = pd.DataFrame({"t": np.asarray(y_true, float), "p": np.asarray(y_pred, float),
                       "g": np.asarray(group)})
    corrs = [spearmanr(g["t"], g["p"]).statistic for _, g in df.groupby("g") if len(g) > 2]
    return float(np.nanmean(corrs)) if corrs else np.nan


def _daily_mean(values, day) -> pd.Series:
    return pd.Series(np.asarray(values, float)).groupby(np.asarray(day)).mean()


def dm_test(loss_a, loss_b, day, lags: int = DM_LAGS) -> dict:
    """Diebold-Mariano test that forecasts A and B have equal expected loss.

    Rows within a day overlap and are strongly dependent, so the loss difference
    a - b is first averaged per day; the t-statistic uses a Newey-West variance
    with `lags` days. Negative t: A has lower loss than B.

    Each day gets equal weight, whatever its number of rows, so in close cases the
    sign of t can differ from the pooled RMSE or QLIKE comparison over rows.
    """
    d = _daily_mean(np.asarray(loss_a, float) - np.asarray(loss_b, float), day).to_numpy()
    n = len(d)
    u = d - d.mean()
    var = u @ u / n
    for lag in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - lag / (lags + 1)) * (u[lag:] @ u[:-lag]) / n
    se = np.sqrt(var / n) if var > 0 else np.nan
    return {"mean_diff": float(d.mean()), "t": float(d.mean() / se), "days": n}


def day_bootstrap_rmse(err, day, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95 % interval for RMSE, resampling whole trading days with replacement."""
    df = pd.DataFrame({"sq": np.asarray(err, float) ** 2, "day": np.asarray(day)})
    per_day = df.groupby("day")["sq"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_day), size=(n_boot, len(per_day)))
    sums, counts = per_day[idx, 0].sum(axis=1), per_day[idx, 1].sum(axis=1)
    rmse = np.sqrt(sums / counts)
    return float(np.percentile(rmse, 2.5)), float(np.percentile(rmse, 97.5))


def regression_metrics(y_true, y_pred, y_base=None, asset=None, day=None) -> dict:
    """MAE, RMSE, QLIKE and rank correlation on log volatility, plus the extras above.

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
        "qlike": qlike_loss(err).mean(),
        "rank_corr": spearmanr(y_true, y_pred).statistic,
        "bias": err.mean(),
    }
    if y_base is not None:
        base_err = y_true - np.asarray(y_base, float)
        out["r2_vs_baseline"] = 1 - (err ** 2).sum() / (base_err ** 2).sum()
    if asset is not None:
        out["rank_corr_within_asset"] = within_group_rank_corr(y_true, y_pred, asset)
    if day is not None:
        out["rmse_ci_low"], out["rmse_ci_high"] = day_bootstrap_rmse(err, day)
        if y_base is not None:
            out["dm_t_vs_baseline"] = dm_test(err ** 2, base_err ** 2, day)["t"]
            out["dm_t_qlike_vs_baseline"] = dm_test(qlike_loss(err), qlike_loss(base_err), day)["t"]
    return out
