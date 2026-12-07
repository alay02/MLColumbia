"""TEMPORARY stand-ins for pieces owned by other team members.

Everything in this file exists only so Role B's code can run before the shared
pieces are ready. Replace each function when the real one arrives:

    load_trades, add_targets      -> Member A's base table
    monthly_folds                 -> Member D's fold splitter
    fit_asset_stats, apply_asset_norm -> Member D's per-asset normalization tool
    regression_metrics            -> Member E's metric functions
    baseline_log_rv               -> Member E's historical-volatility baseline

Nothing here is meant to be the team's final definition of anything.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA_DIR = Path(__file__).resolve().parents[1] / "intraday"
ASSETS = ["ABR", "AMZN", "ASML", "BA", "COIN", "GS", "NET", "NFLX", "NIO",
          "NKE", "NVDA", "TGP", "TSLA", "UAL", "UBS", "USX", "ZNGA"]
HORIZONS = (5, 15, 30)
EPS = 1e-6  # placeholder; Member A owns the final choice of epsilon

OPEN_MINUTE, CLOSE_MINUTE = 9 * 60 + 30, 16 * 60  # 9:30 inclusive, 16:00 exclusive
_TRADE_COLS = ["timestamp", "open", "close", "high", "low", "value", "volume", "ticks"]


# --------------------------------------------------------------------------
# Member A stand-in: load the Trade block and build targets
# --------------------------------------------------------------------------
def load_trades(asset: str, data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Load one asset's Trade block as a complete one-minute grid in regular hours.

    Minutes with no trade are forward-filled within the day (zero return, zero
    volume) and flagged with traded=False. Minutes before the day's first trade
    are dropped. `ret` is the one-minute log return; the first bar of a day uses
    log(close / open), so no overnight move enters.
    """
    raw = pd.read_csv(Path(data_dir) / f"{asset}.csv", header=None, skiprows=4,
                      usecols=range(8), names=_TRADE_COLS, dtype=str,
                      encoding="utf-8-sig")
    raw = raw[raw["timestamp"].notna() & (raw["timestamp"] != "#NAME?")]
    ts = pd.to_datetime(raw["timestamp"], format="mixed").dt.floor("min")
    df = raw.drop(columns="timestamp").apply(pd.to_numeric, errors="coerce")
    df.insert(0, "timestamp", ts)
    df = (df.dropna(subset=["close"])
            .drop_duplicates("timestamp", keep="last")
            .sort_values("timestamp"))
    minute = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df = df[(minute >= OPEN_MINUTE) & (minute < CLOSE_MINUTE)]

    days = df["timestamp"].dt.normalize().drop_duplicates().to_numpy()
    offsets = np.arange(OPEN_MINUTE, CLOSE_MINUTE).astype("timedelta64[m]")
    grid = pd.DatetimeIndex((days[:, None] + offsets[None, :]).ravel())
    df = df.set_index("timestamp").reindex(grid).rename_axis("timestamp").reset_index()

    day = df["timestamp"].dt.normalize()
    df["traded"] = df["close"].notna()
    df["close"] = df.groupby(day)["close"].ffill()
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    for col in ("open", "high", "low"):
        df[col] = df[col].fillna(df["close"])
    for col in ("value", "volume", "ticks"):
        df[col] = df[col].fillna(0.0)

    day = df["timestamp"].dt.normalize()
    prev_close = df.groupby(day)["close"].shift(1)
    df["ret"] = np.log(df["close"] / prev_close.fillna(df["open"]))
    df.insert(0, "asset", asset)
    return df


def load_all(assets=ASSETS, data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    return pd.concat([load_trades(a, data_dir) for a in assets], ignore_index=True)


def add_targets(df: pd.DataFrame, horizons=HORIZONS, eps: float = EPS) -> pd.DataFrame:
    """Add y_H = log(RV_{t,H} + eps), RV_{t,H} = sqrt(sum_{j=1..H} ret_{t+j}^2).

    The forward window must lie inside the same trading day; otherwise y_H is NaN.
    Assumes rows are consecutive minutes within each (asset, day).
    """
    df = df.copy()
    keys = [df["asset"], df["timestamp"].dt.normalize()]
    csum = (df["ret"] ** 2).groupby(keys, sort=False).cumsum()
    for h in horizons:
        fwd = csum.groupby(keys, sort=False).shift(-h) - csum
        df[f"y_{h}"] = np.log(np.sqrt(fwd.clip(lower=0)) + eps)
    return df


# --------------------------------------------------------------------------
# Member D stand-in: folds and per-asset normalization
# --------------------------------------------------------------------------
_FOLD_MONTHS = {"1": (2, 3), "2": (3, 4), "3": (4, 5), "4": (5, 6)}  # (last train month, val month)
_TEST_MONTHS = (6, 7)


def monthly_folds(timestamps: pd.Series, include_test: bool = False):
    """Yield (fold_name, train_mask, val_mask) for the expanding monthly scheme.

    Targets never cross a day boundary, so the last training row's forward
    window ends before the first validation row: the H-minute gap holds by
    construction.
    """
    month = timestamps.dt.month.to_numpy()
    folds = dict(_FOLD_MONTHS)
    if include_test:
        folds["test"] = _TEST_MONTHS
    for name, (last_train, val_month) in folds.items():
        yield name, month <= last_train, month == val_month


def fit_asset_stats(train: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per-asset mean and std of each feature, from training rows only."""
    return train.groupby("asset")[features].agg(["mean", "std"])


def apply_asset_norm(df: pd.DataFrame, stats: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Z-score each feature with its own asset's training mean and std."""
    mean = stats.xs("mean", axis=1, level=1).reindex(df["asset"]).to_numpy()
    std = stats.xs("std", axis=1, level=1).reindex(df["asset"]).to_numpy()
    std = np.where((std > 0) & np.isfinite(std), std, 1.0)
    return (df[features].to_numpy() - mean) / std


# --------------------------------------------------------------------------
# Member E stand-in: baseline and metrics
# --------------------------------------------------------------------------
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
