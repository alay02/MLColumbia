"""Trading-activity features (Member C / Alay).

Two kinds of feature, because one kind must be fitted per fold:

1. add_activity_features(df)  -> 26 columns that need no fitting. Compute once on the whole base table.
2. fit_tod_profile(train_rows) + apply_tod_profile(rows, profile)
                              -> 4 time-of-day standardized volume columns. Fit on the training rows
                                 of each fold only, then apply to that fold's training and validation rows.

    from member_c.base_table import load_base_table
    from member_c.features_activity import (add_activity_features, fit_tod_profile,
                                            apply_tod_profile, ACTIVITY_FEATURES, TOD_FEATURES)
    df = add_activity_features(load_base_table())
    profile = fit_tod_profile(df[train_mask])
    df.loc[:, TOD_FEATURES] = apply_tod_profile(df, profile)      # or only for train/val rows

Conventions (shared with Haocheng's price/volatility features):
- A feature at minute t uses bars up to and including t (the bar at t is complete before forecasting).
- Windows never cross days. A k-minute feature is NaN for the first k-1 minutes of each day.
- Unknown is not zero. Brant's table has trade_volume = 0 for minutes assumed to have no trade and
  NaN for minutes whose activity is unknown. Any unknown minute inside a window makes that window's
  feature NaN. XGBoost handles NaN natively; linear models need their own NaN policy.
- Input must be sorted by (asset, timestamp) on a complete minute grid (checked, raises otherwise).
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOWS = (5, 15, 30)
QUANTITIES = {"volume": "trade_volume", "value": "trade_value", "ticks": "trade_num_ticks"}
REQUIRED_COLUMNS = ("asset", "timestamp", "session_date", "minute_of_session", *QUANTITIES.values())

# Fold-independent features, in the order add_activity_features creates them.
ACTIVITY_FEATURES = (
    *(f"act_log_{q}" for q in QUANTITIES),
    *(f"act_log_{q}_sum_{k}" for k in WINDOWS for q in QUANTITIES),
    *(f"act_log_{q}_mean_{k}" for k in WINDOWS for q in QUANTITIES),
    *(f"act_trade_share_{k}" for k in WINDOWS),
    "act_volume_accel_1_15",
    "act_volume_accel_5_30",
)

# Columns standardized by time of day, and the names of the resulting fold-dependent features.
TOD_BASE_COLUMNS = ("act_log_volume", "act_log_volume_sum_5", "act_log_volume_sum_15", "act_log_volume_sum_30")
TOD_FEATURES = tuple(f"tod_z_{c}" for c in TOD_BASE_COLUMNS)
TOD_MIN_DAYS = 10  # a (asset, minute) cell needs at least this many training days, else NaN


def check_minute_grid(df):
    """Raise unless df is sorted by (asset, timestamp) and every day is consecutive minutes from 0."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    asset = df["asset"].astype(str).to_numpy()
    ts = df["timestamp"].to_numpy()
    same_asset = asset[1:] == asset[:-1]
    if np.any(same_asset & (ts[1:] <= ts[:-1])) or len(np.unique(asset)) != 1 + np.sum(~same_asset):
        raise ValueError("rows must be sorted by (asset, timestamp)")
    pos = df.groupby([df["asset"].astype(str), df["session_date"]], sort=False).cumcount().to_numpy()
    if not np.array_equal(pos, df["minute_of_session"].to_numpy()):
        raise ValueError("each (asset, day) must be consecutive minutes starting at minute_of_session 0")


def _rolling(x, pos, k, how):
    """Trailing k-row sum or mean of x, NaN if the window leaves the day or contains a NaN.

    Rows are on a complete grid sorted by (asset, timestamp), so a window that stays inside the
    day is exactly the rows with minute_of_session >= k-1. Windows that would cross a day or
    asset boundary are masked by that condition.
    """
    padded = np.concatenate([np.full(k - 1, np.nan), x])
    windows = sliding_window_view(padded, k)
    out = windows.sum(axis=1) if how == "sum" else windows.mean(axis=1)  # NaN propagates
    out[pos < k - 1] = np.nan
    return out


def add_activity_features(df, check=True):
    """Return a copy of df with the 26 ACTIVITY_FEATURES columns added."""
    if check:
        check_minute_grid(df)
    out = df.copy()
    pos = out["minute_of_session"].to_numpy()
    raw = {q: out[col].to_numpy(dtype=float) for q, col in QUANTITIES.items()}
    logs = {q: np.log1p(v) for q, v in raw.items()}

    for q in QUANTITIES:
        out[f"act_log_{q}"] = logs[q]
    sums = {}
    for k in WINDOWS:
        for q in QUANTITIES:
            sums[q, k] = _rolling(raw[q], pos, k, "sum")
            out[f"act_log_{q}_sum_{k}"] = np.log1p(sums[q, k])
    for k in WINDOWS:
        for q in QUANTITIES:
            out[f"act_log_{q}_mean_{k}"] = _rolling(logs[q], pos, k, "mean")

    # Share of minutes in the window with a real trade. Unknown minutes stay NaN.
    traded = np.where(np.isnan(raw["volume"]) | np.isnan(raw["ticks"]), np.nan,
                      ((raw["volume"] > 0) | (raw["ticks"] > 0)).astype(float))
    for k in WINDOWS:
        out[f"act_trade_share_{k}"] = _rolling(traded, pos, k, "mean")

    # Acceleration: log of short-window volume per minute over long-window volume per minute.
    vol = raw["volume"]
    out["act_volume_accel_1_15"] = np.log1p(vol) - np.log1p(sums["volume", 15] / 15)
    out["act_volume_accel_5_30"] = np.log1p(sums["volume", 5] / 5) - np.log1p(sums["volume", 30] / 30)
    return out


def fit_tod_profile(train_df, columns=TOD_BASE_COLUMNS, min_days=TOD_MIN_DAYS):
    """Fit each asset's typical level at each minute of the day, on training rows only.

    Returns a DataFrame indexed by (asset, minute_of_session) with <col>_mean and <col>_std.
    A cell with fewer than min_days non-missing values, or zero spread, gets NaN statistics.
    """
    keys = [train_df["asset"].astype(str).rename("asset"), train_df["minute_of_session"]]
    stats = {}
    for col in columns:
        g = train_df[col].groupby(keys)
        mean, std, n = g.mean(), g.std(ddof=1), g.count()
        bad = (n < min_days) | ~(std > 0)
        stats[f"{col}_mean"] = mean.mask(bad)
        stats[f"{col}_std"] = std.mask(bad)
    return pd.DataFrame(stats)


def apply_tod_profile(df, profile, columns=TOD_BASE_COLUMNS):
    """Standardize columns by the fitted profile: (x - typical) / spread at the same asset and minute.

    Returns a DataFrame with the TOD feature columns, aligned to df.index. Rows whose asset or
    minute has no fitted statistics (for example COIN before it listed) get NaN.
    """
    idx = pd.MultiIndex.from_arrays([df["asset"].astype(str), df["minute_of_session"]])
    stats = profile.reindex(idx)
    return pd.DataFrame(
        {f"tod_z_{c}": (df[c].to_numpy() - stats[f"{c}_mean"].to_numpy()) / stats[f"{c}_std"].to_numpy()
         for c in columns},
        index=df.index,
    )
