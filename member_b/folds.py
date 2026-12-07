"""Proposed shared fold splitter (draft for Ben to review; not yet the team's final version).

Design
    * Calendar boundaries, the same for every asset. Splitting each asset at its own
      dates would put one asset's training rows on the same days as another asset's
      validation rows, and same-day volatility is correlated across assets.
    * Expanding training window: fold k trains on everything before its validation month.
    * Test = 1 July 2021 to the end of the data. Six assets have data up to 13 August;
      those rows are unseen, so they go to the test set instead of being dropped.
    * Boundaries are at midnight. Targets never cross the close (base table), so the
      overnight break is a gap of far more than H minutes. check_folds verifies this.

Interface (unchanged from the stand-ins, so callers only change one import):

    for fold, train_mask, val_mask in folds(df["timestamp"]):
        ...

Also here, so every member applies the same rules:
    inner_holdout_days   last 20% of training days (at least 5) for model selection
    eligible_assets      which assets have enough training data for their own model
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# fold name -> (first validation day, first day after validation; None = end of data)
FOLD_DATES = {
    "1": ("2021-03-01", "2021-04-01"),
    "2": ("2021-04-01", "2021-05-01"),
    "3": ("2021-05-01", "2021-06-01"),
    "4": ("2021-06-01", "2021-07-01"),
    "test": ("2021-07-01", None),  # July and August: do not use until all decisions are frozen
}
VALIDATION_FOLDS = ("1", "2", "3", "4")

INNER_HOLDOUT_SHARE = 0.2
INNER_HOLDOUT_MIN_DAYS = 5
MIN_TRAIN_DAYS = 10    # an asset needs this many training days ...
MIN_TRAIN_ROWS = 2000  # ... and this many usable training rows to get its own model


def _bound(date: str, timestamps: pd.Series) -> pd.Timestamp:
    """Midnight New York time on `date`, timezone-aware only if the timestamps are."""
    return pd.Timestamp(date, tz=timestamps.dt.tz)


def folds(timestamps: pd.Series, include_test: bool = False):
    """Yield (fold_name, train_mask, val_mask) as boolean NumPy arrays aligned to timestamps.

    Timestamps are New York time, timezone-aware or not. The test fold is only
    yielded with include_test=True.
    """
    names = VALIDATION_FOLDS + (("test",) if include_test else ())
    for name in names:
        start, end = FOLD_DATES[name]
        start = _bound(start, timestamps)
        val = timestamps >= start
        if end is not None:
            val &= timestamps < _bound(end, timestamps)
        yield name, (timestamps < start).to_numpy(), val.to_numpy()


def check_folds(timestamps: pd.Series, horizon: int = 30, include_test: bool = False) -> pd.DataFrame:
    """Verify the splits and return one summary row per fold. Raises on any violation.

    Checks: train and validation do not overlap; every training row is earlier than
    every validation row; no trading day is split; the time between the last training
    minute and the first validation minute, less the horizon, is still positive.
    """
    day = timestamps.dt.normalize()
    rows = []
    for name, train, val in folds(timestamps, include_test):
        if (train & val).any():
            raise ValueError(f"fold {name}: a row is in both train and validation")
        if not train.any() or not val.any():
            raise ValueError(f"fold {name}: empty train or validation part")
        last_train, first_val = timestamps[train].max(), timestamps[val].min()
        gap = (first_val - last_train) / pd.Timedelta(minutes=1)
        if gap <= horizon:
            raise ValueError(f"fold {name}: gap of {gap:.0f} minutes is not above H = {horizon}")
        if set(day[train].unique()) & set(day[val].unique()):
            raise ValueError(f"fold {name}: a trading day is split between train and validation")
        rows.append({"fold": name, "train_rows": int(train.sum()), "val_rows": int(val.sum()),
                     "train_days": day[train].nunique(), "val_days": day[val].nunique(),
                     "last_train": last_train, "first_val": first_val, "gap_minutes": int(gap)})
    return pd.DataFrame(rows)


def inner_holdout_days(trading_days) -> tuple[list, list]:
    """Split a training part's trading days into (fit_days, holdout_days).

    The holdout is the last 20% of days, at least 5. Same rule as
    member_c/xgb_protocol.py, so linear models and XGBoost select on the same days.
    """
    days = sorted(set(trading_days))
    n_hold = max(INNER_HOLDOUT_MIN_DAYS, math.ceil(INNER_HOLDOUT_SHARE * len(days)))
    if len(days) - n_hold < INNER_HOLDOUT_MIN_DAYS:
        raise ValueError(f"only {len(days)} training days: too few for a fit/holdout split")
    return days[:-n_hold], days[-n_hold:]


def eligible_assets(train: pd.DataFrame, min_days: int = MIN_TRAIN_DAYS,
                    min_rows: int = MIN_TRAIN_ROWS) -> list[str]:
    """Assets with enough training data for their own model or their own statistics.

    `train` holds the usable training rows of one fold (asset, timestamp), after
    rows with a missing feature or target have been removed.
    """
    stats = train.groupby(train["asset"].astype(str)).agg(
        rows=("timestamp", "size"), days=("timestamp", lambda s: s.dt.normalize().nunique()))
    ok = stats[(stats["rows"] >= min_rows) & (stats["days"] >= min_days)]
    return sorted(ok.index)


if __name__ == "__main__":
    from base_table import load_base_table

    df = load_base_table()
    print(check_folds(df["timestamp"], horizon=30, include_test=True).to_string(index=False))
    usable = df[df["y_15"].notna()]
    print("\nAssets without enough training data (valid 15-minute targets):")
    for name, train, _ in folds(usable["timestamp"], include_test=True):
        all_assets = sorted(usable["asset"].unique())
        missing = sorted(set(all_assets) - set(eligible_assets(usable[train])))
        print(f"  fold {name}: {missing or 'none'}")
