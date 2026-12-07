"""Shared fold splitter (Member D, Ben). Based on Haocheng's draft in member_b/folds.py.

Design
    * Calendar boundaries, the same for every asset. Splitting each asset at its own
      dates would put one asset's training rows on the same days as another asset's
      validation rows, and same-day volatility is correlated across assets.
    * Expanding training window: fold k trains on everything before its validation month.
    * Test = July 2021 only, as in the project spec (Table 1). Rows after July (six assets
      trade until 13 August) are in no fold and are never used.
    * Boundaries are at midnight. Targets never cross the close (base table), so the
      overnight break is a gap of far more than H minutes. check_folds verifies this.

Changes from Haocheng's draft
    * The test fold ends on 31 July instead of running to the end of the data.
    * The self-test selects rows with target_valid_15 and runs from the repo root.

Interface (the same as the stand-ins, so callers only change one import):

    from member_d.folds import folds
    for fold, train_mask, val_mask in folds(df["timestamp"]):
        ...

Also here, so every member applies the same rules:
    inner_holdout_days   last 20% of training days (at least 5) for model selection
    eligible_assets      which assets have enough training data for their own model
    leave_one_asset_out  the spec's cross-asset test (section 6), see below

Leave-one-asset-out
    The spec asks for a pooled model trained on 16 assets and tested on the 17th. Here
    it is combined with the time folds: train on the other 16 assets' training part,
    validate on the held-out asset's validation month. Holding out the asset on the
    same days instead would let the model learn from other assets' volatility on the
    very days it is scored on, which overstates how well it transfers.

        for fold, asset, train_mask, val_mask in leave_one_asset_out(df["timestamp"], df["asset"]):
            ...

    Compare each result with the ordinary pooled model of the same fold, scored on the
    same rows (the held-out asset's validation month), to measure what is lost when
    the model has never seen that asset.
"""
from __future__ import annotations

import math

import pandas as pd

# fold name -> (first validation day, first day after validation)
FOLD_DATES = {
    "1": ("2021-03-01", "2021-04-01"),
    "2": ("2021-04-01", "2021-05-01"),
    "3": ("2021-05-01", "2021-06-01"),
    "4": ("2021-06-01", "2021-07-01"),
    "test": ("2021-07-01", "2021-08-01"),  # do not use until all modeling decisions are frozen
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
        start, end = (_bound(d, timestamps) for d in FOLD_DATES[name])
        train = timestamps < start
        val = (timestamps >= start) & (timestamps < end)
        yield name, train.to_numpy(), val.to_numpy()


def check_folds(timestamps: pd.Series, horizon: int = 30, include_test: bool = False) -> pd.DataFrame:
    """Verify the splits and return one summary row per fold. Raises on any violation.

    Checks: train and validation do not overlap; every training row is earlier than
    every validation row; no trading day is split; the time between the last training
    minute and the first validation minute is more than the horizon.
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
                     "last_train": last_train, "first_val": first_val,
                     "last_val": timestamps[val].max(), "gap_minutes": int(gap)})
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


def leave_one_asset_out(timestamps: pd.Series, assets: pd.Series, include_test: bool = False):
    """Yield (fold_name, held_out_asset, train_mask, val_mask) as boolean NumPy arrays.

    train_mask = the fold's training part, all assets except the held-out one.
    val_mask   = the fold's validation part, the held-out asset only.
    A (fold, asset) pair is skipped when the asset has no rows in that validation month.
    """
    asset = assets.astype(str).to_numpy()
    names = sorted(set(asset))
    for fold, train, val in folds(timestamps, include_test):
        for a in names:
            is_a = asset == a
            if (val & is_a).any():
                yield fold, a, train & ~is_a, val & is_a


def check_leave_one_asset_out(timestamps: pd.Series, assets: pd.Series,
                              include_test: bool = False) -> pd.DataFrame:
    """Verify the leave-one-asset-out splits and return one row per (fold, asset). Raises on any violation."""
    asset = assets.astype(str).to_numpy()
    fold_masks = {name: (train, val) for name, train, val in folds(timestamps, include_test)}
    rows = []
    for fold, a, train, val in leave_one_asset_out(timestamps, assets, include_test):
        fold_train, fold_val = fold_masks[fold]
        if (train & (asset == a)).any():
            raise ValueError(f"fold {fold}, {a}: the held-out asset is in the training part")
        if (val & (asset != a)).any():
            raise ValueError(f"fold {fold}, {a}: another asset is in the validation part")
        if (train & ~fold_train).any() or (val & ~fold_val).any():
            raise ValueError(f"fold {fold}, {a}: rows outside the time fold")
        if (train & val).any():
            raise ValueError(f"fold {fold}, {a}: a row is in both train and validation")
        rows.append({"fold": fold, "held_out": a, "train_assets": len(set(asset[train])),
                     "train_rows": int(train.sum()), "val_rows": int(val.sum())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Run from the repo root:  uv run python -m member_d.folds
    from member_c.base_table import load_base_table

    df = load_base_table()
    print(check_folds(df["timestamp"], horizon=30, include_test=True).to_string(index=False))
    loao = check_leave_one_asset_out(df["timestamp"], df["asset"])
    print(f"\nLeave-one-asset-out: {len(loao)} (fold, asset) splits passed the checks."
          " Validation rows per held-out asset:")
    print(loao.pivot(index="held_out", columns="fold", values="val_rows").fillna(0).astype(int).to_string())
    usable = df[df["target_valid_15"]]
    all_assets = sorted(usable["asset"].astype(str).unique())
    print("\nAssets without enough training data (valid 15-minute targets):")
    for name, train, _ in folds(usable["timestamp"], include_test=True):
        missing = sorted(set(all_assets) - set(eligible_assets(usable[train])))
        print(f"  fold {name}: {missing or 'none'}")
