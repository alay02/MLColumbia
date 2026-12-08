"""Load Brant's shared base table (trade_data.csv.gz) for Role B.

    from member_b.base_table import load_base_table, drop_zero_volatility

The table is a complete 390-minute grid per (asset, trading day). Minutes with
no usable price keep NaN in open/high/low/close/ret, so any rolling feature
whose window touches one is NaN and that row is dropped before modeling.

Only the columns Role B needs are read. Targets y_5 / y_15 / y_30 come from the
table as delivered; they are not recomputed here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_TABLE = Path(__file__).resolve().parents[1] / "data" / "trade_data.csv.gz"  # see data/README.md
HORIZONS = (5, 15, 30)
_PRICE_COLS = ["open", "high", "low", "close", "ret"]
_FLAG_COLS = ["no_trade_assumed", "price_usable"]
_TARGET_COLS = [f"y_{h}" for h in HORIZONS]
EPS = 1e-6  # the constant inside y = log(RV + EPS), as in the base table


def load_base_table(path: Path | str = BASE_TABLE, assets=None) -> pd.DataFrame:
    """Return asset, timestamp, prices, ret, flags and targets, sorted by (asset, timestamp).

    `timestamp` is timezone-aware New York time (America/New_York), the form
    used in the team's prediction files.
    """
    cols = ["asset", "timestamp"] + _PRICE_COLS + _FLAG_COLS + _TARGET_COLS
    df = pd.read_csv(path, usecols=cols)
    df["timestamp"] = (pd.to_datetime(df["timestamp"], utc=True)
                       .dt.tz_convert("America/New_York"))
    if assets is not None:
        df = df[df["asset"].isin(assets)]
    if df.duplicated(["asset", "timestamp"]).any():
        raise ValueError("base table has duplicate (asset, timestamp) rows")
    return df.sort_values(["asset", "timestamp"]).reset_index(drop=True)[cols]


def drop_zero_volatility(df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Set y_H to NaN where the next or the previous H minutes have exactly zero volatility.

    Zero volatility means the price did not move for H minutes, so y = log(EPS) = -13.8,
    about 7 log units below a typical value. These rows are 0.35% of the 5-minute
    targets (2 rows at 15 minutes, none at 30) but dominate squared error and QLIKE,
    for the baseline most of all: where the previous H minutes are flat, the baseline
    itself forecasts -13.8. Rows with a NaN target are dropped before training and
    scoring, so every model and the baseline leave out the same rows.

    Needs the rv_H columns from add_price_vol_features.
    """
    df = df.copy()
    for h in horizons:
        zero_next = np.isclose(df[f"y_{h}"], np.log(EPS))
        zero_prev = df[f"rv_{h}"] == 0
        df.loc[zero_next | zero_prev, f"y_{h}"] = np.nan
    return df
