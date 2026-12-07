"""Load Brant's shared base table (trade_data.csv.gz) for Role B.

The table is a complete 390-minute grid per (asset, trading day). Minutes with
no usable price keep NaN in open/high/low/close/ret, so any rolling feature
whose window touches one is NaN and that row is dropped before modeling.

Only the columns Role B needs are read. Targets y_5 / y_15 / y_30 come from the
table as delivered; they are not recomputed here.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE_TABLE = Path(__file__).resolve().parents[1] / "data" / "trade_data.csv.gz"  # see data/README.md
HORIZONS = (5, 15, 30)
_PRICE_COLS = ["open", "high", "low", "close", "ret"]
_FLAG_COLS = ["no_trade_assumed", "price_usable"]
_TARGET_COLS = [f"y_{h}" for h in HORIZONS]


def load_base_table(path: Path | str = BASE_TABLE, assets=None) -> pd.DataFrame:
    """Return asset, timestamp, prices, ret, flags and targets, sorted by (asset, timestamp).

    `timestamp` is converted to New York local time without a timezone, the
    form used in the team's prediction files.
    """
    cols = ["asset", "timestamp"] + _PRICE_COLS + _FLAG_COLS + _TARGET_COLS
    df = pd.read_csv(path, usecols=cols)
    df["timestamp"] = (pd.to_datetime(df["timestamp"], utc=True)
                       .dt.tz_convert("America/New_York").dt.tz_localize(None))
    if assets is not None:
        df = df[df["asset"].isin(assets)]
    if df.duplicated(["asset", "timestamp"]).any():
        raise ValueError("base table has duplicate (asset, timestamp) rows")
    return df.sort_values(["asset", "timestamp"]).reset_index(drop=True)[cols]
