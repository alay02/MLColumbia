"""The shared 45-feature table every model trains on.

    from member_b.feature_table import FEATURES, load_feature_table
    df = load_feature_table()
    rows = df.dropna(subset=FEATURES + ["y_15"])    # the rows to use for H = 15

FEATURES is the fixed list of 45 model inputs: Haocheng's 19 price and
volatility features, then Alay's 26 trading-activity features. Always select
inputs with this list, never "every column except y".

After load_feature_table, y_H is NaN on every row that must not be used for
horizon H: the target is not valid, or the next or the previous H minutes have
exactly zero volatility (base_table.drop_zero_volatility). A row is used for
horizon H when all 45 features and y_H are present.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from member_b.base_table import BASE_TABLE, HORIZONS, drop_zero_volatility
from member_b.features_price_vol import add_price_vol_features, model_features
from member_c.base_table import load_base_table
from member_c.features_activity import ACTIVITY_FEATURES, add_activity_features

PRICE_VOL_FEATURES = model_features()          # 19
FEATURES = PRICE_VOL_FEATURES + list(ACTIVITY_FEATURES)  # 45


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def load_feature_table(path: Path | str = BASE_TABLE, assets=None) -> pd.DataFrame:
    """Base table plus all feature columns, sorted by (asset, timestamp).

    `timestamp` is timezone-aware America/New_York, as in the base table.
    """
    df = load_base_table(path, use_cache=_has_parquet())
    df["asset"] = df["asset"].astype(str)
    if assets is not None:
        df = df[df["asset"].isin(assets)].reset_index(drop=True)
    for h in HORIZONS:
        df[f"y_{h}"] = df[f"y_{h}"].where(df[f"target_valid_{h}"])
    df = add_price_vol_features(add_activity_features(df))
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    return drop_zero_volatility(df)


if __name__ == "__main__":
    table = load_feature_table()
    print(f"{len(table):,} rows, {table['asset'].nunique()} assets, {len(FEATURES)} features")
    for h in HORIZONS:
        usable = table.dropna(subset=FEATURES + [f"y_{h}"])
        pv_only = table.dropna(subset=PRICE_VOL_FEATURES + [f"y_{h}"])
        print(f"H={h:<2} usable rows: {len(usable):,}  (price/volatility features only: {len(pv_only):,})")
