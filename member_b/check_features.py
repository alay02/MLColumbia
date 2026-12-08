"""Checks for Role B's features on the base table: no look-ahead, and the definitions hold.

Run from the repo root:  python -m member_b.check_features
"""
from __future__ import annotations

import numpy as np

from member_b.base_table import load_base_table
from member_b.features_price_vol import EPS, add_price_vol_features, feature_names


def check_no_lookahead(df, n_cuts=5, seed=0):
    """Features at minute t must not change when all later rows are removed."""
    full = add_price_vol_features(df)
    rng = np.random.default_rng(seed)
    for cut in rng.integers(1000, len(df), n_cuts):
        part = add_price_vol_features(df.iloc[:cut])
        a = full.iloc[cut - 400:cut][feature_names()].to_numpy()
        b = part.iloc[cut - 400:cut][feature_names()].to_numpy()
        assert np.allclose(a, b, equal_nan=True), f"look-ahead detected at row {cut}"


def check_definitions(df):
    """Recompute a few features and the target by brute force on one fully observed day."""
    feats = add_price_vol_features(df)
    day_key = feats["timestamp"].dt.normalize()
    complete = feats["ret"].notna().groupby(day_key).all()
    day = feats[day_key == complete[complete].index[10]].reset_index(drop=True)
    assert len(day) == 390
    t = 100
    window = day.iloc[t - 14:t + 1]
    assert np.isclose(day.loc[t, "rv_15"], np.sqrt((window["ret"] ** 2).sum()))
    assert np.isclose(day.loc[t, "ret_15"], window["ret"].sum())
    assert np.isclose(day.loc[t, "range_15"], np.log(window["high"].max() / window["low"].min()))
    assert np.isclose(day.loc[t, "dist_low_15"], day.loc[t, "range_15"] + day.loc[t, "dist_high_15"])
    future = day.iloc[t + 1:t + 16]
    assert np.isclose(day.loc[t, "y_15"], np.log(np.sqrt((future["ret"] ** 2).sum()) + EPS))
    # windows do not cross days; targets do not cross the close
    assert day["rv_30"].iloc[:29].isna().all() and day["rv_30"].iloc[29:].notna().all()
    assert day["y_30"].iloc[-30:].isna().all() and day["y_30"].iloc[:-30].notna().all()


def check_unknown_minutes(df):
    """A window that contains a minute with no usable return must give an empty feature."""
    feats = add_price_vol_features(df)
    keys = [feats["asset"], feats["timestamp"].dt.normalize()]
    for k in (5, 15, 30):
        known = feats["ret"].notna().astype(int).groupby(keys, sort=False).rolling(k, min_periods=k).sum()
        full_window = (known.reset_index(level=[0, 1], drop=True).reindex(feats.index) == k)
        assert (feats[f"rv_{k}"].notna() == full_window).all(), f"rv_{k} ignores unknown minutes"


if __name__ == "__main__":
    for asset in ("TSLA", "USX"):  # one liquid, one thinly traded
        table = load_base_table(assets=[asset])
        check_no_lookahead(table)
        check_unknown_minutes(table)
        if asset == "TSLA":
            check_definitions(table)
        print(f"{asset}: all checks passed")
