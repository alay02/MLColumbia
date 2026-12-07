"""Checks for Role B's features: no look-ahead, and the definitions hold.

Run:  python check_features.py
"""
from __future__ import annotations

import numpy as np

from features_price_vol import add_price_vol_features, feature_names
from standins import EPS, add_targets, load_trades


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
    """Recompute a few features and the target by brute force on one day."""
    feats = add_targets(add_price_vol_features(df))
    day = feats[feats["timestamp"].dt.normalize() == feats["timestamp"].dt.normalize().iloc[5000]]
    day = day.reset_index(drop=True)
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


if __name__ == "__main__":
    for asset in ("TSLA", "USX"):  # one liquid, one thinly traded
        trades = load_trades(asset)
        check_no_lookahead(trades)
        check_definitions(trades)
        print(f"{asset}: all checks passed")
