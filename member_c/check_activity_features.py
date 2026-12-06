"""Checks for the trading-activity features. Run from the repo root:

    uv run python -m member_c.check_activity_features

Each check prints PASS or raises AssertionError.
"""

import numpy as np
import pandas as pd

from member_c.base_table import NOT_FEATURE_COLUMNS, load_base_table
from member_c.features_activity import (
    ACTIVITY_FEATURES, QUANTITIES, TOD_BASE_COLUMNS, TOD_FEATURES, WINDOWS,
    add_activity_features, apply_tod_profile, fit_tod_profile,
)

CHECK_ASSETS = ["TSLA", "TGP", "USX", "COIN"]  # liquid, very thin, thin, short history


def same(a, b):
    """Equal values, treating NaN == NaN as equal."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=1e-9, atol=1e-9)


def subset(df, assets):
    out = df[df["asset"].astype(str).isin(assets)].copy()
    out["asset"] = out["asset"].astype(str)
    return out.reset_index(drop=True)


def check_columns(feat):
    assert tuple(c for c in feat.columns if c.startswith("act_")) == ACTIVITY_FEATURES
    assert len(ACTIVITY_FEATURES) == 26
    assert not set(ACTIVITY_FEATURES + TOD_FEATURES) & set(NOT_FEATURE_COLUMNS)
    print("PASS column list: 26 activity features, none are target columns")


def check_no_lookahead(base, feat, rng):
    """Delete every row after a cut-off; features at or before the cut-off must not change."""
    for asset in CHECK_ASSETS:
        rows = base.index[base["asset"] == asset]
        for cut in rng.choice(rows[100:-100], size=5, replace=False):
            keep = (base["asset"] != asset) | (base.index <= cut)
            truncated = add_activity_features(base[keep].reset_index(drop=True))
            before = feat[keep].reset_index(drop=True)
            for col in ACTIVITY_FEATURES:
                assert same(truncated[col], before[col]), (asset, cut, col)
    print("PASS no look-ahead: features unchanged after deleting all later rows (20 random cut-offs)")


def check_day_reset(base, feat):
    """Changing a day's activity must not change the next day's features."""
    asset = "TSLA"
    days = base.loc[base["asset"] == asset, "session_date"].unique()
    d0, d1 = days[10], days[11]
    changed = base.copy()
    m = (changed["asset"] == asset) & (changed["session_date"] == d0)
    for col in QUANTITIES.values():
        changed.loc[m, col] *= 37.0
    refeat = add_activity_features(changed)
    nxt = (base["asset"] == asset) & (base["session_date"] == d1)
    for col in ACTIVITY_FEATURES:
        assert same(refeat.loc[nxt, col], feat.loc[nxt, col]), col
    # and the first k-1 minutes of every day are NaN for k-minute features
    for k in WINDOWS:
        early = feat["minute_of_session"] < k - 1
        assert feat.loc[early, f"act_log_volume_sum_{k}"].isna().all()
    print("PASS day reset: windows never reach into the previous day")


def check_unknown_rule(base):
    """One unknown minute makes exactly the windows that contain it NaN."""
    df = base.copy()
    asset_rows = df.index[(df["asset"] == "TSLA") & (df["minute_of_session"] == 200)]
    i = asset_rows[5]
    df.loc[i, list(QUANTITIES.values())] = np.nan
    f = add_activity_features(df)
    for k in WINDOWS:
        col = f"act_log_volume_sum_{k}"
        assert f.loc[i:i + k - 1, col].isna().all(), k
        assert f.loc[[i - 1, i + k], col].notna().all(), k
    print("PASS unknown minutes: NaN only in the windows that contain them")


def check_against_pandas(feat):
    """Recompute every rolling feature with pandas groupby-rolling and compare."""
    g = feat.groupby(["asset", "session_date"], sort=False)
    for q, col in QUANTITIES.items():
        logq = np.log1p(feat[col])
        assert same(feat[f"act_log_{q}"], logq)
        for k in WINDOWS:
            ref_sum = g[col].transform(lambda s: s.rolling(k, min_periods=k).sum())
            assert same(feat[f"act_log_{q}_sum_{k}"], np.log1p(ref_sum)), (q, k)
            ref_mean = logq.groupby([feat["asset"], feat["session_date"]], sort=False).transform(
                lambda s: s.rolling(k, min_periods=k).mean())
            assert same(feat[f"act_log_{q}_mean_{k}"], ref_mean), (q, k)
    traded = ((feat["trade_volume"] > 0) | (feat["trade_num_ticks"] > 0)).astype(float).where(
        feat["trade_volume"].notna() & feat["trade_num_ticks"].notna())
    for k in WINDOWS:
        ref = traded.groupby([feat["asset"], feat["session_date"]], sort=False).transform(
            lambda s: s.rolling(k, min_periods=k).mean())
        assert same(feat[f"act_trade_share_{k}"], ref), k
    print("PASS independent recomputation with pandas rolling matches for all 24 rolling features")


def check_tod_profile(feat):
    """Profile uses training rows only, and standardizes training rows to mean 0 per cell."""
    train = feat["timestamp"] < pd.Timestamp("2021-03-01", tz="America/New_York")
    profile = fit_tod_profile(feat[train])
    altered = feat.copy()
    altered.loc[~train, list(TOD_BASE_COLUMNS)] += 5.0  # change only validation-period rows
    assert profile.equals(fit_tod_profile(altered[train]))
    z = apply_tod_profile(feat[train], profile)
    cell_means = z.groupby([feat.loc[train, "asset"], feat.loc[train, "minute_of_session"]]).mean()
    assert np.nanmax(np.abs(cell_means.to_numpy())) < 1e-9
    zval = apply_tod_profile(feat[~train], profile)
    assert list(zval.columns) == list(TOD_FEATURES)
    coin = feat.loc[~train, "asset"] == "COIN"  # COIN lists in April: no January-February profile
    assert zval[coin.to_numpy()].isna().all().all()
    print("PASS time-of-day profile: fitted on training rows only; training cells standardize to mean 0; "
          "assets with no training history get NaN")


def main():
    rng = np.random.default_rng(0)
    base = subset(load_base_table(), CHECK_ASSETS)
    feat = add_activity_features(base)
    check_columns(feat)
    check_no_lookahead(base, feat, rng)
    check_day_reset(base, feat)
    check_unknown_rule(base)
    check_against_pandas(feat)
    check_tod_profile(feat)
    print("All checks passed.")


if __name__ == "__main__":
    main()
