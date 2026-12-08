# STAND-IN COPY of Haocheng's member_b/features_price_vol.py, taken unchanged from his PR #1 (commit 23c1060,
# branch haocheng/member-b). It lives here only because PR #1 is not merged yet and member_b modules cannot be
# imported from the repo root. Once they can, delete this file and import from member_b.features_price_vol
# in member_c/shared_setup.py. Do not edit below this block: the shared feature table must match his exactly.

"""Role B: price and volatility features (project brief, section 4.1).

Input: a table with one row per (asset, minute) holding
    asset, timestamp, high, low, close, ret
where `ret` is the one-minute log return ending at that minute. Rows must be
consecutive minutes within each (asset, trading day).

Every feature at minute t uses bars up to and including t, never later ones.
Windows do not cross days: a k-minute feature is NaN for the first k-1 minutes
of each day, so no overnight move leaks into an intraday window.

Features added, for each window k in WINDOWS = (5, 15, 30):

    ret_1, ret_k          signed log return over the last 1 / k minutes
    abs_ret_k             absolute value of ret_k
    rv_1, rv_k            realized volatility: sqrt(sum of squared one-minute
                          returns over the window); rv_1 = |ret_1|
    log_rv_1, log_rv_k    log(rv + eps), the same scale as the target
    range_k               rolling high-low range: log(max high / min low)
    dist_high_k           log(close / max high over k)   (<= 0)
    dist_low_k            log(close / min low over k)    (>= 0)
    vratio_s_l            short- to long-window volatility ratio, each scaled
                          to a per-minute level: (rv_s/sqrt(s)) / (rv_l/sqrt(l))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (5, 15, 30)
RATIO_PAIRS = ((5, 30), (15, 30))
EPS = 1e-6


def feature_names(windows=WINDOWS, ratio_pairs=RATIO_PAIRS) -> list[str]:
    """All columns add_price_vol_features creates."""
    names = ["ret_1", "rv_1", "log_rv_1"]
    for k in windows:
        names += [f"ret_{k}", f"abs_ret_{k}", f"rv_{k}", f"log_rv_{k}",
                  f"range_{k}", f"dist_high_{k}", f"dist_low_{k}"]
    names += [f"vratio_{s}_{l}" for s, l in ratio_pairs]
    return names


def model_features(windows=WINDOWS, ratio_pairs=RATIO_PAIRS) -> list[str]:
    """Columns to feed a linear model.

    Drops raw rv_k (log_rv_k carries it on the target's scale) and dist_low_k,
    which equals range_k + dist_high_k exactly and would be perfectly collinear.
    """
    drop = {"rv_1"} | {f"rv_{k}" for k in windows} | {f"dist_low_{k}" for k in windows}
    return [n for n in feature_names(windows, ratio_pairs) if n not in drop]


def add_price_vol_features(df: pd.DataFrame, windows=WINDOWS,
                           ratio_pairs=RATIO_PAIRS, eps: float = EPS) -> pd.DataFrame:
    """Return a copy of df, sorted by (asset, timestamp), with feature columns added."""
    df = df.sort_values(["asset", "timestamp"]).reset_index(drop=True)
    keys = [df["asset"], df["timestamp"].dt.normalize().rename("day")]

    gaps = df.groupby(keys, sort=False)["timestamp"].diff().dropna()
    if not (gaps == pd.Timedelta(minutes=1)).all():
        raise ValueError("Rows must be consecutive minutes within each (asset, day); "
                         "fill missing minutes before building features.")

    def roll(col: pd.Series, k: int, how: str) -> pd.Series:
        rolled = getattr(col.groupby(keys, sort=False).rolling(k, min_periods=k), how)()
        return rolled.reset_index(level=[0, 1], drop=True).reindex(col.index)

    ret, ret_sq = df["ret"], df["ret"] ** 2
    new = {"ret_1": ret, "rv_1": ret.abs(), "log_rv_1": np.log(ret.abs() + eps)}
    for k in windows:
        ret_k = roll(ret, k, "sum")
        rv_k = np.sqrt(roll(ret_sq, k, "sum").clip(lower=0))
        high_k, low_k = roll(df["high"], k, "max"), roll(df["low"], k, "min")
        new[f"ret_{k}"] = ret_k
        new[f"abs_ret_{k}"] = ret_k.abs()
        new[f"rv_{k}"] = rv_k
        new[f"log_rv_{k}"] = np.log(rv_k + eps)
        new[f"range_{k}"] = np.log(high_k / low_k)
        new[f"dist_high_{k}"] = np.log(df["close"] / high_k)
        new[f"dist_low_{k}"] = np.log(df["close"] / low_k)
    for s, l in ratio_pairs:
        short, long_ = new[f"rv_{s}"] / np.sqrt(s), new[f"rv_{l}"] / np.sqrt(l)
        ratio = (short / long_).where(long_ > 0, 1.0)  # flat window: neutral value
        new[f"vratio_{s}_{l}"] = ratio.where(long_.notna())
    return df.assign(**new)
