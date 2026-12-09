"""Checks for member_d/normalize.py on the real base table.

Run from the repo root:  uv run python -m member_d.check_normalize
Uses Alay's 26 activity features and fold 1 (train January-February, validate March).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from member_c.base_table import load_base_table
from member_c.features_activity import ACTIVITY_FEATURES, add_activity_features
from member_d.folds import folds
from member_d.normalize import apply_asset_norm, asset_dummies, fit_asset_stats

FEATURES = list(ACTIVITY_FEATURES)
TOL = 1e-9


def check(name: str, ok: bool) -> None:
    print(f"  {'pass' if ok else 'FAIL'}  {name}")
    if not ok:
        raise SystemExit(f"Check failed: {name}")


def main() -> None:
    df = add_activity_features(load_base_table())
    fold, train_mask, val_mask = next(folds(df["timestamp"]))
    train, val = df[train_mask], df[val_mask]
    stats = fit_asset_stats(train, FEATURES)
    z_train = apply_asset_norm(train, stats, FEATURES)
    z_val = apply_asset_norm(val, stats, FEATURES)
    print(f"Fold {fold}: {len(train):,} training rows, {len(val):,} validation rows, {len(FEATURES)} features")

    # 1. Training rows come out with mean 0 and standard deviation 1 per asset and feature.
    zt = pd.DataFrame(z_train, columns=FEATURES).assign(asset=train["asset"].astype(str).to_numpy())
    g = zt.groupby("asset")[FEATURES]
    spread = stats.xs("std", axis=1, level=1) > 0
    means, stds = g.mean().to_numpy(), g.std().to_numpy()
    check("training rows: mean 0 per asset and feature", np.nanmax(np.abs(means)) < 1e-6)
    check("training rows: std 1 per asset and feature (where spread > 0)",
          np.nanmax(np.abs(stds[spread.to_numpy()] - 1)) < 1e-6)

    # 2. No leakage: validation rows do not affect the statistics.
    val_changed = val.copy()
    val_changed[FEATURES] = val_changed[FEATURES] * 37 + 5
    stats_with_val = fit_asset_stats(pd.concat([train, val_changed]), FEATURES)
    check("statistics depend only on the rows passed in",
          fit_asset_stats(train, FEATURES).equals(stats)
          and not stats_with_val.equals(stats))

    # 3. Missing values stay missing, and nothing else becomes missing.
    raw = train[FEATURES].to_numpy(dtype=float, na_value=np.nan)
    check("NaN in exactly the input's missing places (training rows)",
          np.array_equal(np.isnan(z_train), ~np.isfinite(raw)))
    with_inf = val.head(1000).copy()
    with_inf.iloc[0, with_inf.columns.get_loc(FEATURES[0])] = np.inf
    check("+-inf becomes NaN", np.isnan(apply_asset_norm(with_inf, stats, FEATURES)[0, 0]))

    # 4. An asset with no training rows gets NaN everywhere. COIN starts on 14 April, so in
    #    fold 2 it has validation rows but no training rows.
    _, train2, val2 = list(folds(df["timestamp"]))[1]
    val2_rows = df[val2]
    coin = val2_rows["asset"].astype(str).to_numpy() == "COIN"
    z_coin = apply_asset_norm(val2_rows[coin], fit_asset_stats(df[train2], FEATURES), FEATURES)
    check(f"asset without training rows: all NaN (COIN, fold 2, {coin.sum():,} rows)",
          coin.any() and bool(np.isnan(z_coin).all()))

    # 5. Row order does not matter.
    shuffled = val.sample(frac=1, random_state=0)
    z_shuffled = pd.DataFrame(apply_asset_norm(shuffled, stats, FEATURES), index=shuffled.index)
    check("result is the same for shuffled rows",
          np.allclose(z_shuffled.loc[val.index].to_numpy(), z_val, equal_nan=True, atol=TOL))

    # 6. Independent recomputation with a pandas groupby on the validation rows.
    seen = val["asset"].astype(str).isin(stats.index).to_numpy()
    v = val.loc[seen, FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    key = val.loc[seen, "asset"].astype(str)
    mu = stats.xs("mean", axis=1, level=1).loc[key].to_numpy()
    sd = stats.xs("std", axis=1, level=1).loc[key].to_numpy()
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    check("matches an independent recomputation", np.allclose((v.to_numpy() - mu) / sd, z_val[seen],
                                                              equal_nan=True, atol=TOL))

    # 7. One-hot asset identifiers.
    assets = sorted(df["asset"].astype(str).unique())
    d = asset_dummies(val, assets)
    check("asset dummies: one 1 per row, in the right column",
          np.array_equal(d.sum(axis=1), np.ones(len(val)))
          and np.array_equal(np.asarray(assets)[d.argmax(axis=1)], val["asset"].astype(str).to_numpy()))

    # 8. Drop-in for Haocheng's stand-in: same numbers wherever the stand-in is defined.
    #    (The stand-in differs only on +-inf, which it does not replace with NaN.)
    from member_b import standins
    standin = standins.apply_asset_norm(val, standins.fit_asset_stats(train, FEATURES), FEATURES)
    check("same output as the stand-in in member_b/standins.py",
          np.allclose(standin, z_val, equal_nan=True, atol=TOL))

    print("All checks passed.")


if __name__ == "__main__":
    main()
