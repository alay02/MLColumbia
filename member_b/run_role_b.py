"""Role B: run Ridge and Lasso end to end and write predictions, coefficients and plots.

Run from the repo root:
    python -m member_b.run_role_b                                  # all 17 assets, H=15, all setups
    python -m member_b.run_role_b --assets TSLA --setups per_asset # quick single-asset run
    python -m member_b.run_role_b --horizons 5 15 30               # all three horizons
    python -m member_b.run_role_b --features all --setups pooled   # the shared 45 features

The July test fold is only run with --include-test. Leave it off until every
modeling decision is final.

Data and targets come from Brant's base table (base_table.py). Pass
--standin-data to rebuild them from the raw CSV files with standins.py instead.
Folds come from member_d/folds.py (Ben's shared splitter; the test fold is July only).
Rows where the next or previous H minutes have zero volatility are left out
(base_table.drop_zero_volatility). --features price_vol (default) uses Role B's
19 features; --features all uses the shared 45 (feature_table.py). Per-asset
normalization is still a stand-in.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from member_b import linear_models as lm
from member_b import plots
from member_b.base_table import BASE_TABLE, drop_zero_volatility, load_base_table
from member_b.features_price_vol import add_price_vol_features, model_features
from member_b.metrics import baseline_log_rv
from member_b.pred_io import TIMEZONE, save_predictions
from member_b.standins import ASSETS, add_targets, load_all
from member_d.folds import folds

HERE = Path(__file__).resolve().parent


def baseline_predictions(df: pd.DataFrame, horizon: int, include_test: bool) -> pd.DataFrame:
    """Baseline forecasts for every row that has a baseline value and a target."""
    data = df[["asset", "timestamp"]].assign(y_pred=baseline_log_rv(df, horizon), y=df[f"y_{horizon}"])
    data = data.dropna().reset_index(drop=True)
    parts = [data.loc[val, ["asset", "timestamp", "y_pred"]].assign(fold=fold)
             for fold, _, val in folds(data["timestamp"], include_test)]
    return pd.concat(parts, ignore_index=True).assign(
        horizon=horizon, model="baseline", setup="none", variant="main")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assets", nargs="+", default=ASSETS)
    parser.add_argument("--horizons", nargs="+", type=int, default=[15])
    parser.add_argument("--setups", nargs="+", default=list(lm.SETUPS), choices=lm.SETUPS)
    parser.add_argument("--models", nargs="+", default=list(lm.MODELS), choices=lm.MODELS)
    parser.add_argument("--features", default="price_vol", choices=("price_vol", "all"),
                        help="price_vol: Role B's 19 features; all: the shared 45")
    parser.add_argument("--out", default=str(HERE / "outputs"))
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--base", default=str(BASE_TABLE), help="path to the base table")
    parser.add_argument("--standin-data", action="store_true",
                        help="build data and targets from the raw CSV files instead")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    features = model_features()
    if args.standin_data:
        df = load_all(args.assets)  # raw files hold New York local time without a timezone
        df["timestamp"] = df["timestamp"].dt.tz_localize(TIMEZONE)
        df = add_targets(add_price_vol_features(df))
    elif args.features == "all":
        from member_b.feature_table import FEATURES as features, load_feature_table
        df = load_feature_table(args.base, args.assets)
    else:
        df = drop_zero_volatility(add_price_vol_features(load_base_table(args.base, args.assets)))
    print(f"loaded {len(df):,} rows, {df['asset'].nunique()} assets, "
          f"{len(features)} features ({time.time() - t0:.0f}s)")

    target_cols = [c for c in df.columns if c.startswith("y_")]
    df[["asset", "timestamp"] + target_cols].to_csv(out / "targets.csv.gz", index=False)

    preds, coefs, paths = [], [], []
    for horizon in args.horizons:
        preds.append(baseline_predictions(df, horizon, args.include_test))
        for setup in args.setups:
            for model in args.models:
                t1 = time.time()
                p, c, pa = lm.run_setup(df, features, horizon, setup, model, args.include_test)
                preds.append(p), coefs.append(c), paths.append(pa)
                print(f"H={horizon:<2} {setup:<15} {model:<5} {len(p):>9,} predictions "
                      f"({time.time() - t1:.0f}s)")

    save_predictions(pd.concat(preds, ignore_index=True), out / "preds", member="B")
    coefs, paths = pd.concat(coefs, ignore_index=True), pd.concat(paths, ignore_index=True)
    coefs.to_csv(out / "coefficients.csv", index=False)
    paths.to_csv(out / "regularization_paths.csv.gz", index=False)

    for horizon in args.horizons:
        for setup in args.setups:
            scope = "ALL" if setup != "per_asset" else coefs.loc[coefs["setup"] == setup, "scope"].iloc[0]
            kw = dict(setup=setup, horizon=horizon, fold="4", scope=scope)
            if "lasso" in args.models:
                plots.plot_regularization_path(
                    paths, coefs, out / "figures" / f"lasso_path_{setup}_H{horizon}.png", model="lasso", **kw)
            if set(args.models) == set(lm.MODELS):
                plots.plot_coefficients(coefs, out / "figures" / f"coefs_{setup}_H{horizon}.png", **kw)
    print(f"done in {time.time() - t0:.0f}s; outputs in {out}")


if __name__ == "__main__":
    main()
