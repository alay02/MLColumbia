"""Role B: run Ridge and Lasso end to end and write predictions, coefficients and plots.

Examples:
    python run_role_b.py                                  # all 17 assets, H=15, all setups
    python run_role_b.py --assets TSLA --setups per_asset # quick single-asset run
    python run_role_b.py --horizons 5 15 30               # all three horizons

The July test fold is only run with --include-test. Leave it off until every
modeling decision is final.

Data and targets come from Brant's base table (base_table.py). Pass
--standin-data to rebuild them from the raw CSV files with standins.py instead.
Folds come from folds.py (draft for Ben to review). Normalization, baseline and
metrics are still stand-ins, and only
Role B's own price and volatility features are used.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

import linear_models as lm
import plots
from base_table import BASE_TABLE, load_base_table
from features_price_vol import add_price_vol_features, model_features
from pred_io import save_predictions
from folds import folds
from standins import ASSETS, add_targets, baseline_log_rv, load_all

HERE = Path(__file__).resolve().parent


def baseline_predictions(df: pd.DataFrame, horizon: int, include_test: bool) -> pd.DataFrame:
    """Stand-in for Member E's baseline prediction files."""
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
    parser.add_argument("--out", default=str(HERE / "outputs"))
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--base", default=str(BASE_TABLE), help="path to the base table")
    parser.add_argument("--standin-data", action="store_true",
                        help="build data and targets from the raw CSV files instead")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.standin_data:
        df = add_targets(add_price_vol_features(load_all(args.assets)))
    else:
        df = add_price_vol_features(load_base_table(args.base, args.assets))
    features = model_features()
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
