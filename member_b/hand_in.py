"""Member B's hand-in for the one-model-per-person plan: Ridge and Lasso, pooled, shared 45 features.

Run from the repo root (about 3 minutes):

    python -m member_b.hand_in

Writes, for H = 5, 15, 30 and validation folds 1 to 4:
    member_b/preds/B_{ridge,lasso}_pooled_main_H{H}.parquet   prediction files (plan Part 3, item 1)
    member_b/results/self_check.csv, .md                      metrics by fold, next to the baseline (item 2)
    member_b/results/hyperparameters.csv, .md                 alpha search and the chosen alpha (item 3)
    member_b/results/lasso_selection.csv, lasso_sparsity.csv, coefficients.csv
                                                              which and how many features Lasso keeps (item 4)
    member_b/results/figures/                                 coefficient and regularization-path figures

The July test fold is run only with --include-test, after the whole team has frozen its models.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from member_b import linear_models as lm
from member_b import plots
from member_b.feature_table import FEATURES, load_feature_table
from member_b.metrics import baseline_log_rv, regression_metrics
from member_b.pred_io import save_predictions

HERE = Path(__file__).resolve().parent
HORIZONS = (5, 15, 30)
SETUP = "pooled"
METRICS = ["rmse", "mae", "qlike", "rank_corr"]


def self_check(preds: pd.DataFrame, df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Metrics of each model and of the baseline on the same rows, by fold and for all folds."""
    truth = df[["asset", "timestamp"]].assign(y=df[f"y_{horizon}"], y_base=baseline_log_rv(df, horizon))
    scored = preds.merge(truth, on=["asset", "timestamp"], how="left", validate="many_to_one")
    assert scored[["y", "y_base"]].notna().all().all()
    rows = []
    for model, by_model in scored.groupby("model"):
        parts = [(fold, part) for fold, part in by_model.groupby("fold")]
        if len(parts) > 1:
            parts.append(("all", by_model))
        for fold, part in parts:
            m = regression_metrics(part["y"], part["y_pred"], part["y_base"])
            b = regression_metrics(part["y"], part["y_base"])
            row = {"horizon": horizon, "model": model, "fold": fold, "rows": m["n"],
                   "assets": part["asset"].nunique()}
            for key in METRICS:
                row[key], row[f"baseline_{key}"] = m[key], b[key]
            row["r2_vs_baseline"] = m["r2_vs_baseline"]
            rows.append(row)
    return pd.DataFrame(rows)


def hyperparameters(paths: pd.DataFrame, coefs: pd.DataFrame) -> pd.DataFrame:
    """One row per (horizon, model, fold): the grid, the chosen alpha and its inner-holdout RMSE."""
    key = ["horizon", "model", "fold"]
    curve = paths.drop_duplicates(key + ["alpha"])[key + ["alpha", "inner_rmse"]]
    rows = []
    for keys, part in curve.groupby(key):
        best = part.loc[part["inner_rmse"].idxmin()]
        final = coefs[(coefs[key] == pd.Series(dict(zip(key, keys)))).all(axis=1)]
        assert np.isclose(final["alpha"].iloc[0], best["alpha"])
        rows.append(dict(zip(key, keys), alphas_tried=len(part), alpha_min=part["alpha"].min(),
                         alpha_max=part["alpha"].max(), alpha_chosen=best["alpha"],
                         inner_rmse=best["inner_rmse"],
                         at_grid_edge=bool(best["alpha"] in (part["alpha"].min(), part["alpha"].max())),
                         nonzero_coefficients=int((final["coef"] != 0).sum())))
    return pd.DataFrame(rows)


def lasso_selection(coefs: pd.DataFrame) -> pd.DataFrame:
    """For each horizon and feature: in how many folds Lasso keeps it, and its mean coefficient."""
    lasso = coefs[coefs["model"] == "lasso"]
    out = (lasso.assign(kept=lasso["coef"] != 0).groupby(["horizon", "feature"])
           .agg(folds_kept=("kept", "sum"), folds=("kept", "size"), mean_coef=("coef", "mean")).reset_index())
    out["abs_mean_coef"] = out["mean_coef"].abs()
    return out.sort_values(["horizon", "abs_mean_coef"], ascending=[True, False]).drop(columns="abs_mean_coef")


def lasso_sparsity(paths: pd.DataFrame) -> pd.DataFrame:
    """Along the Lasso path: how many features are kept at each alpha, and the inner-holdout RMSE."""
    lasso = paths[paths["model"] == "lasso"]
    return (lasso.assign(kept=lasso["coef"] != 0).groupby(["horizon", "fold", "alpha"])
            .agg(features_kept=("kept", "sum"), inner_rmse=("inner_rmse", "first")).reset_index())


def to_markdown(table: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "|".join(" --- " for _ in table.columns) + "|"]
    for _, row in table.iterrows():
        cells = [f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    results = HERE / "results"
    (results / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = load_feature_table()
    print(f"feature table: {len(df):,} rows, {len(FEATURES)} features ({time.time() - t0:.0f}s)")

    preds, coefs, paths, checks = [], [], [], []
    for horizon in HORIZONS:
        for model in lm.MODELS:
            t1 = time.time()
            p, c, pa = lm.run_setup(df, FEATURES, horizon, SETUP, model, args.include_test)
            preds.append(p), coefs.append(c), paths.append(pa)
            print(f"H={horizon:<2} {model:<5} {len(p):>9,} predictions ({time.time() - t1:.0f}s)")
        checks.append(self_check(pd.concat(preds[-len(lm.MODELS):]), df, horizon))

    preds, coefs, paths = (pd.concat(x, ignore_index=True) for x in (preds, coefs, paths))
    check = pd.concat(checks, ignore_index=True)
    validation = check[check["fold"] != "test"]
    save_predictions(preds, HERE / "preds", member="B")
    if args.include_test:
        check[check["fold"] == "test"].to_csv(results / "self_check_test.csv", index=False)
    hyper, selection = hyperparameters(paths, coefs), lasso_selection(coefs)
    for name, table in (("self_check", validation), ("hyperparameters", hyper)):
        table.to_csv(results / f"{name}.csv", index=False)
        (results / f"{name}.md").write_text(to_markdown(table))
    selection.to_csv(results / "lasso_selection.csv", index=False)
    lasso_sparsity(paths).to_csv(results / "lasso_sparsity.csv", index=False)
    coefs.to_csv(results / "coefficients.csv", index=False)

    for horizon in HORIZONS:
        kw = dict(setup=SETUP, horizon=horizon, fold="4", scope="ALL")
        plots.plot_regularization_path(paths, coefs, results / "figures" / f"lasso_path_H{horizon}.png",
                                       model="lasso", **kw)
        plots.plot_coefficients(coefs, results / "figures" / f"coefficients_H{horizon}.png", **kw)
    print(to_markdown(validation[validation["fold"] == "all"]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
