"""Final July test for every model, run from each member's own modelling code.

Run from the repo root:

    uv run python -m final_test.run_test_fold --fold test          # the July test, all models, H = 5, 15, 30
    uv run python -m final_test.run_test_fold --fold 1 --models rf --horizons 30   # replay check

What it does for one model, one horizon and one fold:
    1. takes the training and evaluation rows of that fold from member_d.folds
       (fold "test": train on January to June, evaluate on July);
    2. chooses the hyperparameters on the inner holdout of the training days only
       (the last 20% of training days), with the member's own grid and code;
    3. refits on all training days and predicts the evaluation month.
Nothing is chosen with the evaluation month. July is predicted once per model and horizon.

The model code is imported from the members' folders and is not changed:
    baseline, Ridge, Lasso   member_b.linear_models, member_b.metrics
    PLS                      member_e.pipeline (PathFit, fit_official)
    XGBoost                  member_c.xgb_runner, member_c.xgb_protocol
    MLP                      member_d.hand_in (fold_data, run_fold)
    Random Forest            member_a.run_random_forest (GRID, estimator, inner_masks)

Replay check: with --fold 1, 2, 3 or 4 the script refits that validation fold and compares its
forecasts with the member's handed-in prediction file. This shows that the script runs each model
the way its owner did, before July is touched.

Writes (fold "test"):
    final_test/preds/{member}_{model}_{setup}_main_H{H}.parquet   forecasts for July
    final_test/results/hyperparameters_test.csv                   the setting chosen for each model
Writes (replay check):
    final_test/results/replay_check.csv                           difference from the hand-in files

Finished (model, horizon) pairs are skipped on a rerun, so an interrupted run can be restarted.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from member_b.feature_table import FEATURES, load_feature_table
from member_b.metrics import baseline_log_rv
from member_b.pred_io import save_predictions, validate_predictions
from member_d.folds import eligible_assets, folds, inner_holdout_days

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HORIZONS = (5, 15, 30)
MODELS = ("baseline", "ridge", "lasso", "pls", "xgb", "mlp", "rf")  # fast models first
MEMBER = {"baseline": "B", "ridge": "B", "lasso": "B", "pls": "E", "xgb": "C", "mlp": "D", "rf": "A"}
HAND_IN_DIR = {"ridge": "member_b/preds", "lasso": "member_b/preds", "pls": "member_e/preds",
               "xgb": "member_c/preds", "mlp": "member_d/preds", "rf": "member_a/preds"}


def fold_masks(timestamps: pd.Series, fold: str):
    """(train_mask, eval_mask) of one fold, from the team's fold splitter."""
    for name, train, val in folds(timestamps, include_test=True):
        if name == fold:
            return train, val
    raise ValueError(f"unknown fold {fold!r}")


def usable_rows(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Rows with all 45 features and a valid target: the rule every member uses for the main result."""
    return df.dropna(subset=FEATURES + [f"y_{horizon}"]).reset_index(drop=True)


def tag(rows: pd.DataFrame, y_pred, horizon: int, fold: str, model: str, setup: str = "pooled") -> pd.DataFrame:
    return rows[["asset", "timestamp"]].assign(horizon=horizon, fold=fold, model=model, setup=setup,
                                               variant="main", y_pred=np.asarray(y_pred, dtype=float))


# ---- one function per model: returns (predictions, chosen setting) ------------------------------------------


def run_baseline(df, horizon, fold):
    """Member B's baseline: log realized volatility of the past H minutes. Nothing is fitted."""
    data = df[["asset", "timestamp"]].assign(y_pred=baseline_log_rv(df, horizon), y=df[f"y_{horizon}"])
    data = data.dropna().reset_index(drop=True)
    _, val = fold_masks(data["timestamp"], fold)
    return tag(data[val], data.loc[val, "y_pred"], horizon, fold, "baseline", setup="none"), {}


def run_linear(model):
    """Member B's pooled Ridge or Lasso: alpha chosen on the inner holdout (member_b.linear_models)."""
    def run(df, horizon, fold):
        from member_b import linear_models as lm
        data = df[["asset", "timestamp"] + FEATURES].assign(y=df[f"y_{horizon}"])
        data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        train_mask, val_mask = fold_masks(data["timestamp"], fold)
        train, val = data[train_mask], data[val_mask]
        pred, coefs, _ = lm._fit_predict(train, val, FEATURES, "pooled", model, eligible_assets(train))
        chosen = {"alpha": float(coefs["alpha"].iloc[0])}
        if model == "lasso":
            chosen["features_kept"] = int((coefs["coef"] != 0).sum())
        return tag(val, pred, horizon, fold, model), chosen
    return run


def run_pls(df, horizon, fold):
    """Member E's PLS: number of components k (1 to 30) chosen on the inner holdout (member_e.pipeline)."""
    from member_e.pipeline import K_GRIDS, PathFit, fit_official, rmse
    rows = usable_rows(df, horizon)
    train, val = fold_masks(rows["timestamp"], fold)
    X = rows[FEATURES].to_numpy(dtype=np.float64)
    y = rows[f"y_{horizon}"].to_numpy(dtype=np.float64)
    day = rows["timestamp"].dt.normalize()
    fit_days, hold_days = inner_holdout_days(day[train].to_numpy())
    inner_fit = train & day.isin(fit_days).to_numpy()
    inner_hold = train & day.isin(hold_days).to_numpy()
    search = PathFit(X[inner_fit], y[inner_fit], ("pls",))
    hold_path = rmse(search.predict(X[inner_hold])["pls"], y[inner_hold])
    k_grid = K_GRIDS["pls"]
    grid = np.asarray(hold_path[:len(k_grid)])
    k_best = k_grid[int(np.argmin(grid))]
    predict, _ = fit_official("pls", k_best, X[train], y[train])
    return tag(rows[val], predict(X[val]), horizon, fold, "pls"), {"k": int(k_best), "inner_rmse": float(grid.min())}


def run_xgb(df, horizon, fold):
    """Member C's XGBoost: 40 settings with early stopping on the inner holdout (member_c.xgb_runner)."""
    from xgboost import XGBRegressor
    from member_c.pipeline import FEATURE_SETS, MAIN
    from member_c.shared_setup import usable_mask
    from member_c.xgb_protocol import MODEL_SEED, N_CONFIGS, TUNED_NAMES, refit_params, sample_configs
    from member_c.xgb_runner import refit_matrices, search_fit, search_matrices
    features, use_tod = FEATURE_SETS[MAIN[0]]
    usable = usable_mask(df, horizon, features, complete=True)
    train, val = (m & usable for m in fold_masks(df["timestamp"], fold))
    mats = search_matrices(df, train, horizon, features, use_tod=use_tod)
    logged = []
    for cfg in sample_configs()[:N_CONFIGS]:
        _, row = search_fit(cfg, mats, setup="pooled", fold=fold, H=horizon)
        logged.append(row)
        print(f"    xgb config {cfg['config_id']:>2}: {row['best_iteration'] + 1:>4} trees, "
              f"holdout RMSE {row['inner_rmse']:.4f} ({row['train_seconds']:.0f}s)", flush=True)
    logged = pd.DataFrame(logged)
    best = logged.loc[logged["inner_rmse"].astype(float).idxmin()]
    cfg = next(c for c in sample_configs()[:N_CONFIGS] if c["config_id"] == int(best["config_id"]))
    mats = refit_matrices(df, train, val, horizon, features, use_tod=use_tod)
    model = XGBRegressor(**refit_params(cfg, int(best["best_iteration"]), seed=MODEL_SEED))
    model.fit(mats.train.X, mats.train.y)
    rows = mats.eval.rows.assign(asset=mats.eval.rows["asset"].astype(str))
    chosen = {"config_id": int(best["config_id"]), "trees": int(best["best_iteration"]) + 1,
              "inner_rmse": float(best["inner_rmse"]), **{k: cfg[k] for k in TUNED_NAMES}}
    return tag(rows, model.predict(mats.eval.X), horizon, fold, "xgb"), chosen


def run_mlp(df, horizon, fold):
    """Member D's MLP: 40 settings with early stopping on the inner holdout (member_d.hand_in)."""
    from member_d.hand_in import CONFIGS, fold_data, run_fold
    rows = usable_rows(df, horizon)
    train, val = fold_masks(rows["timestamp"], fold)
    part = run_fold(fold_data(rows, train, val, horizon), CONFIGS, horizon, fold)
    best = part["search"].sort_values("holdout_rmse").iloc[0]
    chosen = {"config_id": int(best["config_id"]), "hidden": best["hidden"], "lr": float(best["lr"]),
              "alpha": float(best["alpha"]), "epochs": int(best["best_epoch"]),
              "inner_rmse": float(best["holdout_rmse"])}
    return part["preds"], chosen


def run_rf(df, horizon, fold, jobs=8):
    """Member A's Random Forest: 3 settings scored on the inner holdout (member_a.run_random_forest)."""
    import gc
    from member_a.run_random_forest import GRID, estimator, horizon_rows, inner_masks
    rows = horizon_rows(df, horizon)
    X = rows[FEATURES].to_numpy(dtype="float32")
    y = rows[f"y_{horizon}"].to_numpy(dtype=float)
    train, val = fold_masks(rows["timestamp"], fold)
    fit, hold = inner_masks(rows, train, horizon)
    scores = []
    for cid, config in enumerate(GRID):
        t0 = time.time()
        model = estimator(config, jobs).fit(X[fit], y[fit])
        scores.append((float(np.sqrt(np.mean((y[hold] - model.predict(X[hold])) ** 2))), cid))
        print(f"    rf config {cid} {config}: holdout RMSE {scores[-1][0]:.4f} ({time.time() - t0:.0f}s)", flush=True)
        del model
        gc.collect()
    inner_rmse, cid = min(scores)  # lowest holdout RMSE, ties to the lower config id (as in the hand-in)
    model = estimator(GRID[cid], jobs).fit(X[train], y[train])
    return tag(rows[val], model.predict(X[val]), horizon, fold, "rf"), {"config_id": cid, **GRID[cid],
                                                                         "inner_rmse": inner_rmse}


RUNNERS = {"baseline": run_baseline, "ridge": run_linear("ridge"), "lasso": run_linear("lasso"),
           "pls": run_pls, "xgb": run_xgb, "mlp": run_mlp, "rf": run_rf}


# ---- replay check and main ----------------------------------------------------------------------------------


def replay_difference(preds: pd.DataFrame, df: pd.DataFrame, model: str, horizon: int, fold: str) -> dict:
    """Compare refitted forecasts for a validation fold with the member's handed-in file."""
    hand_in = pd.read_parquet(ROOT / HAND_IN_DIR[model] / f"{MEMBER[model]}_{model}_pooled_main_H{horizon}.parquet")
    hand_in = validate_predictions(hand_in)
    hand_in = hand_in[hand_in["fold"] == fold]
    both = validate_predictions(preds).merge(hand_in, on=["asset", "timestamp"], suffixes=("", "_hand_in"))
    y = df[["asset", "timestamp", f"y_{horizon}"]].rename(columns={f"y_{horizon}": "y"})
    both = both.merge(y, on=["asset", "timestamp"])
    rmse = lambda col: float(np.sqrt(np.mean((both["y"] - both[col]) ** 2)))
    return {"model": model, "horizon": horizon, "fold": fold, "rows_refit": len(preds), "rows_hand_in": len(hand_in),
            "rows_matched": len(both), "rmse_refit": rmse("y_pred"), "rmse_hand_in": rmse("y_pred_hand_in"),
            "max_abs_diff": float((both["y_pred"] - both["y_pred_hand_in"]).abs().max()),
            "corr": float(np.corrcoef(both["y_pred"], both["y_pred_hand_in"])[0, 1])}


def append_csv(path: Path, row: dict, key: tuple[str, ...]) -> None:
    """Add one row to a results file. An earlier row with the same key (a rerun) is replaced."""
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        same = np.ones(len(old), dtype=bool)
        for column in key:
            same &= (old[column].astype(str) == str(row[column])).to_numpy()
        table = pd.concat([old[~same], table], ignore_index=True)
    table.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fold", required=True, choices=("1", "2", "3", "4", "test"))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS), choices=HORIZONS)
    args = parser.parse_args()
    is_test = args.fold == "test"
    preds_dir, results = HERE / "preds", HERE / "results"
    results.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = load_feature_table()
    print(f"feature table: {len(df):,} rows, {len(FEATURES)} features ({time.time() - t0:.0f}s)", flush=True)

    for model in args.models:
        for horizon in args.horizons:
            setup = "none" if model == "baseline" else "pooled"
            out = preds_dir / f"{MEMBER[model]}_{model}_{setup}_main_H{horizon}.parquet"
            if is_test and out.exists():
                print(f"{model} H={horizon}: already done, skipped", flush=True)
                continue
            if not is_test and model == "baseline":
                continue  # nothing is fitted, so there is nothing to replay
            print(f"{model} H={horizon} fold {args.fold}: start", flush=True)
            t1 = time.time()
            preds, chosen = RUNNERS[model](df, horizon, args.fold)
            seconds = time.time() - t1
            if not np.isfinite(preds["y_pred"]).all():
                raise ValueError(f"{model} H={horizon}: non-finite forecasts")
            if is_test:
                days = preds["timestamp"].dt.tz_convert("America/New_York")
                assert days.min() >= pd.Timestamp("2021-07-01", tz="America/New_York")
                assert days.max() < pd.Timestamp("2021-08-01", tz="America/New_York")
                save_predictions(preds, preds_dir, member=MEMBER[model])
                append_csv(results / "hyperparameters_test.csv",
                           {"model": model, "horizon": horizon, "rows": len(preds), "seconds": round(seconds, 1),
                            "chosen": "; ".join(f"{k}={v}" for k, v in chosen.items())}, key=("model", "horizon"))
                print(f"{model} H={horizon}: {len(preds):,} July forecasts, {chosen} ({seconds:.0f}s)", flush=True)
            else:
                diff = replay_difference(preds, df, model, horizon, args.fold)
                append_csv(results / "replay_check.csv", {**diff, "seconds": round(seconds, 1)},
                           key=("model", "horizon", "fold"))
                print(f"{model} H={horizon} fold {args.fold}: refit RMSE {diff['rmse_refit']:.6f}, hand-in "
                      f"{diff['rmse_hand_in']:.6f}, max |diff| {diff['max_abs_diff']:.2e}, rows "
                      f"{diff['rows_matched']:,}/{diff['rows_hand_in']:,} ({seconds:.0f}s)", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
