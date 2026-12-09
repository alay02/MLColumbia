"""Member D's hand-in for the one-model-per-person plan: pooled MLP on the shared 45 features.

Run from the repo root:

    uv run python -m member_d.hand_in            # full run: 40 settings, folds 1-4, H = 5, 15, 30
    uv run python -m member_d.hand_in --smoke    # 2-minute check of the whole pipeline (not a result)

Procedure for each horizon and each of folds 1-4 (plan Part 1, "Choosing hyperparameters"):
    1. inner holdout = last 20% of the fold's training days (member_d.folds.inner_holdout_days);
    2. train each of the 40 settings on the fit days, early-stopping on the holdout days;
    3. pick the setting with the lowest holdout RMSE;
    4. refit it on all training days for its best epoch count, then predict the validation month.
Every horizon is tuned separately. Seed 42 throughout, except in the seed-noise check.

Writes:
    member_d/preds/D_mlp_pooled_main_H{H}.parquet   prediction files (plan Part 3, item 1)
    member_d/results/self_check.csv, .md            metrics by fold next to the baseline (item 2)
    member_d/results/hyperparameters.csv, .md       chosen setting per horizon and fold (item 3)
    member_d/results/search_log.csv                 every setting tried, with its holdout RMSE
    member_d/results/learning_curves.csv            holdout RMSE by epoch, chosen settings (item 4)
    member_d/results/seed_noise.csv, .md            how much the score moves with the random seed
    member_d/results/figures/learning_curves.png    the finding figure (item 4)

Resumable: each (horizon, fold) is saved to member_d/outputs/ when it finishes, and a rerun
skips finished work. The July test fold runs only with --include-test, after the team freezes
all models.
"""
from __future__ import annotations

import argparse
import itertools
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from member_b.feature_table import FEATURES, load_feature_table
from member_b.hand_in import self_check, to_markdown
from member_b.metrics import regression_metrics
from member_b.pred_io import save_predictions
from member_d.folds import folds, inner_holdout_days
from member_d.mlp import SEED, refit_predict, search_fit

HERE = Path(__file__).resolve().parent
HORIZONS = (5, 15, 30)
MODEL, SETUP, VARIANT = "mlp", "pooled", "main"
NOISE_SEEDS = (42, 43, 44, 45, 46)

# 40 settings: 5 architectures x 2 learning rates x 4 weight decays.
HIDDEN = [(64,), (128,), (64, 32), (128, 64), (256, 128)]
LEARNING_RATES = [1e-3, 3e-3]
WEIGHT_DECAYS = [1e-5, 1e-4, 1e-3, 1e-2]
CONFIGS = [{"id": i, "hidden": h, "lr": lr, "alpha": a}
           for i, (h, lr, a) in enumerate(itertools.product(HIDDEN, LEARNING_RATES, WEIGHT_DECAYS))]


def fold_data(rows: pd.DataFrame, train, val, horizon: int) -> dict:
    """Arrays for one fold: fit/holdout split of the training rows, and the validation rows."""
    tr, va = rows[train], rows[val]
    day = tr["timestamp"].dt.normalize()
    fit_days, hold_days = inner_holdout_days(day)
    target = f"y_{horizon}"
    return {"X": tr[FEATURES].to_numpy(float), "y": tr[target].to_numpy(float),
            "fit": day.isin(fit_days).to_numpy(), "hold": day.isin(hold_days).to_numpy(),
            "X_val": va[FEATURES].to_numpy(float), "val_rows": va[["asset", "timestamp"]],
            "y_val": va[target].to_numpy(float), "fit_days": len(fit_days), "hold_days": len(hold_days)}


def run_fold(d: dict, configs: list[dict], horizon: int, fold: str) -> dict:
    """Search all settings on the inner holdout, refit the best one, predict the validation month."""
    X, y, fit, hold = d["X"], d["y"], d["fit"], d["hold"]
    search, curves = [], []
    for cfg in configs:
        r = search_fit(cfg, X[fit], y[fit], X[hold], y[hold])
        search.append({"horizon": horizon, "fold": fold, "config_id": cfg["id"], "hidden": str(cfg["hidden"]),
                       "lr": cfg["lr"], "alpha": cfg["alpha"], "holdout_rmse": r["holdout_rmse"],
                       "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "seconds": r["seconds"]})
        curves.append(r["curve"].assign(horizon=horizon, fold=fold, config_id=cfg["id"]))
        print(f"    config {cfg['id']:>2} {str(cfg['hidden']):<11} lr={cfg['lr']:<6g} alpha={cfg['alpha']:<6g} "
              f"holdout RMSE {r['holdout_rmse']:.4f}  epoch {r['best_epoch']:>2}/{r['epochs_run']:<2} "
              f"({r['seconds']:.0f}s)", flush=True)
    search = pd.DataFrame(search)
    best = search.loc[search["holdout_rmse"].idxmin()]
    cfg = next(c for c in configs if c["id"] == best["config_id"])
    t0 = time.time()
    y_pred = refit_predict(cfg, int(best["best_epoch"]), X, y, d["X_val"])
    if not np.isfinite(y_pred).all():
        raise ValueError(f"H={horizon} fold {fold}: non-finite predictions")
    preds = d["val_rows"].assign(horizon=horizon, fold=fold, model=MODEL, setup=SETUP, variant=VARIANT,
                                 y_pred=y_pred)
    return {"search": search, "curves": pd.concat(curves, ignore_index=True), "preds": preds,
            "best_id": int(best["config_id"]), "refit_seconds": time.time() - t0,
            "rows": {"fit_rows": int(fit.sum()), "holdout_rows": int(hold.sum()), "train_rows": len(y),
                     "val_rows": len(y_pred), "fit_days": d["fit_days"], "holdout_days": d["hold_days"]}}


def hyperparameter_table(parts: dict) -> pd.DataFrame:
    rows = []
    for (horizon, fold), p in sorted(parts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        s = p["search"].sort_values("holdout_rmse")
        best, second = s.iloc[0], s.iloc[1] if len(s) > 1 else s.iloc[0]
        rows.append({"horizon": horizon, "fold": fold, "settings_tried": len(s), "chosen_id": int(best["config_id"]),
                     "hidden": best["hidden"], "lr": best["lr"], "alpha": best["alpha"],
                     "epochs": int(best["best_epoch"]), "inner_rmse": best["holdout_rmse"],
                     "runner_up_gap": second["holdout_rmse"] - best["holdout_rmse"],
                     "at_grid_edge": bool(best["alpha"] in (min(WEIGHT_DECAYS), max(WEIGHT_DECAYS))
                                          or best["best_epoch"] == best["epochs_run"]),
                     **p["rows"]})
    return pd.DataFrame(rows)


def seed_noise(rows_by_h: dict, parts: dict, horizon: int, fold_names) -> pd.DataFrame:
    """Refit the chosen setting with several seeds; report the spread of holdout and validation RMSE."""
    out = []
    for name, train, val in folds(rows_by_h[horizon]["timestamp"]):
        if name not in fold_names:
            continue
        d = fold_data(rows_by_h[horizon], train, val, horizon)
        p = parts[(horizon, name)]
        best = p["search"].set_index("config_id").loc[p["best_id"]]
        cfg = next(c for c in CONFIGS if c["id"] == p["best_id"])
        for seed in NOISE_SEEDS:
            r = search_fit(cfg, d["X"][d["fit"]], d["y"][d["fit"]], d["X"][d["hold"]], d["y"][d["hold"]], seed=seed)
            y_pred = refit_predict(cfg, r["best_epoch"], d["X"], d["y"], d["X_val"], seed=seed)
            val_rmse = regression_metrics(d["y_val"], y_pred)["rmse"]
            out.append({"horizon": horizon, "fold": name, "config_id": cfg["id"], "seed": seed,
                        "holdout_rmse": r["holdout_rmse"], "best_epoch": r["best_epoch"], "val_rmse": val_rmse})
            print(f"    seed {seed}: holdout {r['holdout_rmse']:.4f}  validation {val_rmse:.4f}", flush=True)
    return pd.DataFrame(out)


def plot_learning_curves(curves: pd.DataFrame, hyper: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    horizons = sorted(hyper["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(4.2 * len(horizons), 3.4), squeeze=False)
    for ax, h in zip(axes[0], horizons):
        for _, row in hyper[hyper["horizon"] == h].iterrows():
            c = curves[(curves["horizon"] == h) & (curves["fold"] == row["fold"])
                       & (curves["config_id"] == row["chosen_id"])]
            line, = ax.plot(c["epoch"], c["holdout_rmse"], label=f"fold {row['fold']}")
            ax.scatter([row["epochs"]], [row["inner_rmse"]], color=line.get_color(), zorder=3, s=18)
        ax.set_title(f"H = {h} min")
        ax.set_xlabel("epoch (passes over the fit days)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("inner-holdout RMSE")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle("MLP learning curves, chosen setting per fold (dot = early-stopping epoch)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", action="store_true", help="2 settings, folds 1-2, H = 15; writes to outputs only")
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--skip-seeds", action="store_true", help="skip the seed-noise check")
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.include_test:
        parser.error("--include-test is not allowed with --smoke")

    configs = CONFIGS[:: len(CONFIGS) // 2][:2] if args.smoke else CONFIGS
    horizons = [15] if args.smoke else args.horizons
    fold_names = ("1", "2") if args.smoke else ("1", "2", "3", "4") + (("test",) if args.include_test else ())
    run_name = "smoke" if args.smoke else "full"
    parts_dir = HERE / f"outputs/{run_name}/parts"
    results = HERE / ("outputs/smoke/results" if args.smoke else "results")
    preds_dir = HERE / ("outputs/smoke/preds" if args.smoke else "preds")
    for d in (parts_dir, results / "figures", preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = load_feature_table()
    print(f"feature table: {len(df):,} rows, {len(FEATURES)} features, {len(configs)} settings ({time.time() - t0:.0f}s)")
    rows_by_h = {h: df.dropna(subset=FEATURES + [f"y_{h}"]).reset_index(drop=True) for h in horizons}

    parts = {}
    for h in horizons:
        rows = rows_by_h[h]
        for name, train, val in folds(rows["timestamp"], include_test=args.include_test):
            if name not in fold_names:
                continue
            path = parts_dir / f"H{h}_fold{name}.pkl"
            if path.exists():
                parts[(h, name)] = pickle.loads(path.read_bytes())
                print(f"H={h} fold {name}: already done, loaded", flush=True)
                continue
            print(f"H={h} fold {name}: {int(train.sum()):,} training rows, {int(val.sum()):,} validation rows", flush=True)
            t1 = time.time()
            part = run_fold(fold_data(rows, train, val, h), configs, h, name)
            part["seconds"] = time.time() - t1
            path.write_bytes(pickle.dumps(part))
            parts[(h, name)] = part
            print(f"  chose config {part['best_id']}, fold done in {part['seconds']:.0f}s", flush=True)

    preds = pd.concat([p["preds"] for p in parts.values()], ignore_index=True)
    hyper = hyperparameter_table(parts)
    search = pd.concat([p["search"] for p in parts.values()], ignore_index=True)
    chosen = hyper[["horizon", "fold", "chosen_id"]].rename(columns={"chosen_id": "config_id"})
    curves = pd.concat([p["curves"] for p in parts.values()], ignore_index=True).merge(chosen)
    check = pd.concat([self_check(preds[preds["horizon"] == h], df, h) for h in horizons], ignore_index=True)
    validation = check[check["fold"] != "test"]

    save_predictions(preds, preds_dir, member="D")
    if args.include_test:
        check[check["fold"] == "test"].to_csv(results / "self_check_test.csv", index=False)
    for name, table in (("self_check", validation), ("hyperparameters", hyper)):
        table.to_csv(results / f"{name}.csv", index=False)
        (results / f"{name}.md").write_text(to_markdown(table))
    search.to_csv(results / "search_log.csv", index=False)
    curves.to_csv(results / "learning_curves.csv", index=False)
    plot_learning_curves(curves, hyper, results / "figures" / "learning_curves.png")

    if not args.skip_seeds:
        h = 15 if 15 in horizons else horizons[0]
        print(f"seed-noise check: H={h}, seeds {NOISE_SEEDS}", flush=True)
        noise = seed_noise(rows_by_h, parts, h, [f for f in fold_names if f != "test"])
        noise.to_csv(results / "seed_noise.csv", index=False)
        summary = noise.groupby(["horizon", "fold", "config_id"]).agg(
            holdout_mean=("holdout_rmse", "mean"), holdout_sd=("holdout_rmse", "std"),
            val_mean=("val_rmse", "mean"), val_sd=("val_rmse", "std"), val_min=("val_rmse", "min"),
            val_max=("val_rmse", "max")).reset_index()
        (results / "seed_noise.md").write_text(to_markdown(summary))
        print(to_markdown(summary))

    print(to_markdown(validation[validation["fold"] == "all"]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
