"""Tasks 4 and 5: XGBoost pooled search, per-asset models, the four-stock check and the seed-noise check.

    uv run python -m member_c.pipeline --H 15                       # full run (all steps)
    uv run python -m member_c.pipeline --H 15 --steps pooled        # one step
    uv run python -m member_c.pipeline --smoke                      # tiny run to check that everything works

Steps, in order (each follows member_c/tuning_protocol.md):
  pooled     For each fold: search the 40 shared configurations on the inner holdout, pick the lowest holdout
             RMSE, refit on the whole training part, predict the validation month.
  per_asset  For each fold and stock: borrow that fold's pooled winner, choose the tree count by early stopping
             on the stock's own inner holdout, refit, predict.
  check      For TSLA, ASML, USX, COIN: run the full search per stock ("own_tuned") and compare with the
             borrowed settings on the validation months.
  seeds      Refit the pooled winner of the last fold with seeds 42, 43, 44: the spread is the seed noise.
  summary    Tables, the per-asset tuning decision, the candidate default parameters, training time.

The run is resumable: every fit is appended to run_log.csv as it finishes and every refit saves its
predictions, so rerunning the same command skips finished work. Outputs go to
member_c/results/runs/<run-name>/H<H>/. Prediction files are copied to the shared preds/ folder only
with --publish, and never for --smoke runs.

Placeholders until teammates deliver: the fold splitter (standin_folds) and the baseline used in the
summary (standin_baseline). Feature groups are added in FEATURE_SETS / add_features.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

from member_c.base_table import NOT_FEATURE_COLUMNS, load_base_table
from member_c.features_activity import ACTIVITY_FEATURES, add_activity_features
from member_c.predictions import save_predictions
from member_c.standin_baseline import baseline_log_rv
from member_c.standin_folds import VALIDATION_FOLDS, standin_folds
from member_c.xgb_protocol import (FIXED_PARAMS, LOG_COLUMNS, N_CONFIGS, PER_ASSET_MIN_RELATIVE_GAIN,
                                   PER_ASSET_MIN_WINS, PROTOCOL_VERSION, SEED_CHECK_SEEDS, MODEL_SEED, TUNED_NAMES,
                                   refit_params, sample_configs)
from member_c.xgb_runner import machine_name, refit_matrices, search_fit, search_matrices

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = Path(__file__).resolve().parent / "results" / "runs"
SHARED_PREDS_DIR = REPO_ROOT / "preds"

# ---- things that change when teammates deliver -------------------------------------------------------------

FOLD_SPLITTER = standin_folds  # replace with Ben's splitter: yields (fold_name, train_mask, val_mask)

FEATURE_SETS = {
    "activity": list(ACTIVITY_FEATURES),
    # "all": list(ACTIVITY_FEATURES) + HAOCHENG_FEATURES + BEN_FEATURES + RICKY_FEATURES,
}


def add_features(df, feature_set):
    """Add every feature column the chosen set needs. Extend when other groups are in the table."""
    df = add_activity_features(df)
    missing = [c for c in FEATURE_SETS[feature_set] if c not in df.columns]
    if missing:
        raise ValueError(f"feature set {feature_set!r} needs columns not in the table: {missing[:5]}")
    leaked = set(FEATURE_SETS[feature_set]) & set(NOT_FEATURE_COLUMNS)
    if leaked:
        raise ValueError(f"target or metadata columns used as features: {sorted(leaked)}")
    return df


# Minimum data for a stock to get its own model in a fold (team decision 3 is still open). Both proposals
# are applied until it is settled: Alay's 10 trading days (5 fit + 5 holdout) and Haocheng's 2,000 rows.
MIN_TRAIN_DAYS = 10
MIN_TRAIN_ROWS = 2000
CHECK_ASSETS = ("TSLA", "ASML", "USX", "COIN")  # liquid, mid, thin, short history (protocol section 5)
EXTRA_LOG_COLUMNS = ("variant", "seed", "feature_set", "note")
KEY = ("setup", "variant", "asset", "H", "fold", "config_id", "stage", "seed")

# ---- run log (makes the pipeline resumable) -----------------------------------------------------------------


class RunLog:
    """Append-only CSV with one row per fit or skip; finished work is recognised by its KEY."""

    def __init__(self, path):
        self.path = Path(path)
        cols = list(LOG_COLUMNS) + list(EXTRA_LOG_COLUMNS)
        self.df = pd.read_csv(self.path, dtype={"fold": str}) if self.path.exists() else pd.DataFrame(columns=cols)
        self.keys = {self._key(r) for r in self.df.to_dict("records")}

    @staticmethod
    def _key(row):
        return tuple(str(row[k]) for k in KEY)

    def done(self, **key):
        return self._key(key) in self.keys

    def add(self, row):
        row = {c: row.get(c, np.nan) for c in list(LOG_COLUMNS) + list(EXTRA_LOG_COLUMNS)}
        pd.DataFrame([row]).to_csv(self.path, mode="a", header=not self.path.exists(), index=False)
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True) if len(self.df) else pd.DataFrame([row])
        self.keys.add(self._key(row))

    def rows(self, **match):
        df = self.df
        for k, v in match.items():
            df = df[df[k].astype(str) == str(v)]
        return df


# ---- shared helpers -----------------------------------------------------------------------------------------


def configs_by_id(n_configs):
    return {c["config_id"]: c for c in sample_configs()[:n_configs]}


def base_row(*, setup, variant, asset, H, fold, cfg, stage, seed, feature_set, note=""):
    return {"protocol_version": PROTOCOL_VERSION, "member": "C", "setup": setup, "asset": asset, "H": H,
            "fold": fold, "config_id": cfg["config_id"], "stage": stage, **{k: cfg[k] for k in TUNED_NAMES},
            "n_jobs": FIXED_PARAMS["n_jobs"], "machine": machine_name(), "xgboost_version": xgboost.__version__,
            "variant": variant, "seed": seed, "feature_set": feature_set, "note": note}


def run_search(df, train_mask, *, cfgs, run, setup, variant, asset, fold, mats=None):
    """Search fits for the given configurations on one training part. Skips fits already in the log."""
    todo = [c for c in cfgs if not run.log.done(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold,
                                                 config_id=c["config_id"], stage="search", seed=MODEL_SEED)]
    if not todo:
        return
    mats = mats or search_matrices(df, train_mask, run.H, run.features)
    for cfg in todo:
        _, row = search_fit(cfg, mats, setup=setup, fold=fold, H=run.H, asset=asset)
        row.update(variant=variant, seed=MODEL_SEED, feature_set=run.feature_set)
        run.log.add(row)
        print(f"  search | {setup}/{variant} | {asset} | fold {fold} | config {cfg['config_id']:>2} | "
              f"{row['best_iteration'] + 1:>4} trees | {row['train_seconds']:5.1f} s | "
              f"holdout RMSE {row['inner_rmse']:.4f}", flush=True)


def best_search(run, *, setup, variant, asset, fold, allowed_ids):
    """(config_id, best_iteration, inner_rmse) of the lowest holdout RMSE among logged search fits."""
    rows = run.log.rows(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold, stage="search")
    rows = rows[rows["config_id"].astype(int).isin(allowed_ids)]
    if rows.empty:
        return None
    best = rows.loc[rows["inner_rmse"].astype(float).idxmin()]
    return int(best["config_id"]), int(best["best_iteration"]), float(best["inner_rmse"])


def run_refit(df, train_mask, val_mask, *, cfg, best_iteration, run, setup, variant, asset, fold,
              seed=MODEL_SEED, stage="refit", save=True):
    """Refit on the whole training part, predict the validation rows, log, save predictions."""
    part = run.parts_dir / f"{setup}__{variant}__{asset}__fold{fold}__{stage}__seed{seed}.parquet"
    if run.log.done(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold, config_id=cfg["config_id"],
                    stage=stage, seed=seed) and (part.exists() or not save):
        return
    mats = refit_matrices(df, train_mask, val_mask, run.H, run.features)
    if mats.eval.X.empty:
        return
    model = XGBRegressor(**refit_params(cfg, best_iteration, seed=seed))
    start = time.perf_counter()
    model.fit(mats.train.X, mats.train.y)
    seconds = time.perf_counter() - start
    pred = model.predict(mats.eval.X)
    val_rmse = float(np.sqrt(np.mean((pred - mats.eval.y.to_numpy()) ** 2)))
    if save:
        rows = mats.eval.rows
        pd.DataFrame({"asset": rows["asset"].astype(str).to_numpy(), "timestamp": rows["timestamp"].to_numpy(),
                      "horizon": run.H, "fold": fold, "model": "xgb", "setup": setup, "variant": variant,
                      "y_pred": pred}).to_parquet(part, index=False)
    row = base_row(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold, cfg=cfg, stage=stage,
                   seed=seed, feature_set=run.feature_set)
    row.update(best_iteration=best_iteration, n_train_rows=len(mats.train.X), n_features=mats.train.X.shape[1],
               val_rmse=val_rmse, train_seconds=seconds)
    run.log.add(row)
    print(f"  {stage:5} | {setup}/{variant} | {asset} | fold {fold} | config {cfg['config_id']:>2} | "
          f"seed {seed} | {seconds:5.1f} s | validation RMSE {val_rmse:.4f}", flush=True)


def eligible(df, train_mask, H):
    """Why a stock cannot get its own model in this fold, or '' if it can."""
    days = df.loc[train_mask, "session_date"].nunique()
    rows = int((train_mask & df[f"target_valid_{H}"]).sum())
    if days < MIN_TRAIN_DAYS:
        return f"only {days} training days (< {MIN_TRAIN_DAYS})"
    if rows < MIN_TRAIN_ROWS:
        return f"only {rows} training rows with a valid target (< {MIN_TRAIN_ROWS})"
    return ""


def log_skip(run, *, setup, variant, asset, fold, reason):
    if not run.log.done(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold, config_id=-1,
                        stage="skip", seed=MODEL_SEED):
        row = base_row(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold,
                       cfg={"config_id": -1, **{k: np.nan for k in TUNED_NAMES}}, stage="skip",
                       seed=MODEL_SEED, feature_set=run.feature_set, note=reason)
        run.log.add(row)
        print(f"  skip   | {setup}/{variant} | {asset} | fold {fold} | {reason}", flush=True)


# ---- steps --------------------------------------------------------------------------------------------------


def step_pooled(df, run):
    cfgs = list(configs_by_id(run.n_configs).values())
    for fold, train, val in run.folds(df):
        print(f"pooled | fold {fold}", flush=True)
        run_search(df, train, cfgs=cfgs, run=run, setup="pooled", variant="main", asset="all", fold=fold)
        cid, best_it, _ = best_search(run, setup="pooled", variant="main", asset="all", fold=fold,
                                      allowed_ids=run.config_ids)
        run_refit(df, train, val, cfg=run.cfg(cid), best_iteration=best_it, run=run, setup="pooled",
                  variant="main", asset="all", fold=fold)


def pooled_winner(run, fold):
    found = best_search(run, setup="pooled", variant="main", asset="all", fold=fold, allowed_ids=run.config_ids)
    if found is None:
        raise RuntimeError(f"no pooled search for fold {fold}: run the 'pooled' step first")
    return found


def _per_asset(df, run, assets, variant):
    """Per-stock models. variant 'main' borrows the pooled winner; 'own_tuned' searches all configurations."""
    for fold, train, val in run.folds(df):
        cid_pooled, _, _ = pooled_winner(run, fold)
        for asset in assets:
            in_asset = df["asset"].astype(str) == asset
            reason = eligible(df, train & in_asset, run.H)
            if not reason and not (val & in_asset & df[f"target_valid_{run.H}"]).any():
                reason = "no validation rows"
            if reason:
                log_skip(run, setup="per_asset", variant=variant, asset=asset, fold=fold, reason=reason)
                continue
            sub = df[in_asset]
            tr, va = train[in_asset], val[in_asset]
            cfgs = [run.cfg(cid_pooled)] if variant == "main" else list(configs_by_id(run.n_configs).values())
            ids = [c["config_id"] for c in cfgs]
            run_search(sub, tr, cfgs=cfgs, run=run, setup="per_asset", variant=variant, asset=asset, fold=fold)
            cid, best_it, _ = best_search(run, setup="per_asset", variant=variant, asset=asset, fold=fold,
                                          allowed_ids=ids)
            run_refit(sub, tr, va, cfg=run.cfg(cid), best_iteration=best_it, run=run, setup="per_asset",
                      variant=variant, asset=asset, fold=fold)


def step_per_asset(df, run):
    print("per-asset models (borrowed pooled settings)", flush=True)
    _per_asset(df, run, sorted(df["asset"].astype(str).unique()), "main")


def step_check(df, run):
    print(f"four-stock check: own search for {', '.join(run.check_assets)}", flush=True)
    _per_asset(df, run, list(run.check_assets), "own_tuned")


def step_seeds(df, run):
    """Seed noise for the pooled winner (last fold) and for each check stock's borrowed-settings model."""
    folds = run.folds(df)
    fold, train, val = folds[-1]
    cid, best_it, _ = pooled_winner(run, fold)
    print(f"seed-noise check: pooled winner of fold {fold} (config {cid}) with seeds {SEED_CHECK_SEEDS}", flush=True)
    for seed in SEED_CHECK_SEEDS:
        run_refit(df, train, val, cfg=run.cfg(cid), best_iteration=best_it, run=run, setup="pooled",
                  variant="main", asset="all", fold=fold, seed=seed, stage="seed", save=False)

    refits = run.log.rows(setup="per_asset", variant="main", H=run.H, stage="refit")
    for asset in run.check_assets:
        done = refits[refits["asset"].astype(str) == asset]
        last = next(((f, tr, va) for f, tr, va in reversed(folds) if f in set(done["fold"].astype(str))), None)
        if last is None:
            print(f"  no per-asset model for {asset} yet: run the 'per_asset' step first", flush=True)
            continue
        f, tr, va = last
        row = done[done["fold"].astype(str) == f].iloc[0]
        in_asset = df["asset"].astype(str) == asset
        print(f"seed-noise check: {asset}, borrowed settings, fold {f}", flush=True)
        for seed in SEED_CHECK_SEEDS:
            run_refit(df[in_asset], tr[in_asset], va[in_asset], cfg=run.cfg(int(row["config_id"])),
                      best_iteration=int(row["best_iteration"]), run=run, setup="per_asset", variant="main",
                      asset=asset, fold=f, seed=seed, stage="seed", save=False)


def step_summary(df, run):
    log = run.log.df.copy()
    log["fold"] = log["fold"].astype(str)
    parts = sorted(run.parts_dir.glob("*__refit__*.parquet"))
    preds = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    lines = [f"# XGBoost run summary: {run.name}, H = {run.H}", "",
             f"Feature set `{run.feature_set}` ({len(run.features)} fold-independent columns + time-of-day), "
             f"{run.n_configs} configurations, folds {', '.join(run.fold_names)}, protocol {PROTOCOL_VERSION}.",
             "Stand-in folds and baseline: these numbers are for checking the pipeline, not results.", ""]

    # validation errors against the stand-in baseline, on the rows each model predicted
    if not preds.empty:
        truth = df[["asset", "timestamp", f"y_{run.H}", "baseline"]].copy()
        truth["asset"] = truth["asset"].astype(str)
        scored = preds.merge(truth, on=["asset", "timestamp"], how="left")
        scored = scored[scored["baseline"].notna()]
        err = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
        lines += ["## Validation error (rows where the stand-in baseline exists)", "",
                  "| Setup | Variant | Fold | Rows | RMSE | Baseline RMSE | R² vs baseline |", "|---|---|---|---|---|---|---|"]
        for (setup, variant, fold), g in scored.groupby(["setup", "variant", "fold"]):
            y = g[f"y_{run.H}"].to_numpy()
            r, b = err(g["y_pred"].to_numpy(), y), err(g["baseline"].to_numpy(), y)
            lines.append(f"| {setup} | {variant} | {fold} | {len(g):,} | {r:.4f} | {b:.4f} | {1 - r**2 / b**2:.3f} |")
        # pooled vs per-asset on rows both predicted (a first look at question 3)
        piv = scored[scored["variant"] == "main"].pivot_table(index=["asset", "timestamp", "fold"], columns="setup",
                                                              values="y_pred")
        if {"pooled", "per_asset"} <= set(piv.columns):
            common = piv.dropna().join(scored.drop_duplicates(["asset", "timestamp", "fold"]).set_index(
                ["asset", "timestamp", "fold"])[[f"y_{run.H}"]])
            y = common[f"y_{run.H}"].to_numpy()
            lines += ["", f"Pooled vs per-asset on the {len(common):,} rows both predicted: RMSE "
                      f"{err(common['pooled'].to_numpy(), y):.4f} (pooled) vs {err(common['per_asset'].to_numpy(), y):.4f} (per-asset)."]
        lines.append("")

    # chosen pooled configuration per fold
    lines += ["## Pooled winner per fold", "", "| Fold | Config | Trees | Holdout RMSE | " +
              " | ".join(TUNED_NAMES) + " |", "|---" * (4 + len(TUNED_NAMES)) + "|"]
    winners = {}
    for fold in run.fold_names:
        found = best_search(run, setup="pooled", variant="main", asset="all", fold=fold, allowed_ids=run.config_ids)
        if found:
            cid, it, rmse = found
            winners[fold] = cid
            c = run.cfg(cid)
            vals = " | ".join(str(c[k]) if k == "max_depth" else f"{c[k]:.4g}" for k in TUNED_NAMES)
            lines.append(f"| {fold} | {cid} | {it + 1} | {rmse:.4f} | {vals} |")
    lines.append("")

    # seed noise and the per-asset tuning decision (protocol section 5, v0.3 rule)
    seeds = log[log["stage"] == "seed"].copy()
    seeds["val_rmse"] = seeds["val_rmse"].astype(float)

    def noise_of(setup, asset):
        v = seeds[(seeds["setup"] == setup) & (seeds["asset"].astype(str) == asset)]["val_rmse"]
        return float(v.std(ddof=1)) if len(v) >= 2 else np.nan

    lines += ["## Seed noise", "", "| Model | Fold | RMSE per seed | Standard deviation |", "|---|---|---|---|"]
    for (setup, asset, fold), g in seeds.groupby(["setup", "asset", "fold"]):
        lines.append(f"| {setup} / {asset} | {fold} | {', '.join(f'{v:.4f}' for v in g['val_rmse'])} | "
                     f"{noise_of(setup, str(asset)):.5f} |")
    lines.append("")

    refits = log[(log["stage"] == "refit") & (log["setup"] == "per_asset")]
    rows, wins, missing_noise = [], 0, []
    for asset in run.check_assets:
        own = refits[(refits["asset"] == asset) & (refits["variant"] == "own_tuned")].set_index("fold")["val_rmse"]
        bor = refits[(refits["asset"] == asset) & (refits["variant"] == "main")].set_index("fold")["val_rmse"]
        common = own.index.intersection(bor.index)
        if not len(common):
            continue
        bor_mean, own_mean = bor[common].astype(float).mean(), own[common].astype(float).mean()
        gain, noise = float(bor_mean - own_mean), noise_of("per_asset", asset)
        if not np.isfinite(noise):
            missing_noise.append(asset)
        need = max(2 * noise, PER_ASSET_MIN_RELATIVE_GAIN * bor_mean) if np.isfinite(noise) else np.nan
        win = bool(np.isfinite(need) and gain > need)
        wins += win
        rows.append(f"| {asset} | {len(common)} | {bor_mean:.4f} | {own_mean:.4f} | {gain:+.4f} | {noise:.5f} | "
                    f"{need:.4f} | {'yes' if win else 'no'} |")
    if rows:
        verdict = ("tune every per-asset model separately" if wins >= PER_ASSET_MIN_WINS
                   else "keep the borrowed pooled settings")
        lines += ["## Four-stock check", "",
                  "Own tuning wins for a stock only if its gain beats both 2 × that stock's seed noise and "
                  f"{PER_ASSET_MIN_RELATIVE_GAIN:.0%} of the borrowed RMSE.", "",
                  "| Stock | Folds | Borrowed RMSE | Own-tuned RMSE | Gain | Seed noise | Gain needed | Wins |",
                  "|---|---|---|---|---|---|---|---|", *rows, "",
                  f"Own tuning wins for {wins} of {len(rows)} stocks, so: **{verdict}** "
                  f"(rule: at least {PER_ASSET_MIN_WINS} of 4)."
                  + (f" Seed noise not measured for {', '.join(missing_noise)}, so they cannot win yet."
                     if missing_noise else ""), ""]

    # skips, candidate defaults, training time
    skips = log[log["stage"] == "skip"]
    if len(skips):
        lines += ["## Skipped per-stock models", "", *[f"- {r.asset}, {r.variant}, fold {r.fold}: {r.note}"
                                                      for r in skips.itertuples()], ""]
    if run.H == 15 and "1" in winners:
        c = run.cfg(winners["1"])
        cand = {"source": f"pooled search, fold 1, H = 15, run {run.name}", "config_id": winners["1"],
                **{k: c[k] for k in TUNED_NAMES}}
        (run.out_dir / "candidate_defaults.json").write_text(json.dumps(cand, indent=2))
        lines += ["## Candidate default parameters (fold-1 winner)", "", "```json", json.dumps(cand, indent=2), "```",
                  "Publish by copying these values into DEFAULT_TUNED in member_c/xgb_protocol.py, only from the "
                  "final run with all feature groups.", ""]
    t = log[log["stage"].isin(["search", "refit"])].copy()
    t["train_seconds"] = t["train_seconds"].astype(float)
    cost = t.groupby(["setup", "variant", "stage"])["train_seconds"].agg(["count", "sum"])
    lines += ["## Training time", "", "| Setup | Variant | Stage | Fits | Total seconds |", "|---|---|---|---|---|",
              *[f"| {s} | {v} | {st} | {int(r['count'])} | {r['sum']:.0f} |" for (s, v, st), r in cost.iterrows()], ""]

    text = "\n".join(lines)
    (run.out_dir / "summary.md").write_text(text)
    print("\n" + text)

    if not preds.empty:
        paths = save_predictions(preds, run.out_dir / "preds")
        print("prediction files:", ", ".join(p.name for p in paths))
        if run.publish:
            published = save_predictions(preds, SHARED_PREDS_DIR)
            print("published to preds/:", ", ".join(p.name for p in published))


STEPS = {"pooled": step_pooled, "per_asset": step_per_asset, "check": step_check, "seeds": step_seeds,
         "summary": step_summary}

# ---- run configuration --------------------------------------------------------------------------------------


class Run:
    def __init__(self, args):
        self.H = args.H
        self.name = args.run_name
        self.feature_set = args.features
        self.features = FEATURE_SETS[args.features]
        self.n_configs = args.n_configs
        self.config_ids = list(range(args.n_configs))
        self._cfgs = configs_by_id(args.n_configs)
        self.fold_names = tuple(args.folds)
        self.check_assets = tuple(args.check_assets)
        self.publish = args.publish
        self.out_dir = RUNS_DIR / self.name / f"H{self.H}"
        self.parts_dir = self.out_dir / "parts"
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.log = RunLog(self.out_dir / "run_log.csv")

    def cfg(self, config_id):
        return self._cfgs[config_id]

    def folds(self, df):
        return [(f, tr, va) for f, tr, va in FOLD_SPLITTER(df["timestamp"]) if f in self.fold_names]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--H", type=int, default=15, choices=(5, 15, 30))
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma list from {list(STEPS)}")
    ap.add_argument("--features", default="activity", choices=list(FEATURE_SETS))
    ap.add_argument("--n-configs", type=int, default=N_CONFIGS)
    ap.add_argument("--folds", default=",".join(VALIDATION_FOLDS))
    ap.add_argument("--check-assets", default=",".join(CHECK_ASSETS))
    ap.add_argument("--run-name", default="dev")
    ap.add_argument("--publish", action="store_true", help="also write prediction files to the shared preds/ folder")
    ap.add_argument("--smoke", action="store_true", help="2 configs, folds 1 and 3, TSLA and COIN only")
    args = ap.parse_args(argv)
    args.folds = args.folds.split(",")
    args.check_assets = args.check_assets.split(",")
    if args.smoke:
        args.n_configs, args.folds, args.check_assets, args.run_name = 2, ["1", "3"], ["TSLA", "COIN"], "smoke"
    if args.smoke or args.n_configs != N_CONFIGS:
        if args.publish:
            raise SystemExit("--publish is only allowed for full runs with all 40 configurations")
    if "test" in args.folds:
        raise SystemExit("July is the final test: run it only after the team freezes every decision")

    run = Run(args)
    print(f"run {run.name} | H = {run.H} | {run.n_configs} configs | folds {run.fold_names} | output {run.out_dir}")
    df = add_features(load_base_table(), run.feature_set)
    df["baseline"] = baseline_log_rv(df, run.H)
    for step in args.steps.split(","):
        STEPS[step](df, run)


if __name__ == "__main__":
    main()
