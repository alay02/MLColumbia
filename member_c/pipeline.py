"""Member C's XGBoost model under the team plan ("One Model per Person", v1, 7 Dec 2026).

    uv run python -m member_c.pipeline --H 15                     # main result for one horizon
    uv run python -m member_c.pipeline --H 15 --publish           # ... and write the hand-in prediction file
    uv run python -m member_c.pipeline --smoke                    # tiny run to check that everything works

Main result (the plan's Part 1-2), per horizon: one pooled XGBoost on the shared 45 features, on rows where
the target and all 45 features are present and neither the next nor the previous H minutes are flat. For each
of folds 1-4 (Ben's member_d/folds.py): search the 40 shared configurations on the inner holdout (last 20% of
training days), pick the lowest holdout RMSE, refit on all training days, predict the validation month.

Steps:
  pooled     the main result (above)
  summary    self-check table, hyperparameter table, feature importance, row counts, training time,
             prediction files
  Optional extras, reported under their own variant names (not part of the main result):
  per_asset  one model per stock with the fold's pooled settings, tree count by early stopping per stock
  check      full search per stock for TSLA, ASML, USX, COIN ("own_tuned"), compared with borrowed settings
  seeds      seed noise of the pooled winner and of the check stocks' models (seeds 42, 43, 44)

Other extras: --features shared45_tod (adds the time-of-day z-scores), --rows all (keeps rows with missing
features, which XGBoost handles natively). Every combination writes to its own folder.

The run is resumable: every fit is appended to run_log.csv as it finishes and every refit saves its
predictions, so rerunning the same command skips finished work. A run folder records a fingerprint of its
inputs (data, features, protocol, XGBoost version); if they change, the folder is refused instead of reusing
stale fits. Outputs go to member_c/results/runs/<run-name>/<label>/H<H>/ (git-ignored).

--publish writes only the main result, C_xgb_pooled_main_H<H>.parquet, to member_c/preds/. It is refused for
smoke runs, reduced budgets, fold subsets and extras, and when any of folds 1-4 lacks its full search or its
refit with the chosen configuration. July (the test fold) is refused until the team freezes every model.

The shared table, the zero-volatility rule, the baseline, the metrics and the prediction writer are Haocheng's
(member_b.feature_table, member_b.metrics, member_b.pred_io; see member_c/shared_setup.py).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

from member_b.pred_io import save_predictions
from member_c.base_table import NOT_FEATURE_COLUMNS
from member_c.features_activity import ACTIVITY_FEATURES
from member_c.shared_setup import (SHARED_FEATURES, baseline_log_rv, load_feature_table, regression_metrics,
                                   row_counts, usable_mask)
from member_c.xgb_protocol import (DEFAULT_TUNED, EARLY_STOPPING_ROUNDS, FIXED_PARAMS, INNER_HOLDOUT_FRACTION,
                                   INNER_HOLDOUT_MIN_DAYS, LOG_COLUMNS, MAX_TREES, MODEL_SEED, N_CONFIGS,
                                   PER_ASSET_MIN_RELATIVE_GAIN, PER_ASSET_MIN_WINS, PROTOCOL_VERSION, SEARCH_SEED,
                                   SEARCH_SPACE, SEED_CHECK_SEEDS, TUNED_NAMES, refit_params, sample_configs)
from member_c.xgb_runner import machine_name, refit_matrices, search_fit, search_matrices
from member_d.folds import MIN_TRAIN_DAYS, MIN_TRAIN_ROWS, VALIDATION_FOLDS
from member_d.folds import folds as team_folds

MEMBER_C_DIR = Path(__file__).resolve().parent
RUNS_DIR = MEMBER_C_DIR / "results" / "runs"
PUBLISH_DIR = MEMBER_C_DIR / "preds"  # the plan: code and prediction files go in your own folder

# feature set name -> (fold-independent columns, add the time-of-day z-scores fitted per fold)
FEATURE_SETS = {
    "shared45": (SHARED_FEATURES, False),      # the team's main feature table
    "shared45_tod": (SHARED_FEATURES, True),   # extra: + time-of-day z-scores of activity
    "activity": (ACTIVITY_FEATURES, True),     # extra: activity features only (the pre-plan development set)
}
ROW_RULES = ("complete", "all")
MAIN = ("shared45", "complete")

CHECK_ASSETS = ("TSLA", "ASML", "USX", "COIN")  # liquid, mid, thin, short history (protocol section 5)
DEFAULT_STEPS = ("pooled", "summary")
EXTRA_LOG_COLUMNS = ("variant", "seed", "feature_set", "note")
KEY = ("setup", "variant", "asset", "H", "fold", "config_id", "stage", "seed")
IMPORTANCE_TYPES = ("total_gain", "gain", "weight")  # weight = number of splits on the feature


def check_features(df, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"feature columns not in the table: {missing[:5]}")
    leaked = set(columns) & set(NOT_FEATURE_COLUMNS)
    if leaked:
        raise ValueError(f"target or metadata columns used as features: {sorted(leaked)}")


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

    def latest(self, **match):
        """The most recently logged row matching, or None."""
        rows = self.rows(**match)
        return None if rows.empty else rows.iloc[-1]


def current_rows(log):
    """The run log without superseded rows.

    A refit (or seed refit, or skip) is replaced when it is redone, for example with a different configuration
    after more search fits were added, so only the last row per model counts. Search fits are all kept.
    """
    if log.empty:
        return log
    cfg = log["config_id"].astype(str).where(log["stage"] == "search", "")
    key = log[["setup", "variant", "asset", "H", "fold", "stage", "seed"]].astype(str).assign(_cfg=cfg)
    return log[~key.duplicated(keep="last")]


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
    mats = mats or search_matrices(df, train_mask, run.H, run.features, use_tod=run.use_tod)
    for cfg in todo:
        _, row = search_fit(cfg, mats, setup=setup, fold=fold, H=run.H, asset=asset)
        row.update(variant=variant, seed=MODEL_SEED, feature_set=run.label)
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


def save_importance(model, columns, path):
    """Feature importance of a fitted model, one row per feature (0 for features never split on)."""
    booster = model.get_booster()
    imp = pd.DataFrame({"feature": list(columns)})
    for kind in IMPORTANCE_TYPES:
        score = booster.get_score(importance_type=kind)
        imp[kind] = imp["feature"].map(score).fillna(0.0).astype(float)
    imp.to_csv(path, index=False)


def run_refit(df, train_mask, val_mask, *, cfg, best_iteration, run, setup, variant, asset, fold,
              seed=MODEL_SEED, stage="refit", save=True):
    """Refit on the whole training part, predict the validation rows, log, save predictions and importance."""
    stem = f"{setup}__{variant}__{asset}__fold{fold}__{stage}__seed{seed}"
    part = run.parts_dir / f"{stem}.parquet"
    last = run.log.latest(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold, stage=stage, seed=seed)
    if (last is not None and int(last["config_id"]) == cfg["config_id"]
            and int(last["best_iteration"]) == int(best_iteration) and (part.exists() or not save)):
        return
    mats = refit_matrices(df, train_mask, val_mask, run.H, run.features, use_tod=run.use_tod)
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
        save_importance(model, mats.train.X.columns, run.parts_dir / f"{stem}__importance.csv")
    row = base_row(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold, cfg=cfg, stage=stage,
                   seed=seed, feature_set=run.label)
    row.update(best_iteration=best_iteration, n_train_rows=len(mats.train.X), n_features=mats.train.X.shape[1],
               val_rmse=val_rmse, train_seconds=seconds)
    run.log.add(row)
    print(f"  {stage:5} | {setup}/{variant} | {asset} | fold {fold} | config {cfg['config_id']:>2} | "
          f"seed {seed} | {seconds:5.1f} s | validation RMSE {val_rmse:.4f}", flush=True)


def eligible(df, train_mask):
    """Why a stock cannot get its own model in this fold, or '' if it can (same rule as member_d.folds)."""
    days = df.loc[train_mask, "session_date"].nunique()
    rows = int(np.asarray(train_mask).sum())
    if days < MIN_TRAIN_DAYS:
        return f"only {days} training days (< {MIN_TRAIN_DAYS})"
    if rows < MIN_TRAIN_ROWS:
        return f"only {rows} usable training rows (< {MIN_TRAIN_ROWS})"
    return ""


def log_skip(run, *, setup, variant, asset, fold, reason):
    if not run.log.done(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold, config_id=-1,
                        stage="skip", seed=MODEL_SEED):
        row = base_row(setup=setup, variant=variant, asset=asset, H=run.H, fold=fold,
                       cfg={"config_id": -1, **{k: np.nan for k in TUNED_NAMES}}, stage="skip",
                       seed=MODEL_SEED, feature_set=run.label, note=reason)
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
            in_asset = (df["asset"].astype(str) == asset).to_numpy()
            reason = eligible(df, train & in_asset)
            if not reason and not (val & in_asset).any():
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

    refits = current_rows(run.log.rows(setup="per_asset", variant="main", H=run.H, stage="refit"))
    for asset in run.check_assets:
        done = refits[refits["asset"].astype(str) == asset]
        last = next(((f, tr, va) for f, tr, va in reversed(folds) if f in set(done["fold"].astype(str))), None)
        if last is None:
            print(f"  no per-asset model for {asset} yet: run the 'per_asset' step first", flush=True)
            continue
        f, tr, va = last
        row = done[done["fold"].astype(str) == f].iloc[0]
        in_asset = (df["asset"].astype(str) == asset).to_numpy()
        print(f"seed-noise check: {asset}, borrowed settings, fold {f}", flush=True)
        for seed in SEED_CHECK_SEEDS:
            run_refit(df[in_asset], tr[in_asset], va[in_asset], cfg=run.cfg(int(row["config_id"])),
                      best_iteration=int(row["best_iteration"]), run=run, setup="per_asset", variant="main",
                      asset=asset, fold=f, seed=seed, stage="seed", save=False)


# ---- summary ------------------------------------------------------------------------------------------------


def _md_table(df, floats="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        cells = [f"{v:,}" if isinstance(v, (int, np.integer)) else floats.format(v) if isinstance(v, float) else str(v)
                 for v in r]
        out.append("| " + " | ".join(cells) + " |")
    return out


def self_check_table(scored, H):
    """The plan's self-check: five metrics per fold and over folds 1-4 together, model next to baseline."""
    rows = []
    for (setup, variant), g in scored.groupby(["setup", "file_variant"], sort=True):
        present = sorted(g["fold"].astype(str).unique())
        together = "1-4" if tuple(present) == VALIDATION_FOLDS else "+".join(present)
        for fold, part in [*sorted(g.groupby("fold")), (together, g)]:
            rows.append({"horizon": H, "setup": setup, "variant": variant, "fold": fold,
                         **regression_metrics(part[f"y_{H}"], part["y_pred"], part["baseline"])})
    return pd.DataFrame(rows)


def hyperparameter_tables(run):
    """(every configuration tried with its holdout RMSE per fold, the chosen one per fold)."""
    search = run.log.rows(setup="pooled", variant="main", H=run.H, stage="search").copy()
    search = search[search["config_id"].astype(int).isin(run.config_ids)]
    search["config_id"] = search["config_id"].astype(int)
    search["inner_rmse"] = search["inner_rmse"].astype(float)
    search["trees"] = search["best_iteration"].astype(int) + 1
    chosen = search.loc[search.groupby("fold")["inner_rmse"].idxmin()]
    search["chosen"] = search.index.isin(chosen.index)
    cols = ["fold", "config_id", *TUNED_NAMES, "trees", "inner_rmse", "train_seconds", "chosen"]
    tried = search[cols].sort_values(["fold", "config_id"]).reset_index(drop=True)
    chosen = tried[tried["chosen"]].drop(columns="chosen").reset_index(drop=True)
    chosen.insert(0, "horizon", run.H)
    return tried, chosen


def importance_table(run):
    """Mean share of total gain per feature across the pooled main refits (one per fold)."""
    files = sorted(run.parts_dir.glob("pooled__main__all__fold*__refit__seed*__importance.csv"))
    if not files:
        return pd.DataFrame()
    parts = []
    for p in files:
        imp = pd.read_csv(p)
        imp["gain_share"] = imp["total_gain"] / imp["total_gain"].sum()
        imp["fold"] = p.name.split("__fold")[1].split("__")[0]
        parts.append(imp)
    imp = pd.concat(parts)
    table = imp.groupby("feature").agg(gain_share=("gain_share", "mean"), gain_share_min=("gain_share", "min"),
                                       gain_share_max=("gain_share", "max"), splits=("weight", "mean"))
    table["group"] = np.where(table.index.isin(ACTIVITY_FEATURES), "activity (Alay)",
                              np.where(table.index.str.startswith("tod_z_"), "time of day (Alay, extra)",
                                       "price/volatility (Haocheng)"))
    return table.sort_values("gain_share", ascending=False).reset_index()


def step_summary(df, run):
    log = current_rows(run.log.df).copy()
    log["fold"] = log["fold"].astype(str)
    parts = sorted(run.parts_dir.glob("*__refit__*.parquet"))
    preds = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    if not preds.empty:
        preds["variant"] = [run.file_variant(v, s) for v, s in zip(preds["variant"], preds["setup"])]
    counts = row_counts(df, run.H, run.features)
    lines = [f"# XGBoost run summary: {run.name} / {run.label}, H = {run.H}", "",
             f"Features `{run.feature_set}` ({len(run.features)} columns"
             f"{' + time-of-day z-scores' if run.use_tod else ''}), rows `{run.rows}`, {run.n_configs} configurations, "
             f"folds {', '.join(run.fold_names)}, protocol {PROTOCOL_VERSION}.",
             "Folds: member_d/folds.py. Feature table, zero-volatility rule, baseline, metrics and prediction files: "
             "member_b (Haocheng). The report's numbers come from his comparison (plan Part 4).", "",
             "## Rows (whole table)", "",
             f"Valid targets {counts['valid_targets']:,}; with all {len(run.features)} features present "
             f"{counts['with_all_features']:,}; after the zero-volatility rule {counts['after_zero_volatility_rule']:,}."
             + ("" if run.rows == "complete" else " This run keeps rows with missing features (rows rule `all`)."), ""]
    out = {}

    if not preds.empty:
        truth = df[["asset", "timestamp", f"y_{run.H}", "baseline"]].copy()
        truth["asset"] = truth["asset"].astype(str)
        scored = preds.rename(columns={"variant": "file_variant"}).merge(truth, on=["asset", "timestamp"], how="left")
        no_base = int(scored["baseline"].isna().sum())
        scored = scored[scored["baseline"].notna()]
        check = self_check_table(scored, run.H)
        out["self_check"] = check
        show = check[["setup", "variant", "fold", "rows", "rmse", "baseline_rmse", "mae", "baseline_mae",
                      "r2_vs_baseline", "qlike", "baseline_qlike", "rank_corr", "baseline_rank_corr"]]
        lines += ["## Self-check (validation months; model next to the baseline on the same rows)", "",
                  *_md_table(show), ""]
        if no_base:
            lines += [f"{no_base:,} predicted rows have no baseline (past window incomplete) and are not scored here.", ""]
        pair = scored["file_variant"].isin([run.file_variant("main", "pooled"), run.file_variant("main", "per_asset")])
        piv = scored[pair & scored["setup"].isin(["pooled", "per_asset"])].pivot_table(
            index=["asset", "timestamp", "fold"], columns="setup", values="y_pred")
        if {"pooled", "per_asset"} <= set(piv.columns):
            common = piv.dropna().join(scored.drop_duplicates(["asset", "timestamp", "fold"]).set_index(
                ["asset", "timestamp", "fold"])[[f"y_{run.H}"]])
            y = common[f"y_{run.H}"].to_numpy()
            err = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
            lines += [f"Extra: pooled vs per-asset (borrowed settings) on the {len(common):,} rows both predicted: "
                      f"RMSE {err(common['pooled'].to_numpy()):.4f} (pooled) vs "
                      f"{err(common['per_asset'].to_numpy()):.4f} (per-asset).", ""]

    tried, chosen = hyperparameter_tables(run)
    if not chosen.empty:
        out["hyperparameters_tried"], out["hyperparameters_chosen"] = tried, chosen
        lines += ["## Hyperparameters chosen per fold (lowest inner-holdout RMSE)", "",
                  *_md_table(chosen.drop(columns=["horizon"]), floats="{:.4g}"), "",
                  f"All {len(tried)} search fits are in hyperparameters_tried.csv.", ""]

    imp = importance_table(run)
    if not imp.empty:
        out["feature_importance"] = imp
        groups = imp.groupby("group")["gain_share"].sum().sort_values(ascending=False)
        lines += ["## Feature importance (pooled model, share of total gain, mean over folds)", "",
                  "By group: " + "; ".join(f"{g} {s:.1%}" for g, s in groups.items()) + ".", "",
                  *_md_table(imp.head(15)[["feature", "group", "gain_share", "gain_share_min", "gain_share_max",
                                           "splits"]], floats="{:.3f}"), ""]

    seeds = log[log["stage"] == "seed"].copy()
    seeds["val_rmse"] = seeds["val_rmse"].astype(float)

    def noise_of(setup, asset):
        v = seeds[(seeds["setup"] == setup) & (seeds["asset"].astype(str) == asset)]["val_rmse"]
        return float(v.std(ddof=1)) if len(v) >= 2 else np.nan

    if len(seeds):
        lines += ["## Extra: seed noise", "", "| Model | Fold | RMSE per seed | Standard deviation |", "|---|---|---|---|"]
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
        lines += ["## Extra: four-stock check", "",
                  "Own tuning wins for a stock only if its gain beats both 2 × that stock's seed noise and "
                  f"{PER_ASSET_MIN_RELATIVE_GAIN:.0%} of the borrowed RMSE.", "",
                  "| Stock | Folds | Borrowed RMSE | Own-tuned RMSE | Gain | Seed noise | Gain needed | Wins |",
                  "|---|---|---|---|---|---|---|---|", *rows, "",
                  f"Own tuning wins for {wins} of {len(rows)} stocks, so: **{verdict}** "
                  f"(rule: at least {PER_ASSET_MIN_WINS} of 4)."
                  + (f" Seed noise not measured for {', '.join(missing_noise)}, so they cannot win yet."
                     if missing_noise else ""), ""]

    skips = log[log["stage"] == "skip"]
    if len(skips):
        lines += ["## Extra: skipped per-stock models", "",
                  *[f"- {r.asset}, {r.variant}, fold {r.fold}: {r.note}" for r in skips.itertuples()], ""]

    t = log[log["stage"].isin(["search", "refit", "seed"])].copy()
    t["train_seconds"] = t["train_seconds"].astype(float)
    cost = t.groupby(["setup", "variant", "stage"])["train_seconds"].agg(["count", "sum"])
    main_secs = t[(t["setup"] == "pooled") & (t["stage"].isin(["search", "refit"]))]["train_seconds"].sum()
    lines += ["## Training time", "",
              f"Main result (pooled search + refits): {main_secs / 60:.1f} min of model fitting on {machine_name()}.", "",
              "| Setup | Variant | Stage | Fits | Total seconds |", "|---|---|---|---|---|",
              *[f"| {s} | {v} | {st} | {int(r['count'])} | {r['sum']:.0f} |" for (s, v, st), r in cost.iterrows()], ""]

    for name, table in out.items():
        table.to_csv(run.out_dir / f"{name}.csv", index=False)
    text = "\n".join(lines)
    (run.out_dir / "summary.md").write_text(text)
    print("\n" + text)

    if not preds.empty:
        for stale in (run.out_dir / "preds").glob("C_xgb_*"):  # rewritten from the parts every time
            stale.unlink()
        out = save_predictions(preds, run.out_dir / "preds", member="C")
        print("prediction files:", ", ".join(p.name for p in sorted(out.glob("C_xgb_*"))))
    if run.publish:
        main_preds = preds[(preds["setup"] == "pooled") & (preds["variant"] == "main")] if not preds.empty else preds
        problems = publish_problems(run, main_preds, tried, log)
        if problems:
            raise SystemExit("not published to member_c/preds/:\n  " + "\n  ".join(problems))
        for stale in PUBLISH_DIR.glob(f"C_xgb_pooled_main_H{run.H}.*"):  # only the file this run replaces
            stale.unlink()
        published = save_predictions(main_preds, PUBLISH_DIR, member="C")
        print(f"published to {PUBLISH_DIR.relative_to(MEMBER_C_DIR.parent)}/:",
              ", ".join(p.name for p in sorted(published.glob(f"C_xgb_pooled_main_H{run.H}.*"))))


def publish_problems(run, main_preds, tried, log):
    """Why the main result is not complete enough to hand in ([] if it is).

    Every validation fold needs all N_CONFIGS search fits, a refit with the configuration and tree count the
    search chose, and that refit's predictions.
    """
    problems = []
    if run.label != "main":
        problems.append(f"only the main result is published, not the extra '{run.label}'")
    pred_folds = set(main_preds["fold"].astype(str)) if len(main_preds) else set()
    refits = log[(log["setup"] == "pooled") & (log["variant"] == "main") & (log["stage"] == "refit")]
    for fold in VALIDATION_FOLDS:
        fits = tried[tried["fold"].astype(str) == fold]
        if fits["config_id"].nunique() < N_CONFIGS:
            problems.append(f"fold {fold}: {fits['config_id'].nunique()} of {N_CONFIGS} search fits")
            continue
        best = fits.loc[fits["inner_rmse"].idxmin()]
        refit = refits[refits["fold"] == fold]
        if refit.empty or int(refit.iloc[-1]["config_id"]) != int(best["config_id"]) or \
                int(refit.iloc[-1]["best_iteration"]) != int(best["trees"]) - 1:
            problems.append(f"fold {fold}: no refit with the chosen configuration {int(best['config_id'])}")
        elif fold not in pred_folds:
            problems.append(f"fold {fold}: refit predictions missing")
    return problems


STEPS = {"pooled": step_pooled, "summary": step_summary, "per_asset": step_per_asset, "check": step_check,
         "seeds": step_seeds}

# ---- run configuration --------------------------------------------------------------------------------------


class Run:
    def __init__(self, args):
        self.H = args.H
        self.name = args.run_name
        self.feature_set, self.rows = args.features, args.rows
        self.features, self.use_tod = FEATURE_SETS[args.features]
        self.label = "main" if (self.feature_set, self.rows) == MAIN else f"{self.feature_set}_{self.rows}"
        self.n_configs = args.n_configs
        self.config_ids = list(range(args.n_configs))
        self._cfgs = configs_by_id(args.n_configs)
        self.fold_names = tuple(args.folds)
        self.check_assets = tuple(args.check_assets)
        self.publish = args.publish
        self.out_dir = RUNS_DIR / self.name / self.label / f"H{self.H}"
        self.parts_dir = self.out_dir / "parts"
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.log = RunLog(self.out_dir / "run_log.csv")
        self.usable = None  # set once the features exist

    def cfg(self, config_id):
        return self._cfgs[config_id]

    def fingerprint(self, df):
        """What the fits in this folder depend on. Threads (n_jobs) and the machine are left out."""
        cols = ["asset", "timestamp", *self.features, f"y_{self.H}"]
        data = pd.util.hash_pandas_object(df.loc[self.usable, cols], index=False).to_numpy()
        fp = {"protocol_version": PROTOCOL_VERSION, "xgboost_version": xgboost.__version__,
              "fixed_params": {k: v for k, v in FIXED_PARAMS.items() if k != "n_jobs"},
              "search": {"seed": SEARCH_SEED, "space": SEARCH_SPACE, "default": DEFAULT_TUNED,
                         "max_trees": MAX_TREES, "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
                         "holdout": [INNER_HOLDOUT_FRACTION, INNER_HOLDOUT_MIN_DAYS]},
              "H": self.H, "features": list(self.features), "use_tod": self.use_tod, "rows_rule": self.rows,
              "usable_rows": int(self.usable.sum()), "data_hash": f"{int(data.sum(dtype=np.uint64)):016x}"}
        return json.loads(json.dumps(fp, sort_keys=True))

    def check_fingerprint(self, df):
        """Refuse to reuse this folder's fits if they were made from different inputs."""
        path = self.out_dir / "fingerprint.json"
        current = self.fingerprint(df)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved != current:
                changed = sorted(k for k in current.keys() | saved.keys() if saved.get(k) != current.get(k))
                raise SystemExit(f"{self.out_dir} holds fits made from different inputs (changed: "
                                 f"{', '.join(changed)}). Use a new --run-name, or delete that folder to start over.")
        elif len(self.log.df):
            raise SystemExit(f"{self.out_dir} holds fits but no fingerprint.json, so they cannot be checked. "
                             "Use a new --run-name, or delete that folder to start over.")
        else:
            path.write_text(json.dumps(current, indent=2, sort_keys=True))

    def file_variant(self, internal, setup="pooled"):
        """Variant name in the prediction files: 'main' only for the plan's main result (pooled, shared45,
        complete rows). Per-stock models with the pooled settings are 'borrowed'; own-tuned ones 'own_tuned'."""
        if setup == "per_asset" and internal == "main":
            internal = "borrowed"
        if internal == "main":
            return self.label
        return internal if self.label == "main" else f"{self.label}_{internal}"

    def folds(self, df):
        """Ben's folds, restricted to the rows this run may train on and be scored on."""
        return [(f, tr & self.usable, va & self.usable) for f, tr, va in team_folds(df["timestamp"])
                if f in self.fold_names]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--H", type=int, default=15, choices=(5, 15, 30))
    ap.add_argument("--steps", default=",".join(DEFAULT_STEPS), help=f"comma list from {list(STEPS)}")
    ap.add_argument("--features", default=MAIN[0], choices=list(FEATURE_SETS))
    ap.add_argument("--rows", default=MAIN[1], choices=ROW_RULES)
    ap.add_argument("--n-configs", type=int, help=f"default {N_CONFIGS} (2 with --smoke)")
    ap.add_argument("--folds", help="comma list, default 1,2,3,4 (1,3 with --smoke)")
    ap.add_argument("--check-assets", help=f"default {','.join(CHECK_ASSETS)} (TSLA,COIN with --smoke)")
    ap.add_argument("--run-name", help="default dev (smoke with --smoke)")
    ap.add_argument("--publish", action="store_true", help="also write the main prediction file to member_c/preds/")
    ap.add_argument("--smoke", action="store_true", help="defaults to 2 configs, folds 1 and 3, TSLA and COIN")
    args = ap.parse_args(argv)
    smoke = {"n_configs": 2, "folds": "1,3", "check_assets": "TSLA,COIN", "run_name": "smoke"}
    full = {"n_configs": N_CONFIGS, "folds": ",".join(VALIDATION_FOLDS), "check_assets": ",".join(CHECK_ASSETS),
            "run_name": "dev"}
    for name, default in (smoke if args.smoke else full).items():  # explicit options always win
        if getattr(args, name) is None:
            setattr(args, name, default)
    args.folds = args.folds.split(",")
    args.check_assets = args.check_assets.split(",")
    if not 1 <= args.n_configs <= N_CONFIGS:
        raise SystemExit(f"--n-configs must be between 1 and {N_CONFIGS} (the protocol has {N_CONFIGS} configurations)")
    if args.publish and (args.smoke or args.n_configs != N_CONFIGS or tuple(args.folds) != VALIDATION_FOLDS):
        raise SystemExit(f"--publish is only allowed for full runs: all {N_CONFIGS} configurations and folds 1-4")
    if args.publish and (args.features, args.rows) != MAIN:
        raise SystemExit("--publish is only for the main result (--features shared45 --rows complete); "
                         "extras stay in their run folder")
    if "test" in args.folds:
        raise SystemExit("July is the final test: run it only after the team freezes every model")

    start = time.perf_counter()
    run = Run(args)
    print(f"run {run.name}/{run.label} | H = {run.H} | {run.n_configs} configs | folds {run.fold_names} | "
          f"output {run.out_dir}", flush=True)
    df = load_feature_table()  # y_H is NaN on rows the plan excludes (invalid target, zero volatility)
    check_features(df, run.features)
    df["baseline"] = baseline_log_rv(df, run.H)  # log realized volatility of the past H minutes
    run.usable = usable_mask(df, run.H, run.features, complete=run.rows == "complete")
    run.check_fingerprint(df)
    for step in args.steps.split(","):
        STEPS[step](df, run)
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min (this command, including finished work skipped)")


if __name__ == "__main__":
    main()
