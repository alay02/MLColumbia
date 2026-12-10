"""Validation only: pooled RF, shared 45 features, H=5/15/30, March–June.

Run from the repository root. There is deliberately no July/test option.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

from member_b.base_table import BASE_TABLE
from member_b.feature_table import FEATURES, PRICE_VOL_FEATURES, load_feature_table
from member_b.hand_in import self_check, to_markdown
from member_b.pred_io import load_predictions, save_predictions, validate_predictions
from member_d.folds import check_folds, folds, inner_holdout_days

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "member_a"
EXPECTED_ROWS = {5: 443235, 15: 430437, 30: 409684}
SEED = 42
TREES = 300
GRID = [dict(min_samples_leaf=leaf, max_features=0.33, max_depth=12)
        for leaf in (10, 50, 100)]
SOURCE_PATHS = ["member_a/run_random_forest.py", "member_b/feature_table.py",
                "member_b/base_table.py", "member_b/features_price_vol.py",
                "member_c/base_table.py", "member_c/features_activity.py",
                "member_d/folds.py", "member_b/pred_io.py", "member_b/metrics.py",
                "member_b/hand_in.py", "pyproject.toml", "uv.lock"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def validation_table(table):
    """Exclude July and all later dates before any fitting, prediction or scoring."""
    if len(FEATURES) != 45 or len(set(FEATURES)) != 45:
        raise ValueError("Expected the team's exact 45-feature list")
    if str(table.timestamp.dt.tz) != "America/New_York":
        raise ValueError("Expected America/New_York timestamps")
    table = table.loc[table.timestamp.lt(pd.Timestamp("2021-07-01", tz="America/New_York"))].copy()
    if table.timestamp.lt(pd.Timestamp("2021-01-01", tz="America/New_York")).any():
        raise ValueError("Unexpected pre-2021 rows")
    if table.duplicated(["asset", "timestamp"]).any():
        raise ValueError("Duplicate source keys")
    return table


def horizon_rows(table, horizon):
    return table.dropna(subset=FEATURES + [f"y_{horizon}"]).reset_index(drop=True)


def preflight(table):
    """Check every horizon before training; never adjust rows to meet a count."""
    summaries = []
    for h, expected in EXPECTED_ROWS.items():
        rows = horizon_rows(table, h)
        checks = check_folds(rows.timestamp, horizon=h, include_test=False)
        count = int(checks.val_rows.sum())
        if count != expected:
            raise ValueError(f"H{h}: {count:,} validation rows, expected {expected:,}. "
                             "STOP: investigate source data/shared feature eligibility; do not adjust rows.")
        keys = pd.concat([rows.loc[val, ["asset", "timestamp"]].assign(fold=fold)
                          for fold, _, val in folds(rows.timestamp, include_test=False)], ignore_index=True)
        reference = pd.read_parquet(ROOT / "member_b" / "preds" / f"B_ridge_pooled_main_H{h}.parquet")
        reference["fold"] = reference["fold"].astype(str)
        columns = ["asset", "timestamp", "fold"]
        pd.testing.assert_frame_equal(
            keys.sort_values(columns).reset_index(drop=True),
            reference[columns].sort_values(columns).reset_index(drop=True), check_dtype=False)
        checks.insert(0, "horizon", h)
        summaries.append(checks)
    return pd.concat(summaries, ignore_index=True)


def inner_masks(rows, train, horizon):
    days = rows.timestamp.dt.normalize()
    fit_days, hold_days = inner_holdout_days(days.loc[train].to_numpy())
    fit = train & days.isin(fit_days).to_numpy()
    hold = train & days.isin(hold_days).to_numpy()
    assert not (fit & hold).any() and np.array_equal(fit | hold, train)
    assert rows.timestamp[fit].max() + pd.Timedelta(minutes=horizon) < rows.timestamp[hold].min()
    return fit, hold


def estimator(config, jobs):
    return RandomForestRegressor(n_estimators=TREES, bootstrap=True, max_samples=None,
                                 random_state=SEED, n_jobs=jobs, **config)


def verify_predictions(table, pred_dir):
    predictions = load_predictions(pred_dir)
    if not np.isfinite(predictions.y_pred).all():
        raise ValueError("Non-finite predictions")
    assert set(predictions.horizon) == set(EXPECTED_ROWS)
    assert set(predictions.fold) == {"1", "2", "3", "4"}
    assert predictions.timestamp.dt.month.between(3, 6).all()
    assert set(predictions.model) == {"rf"}
    assert set(predictions.setup) == {"pooled"}
    assert set(predictions.variant) == {"main"}
    checks = []
    for h, expected in EXPECTED_ROWS.items():
        part = predictions.loc[predictions.horizon.eq(h)]
        assert len(part) == expected, (h, len(part), expected)
        rows = horizon_rows(table, h)
        keys = pd.concat([rows.loc[val, ["asset", "timestamp"]].assign(fold=fold)
                          for fold, _, val in folds(rows.timestamp, include_test=False)], ignore_index=True)
        cols = ["asset", "timestamp", "fold"]
        pd.testing.assert_frame_equal(part[cols].sort_values(cols).reset_index(drop=True),
                                      keys.sort_values(cols).reset_index(drop=True), check_dtype=False)
        checks.append(self_check(part, table, h))
    return pd.concat(checks, ignore_index=True)


def hand_in(checks, chosen, importance, manifest):
    summary = checks.loc[checks.fold.eq("all"),
                         ["horizon", "rows", "rmse", "baseline_rmse", "r2_vs_baseline"]]
    group = importance.groupby(["horizon", "fold", "group"], as_index=False).importance.sum()
    mean_group = group.groupby(["horizon", "group"], as_index=False).importance.mean()
    group.to_csv(HERE / "results/feature_group_importance_by_fold.csv", index=False)
    mean_group.to_csv(HERE / "results/feature_group_importance.csv", index=False)
    text = f"""# Member A hand-in: pooled Random Forest, shared 45 features

## Protocol and reproducibility

Run from the repository root with the unchanged team environment:

```sh
uv sync --locked
uv run python -m member_a.run_random_forest --data data/trade_data.csv.gz --jobs 8
uv run python -m member_a.run_random_forest --data data/trade_data.csv.gz --verify-only
```

Imports the root `member_b.feature_table` loader and exact `FEATURES` list (19 price/volatility + 26 trading-activity columns), `member_d.folds`, and `member_b.pred_io`. Targets and zero-volatility eligibility come from the shared loader unchanged. No imputation, row subsampling, stock identifiers, per-asset normalization, or feature scaling. RF does not require scaling.

H=5/15/30, pooled across all assets, expanding training windows, validation March/April/May/June 2021. Parameters are selected only on the last 20% of training days (minimum 5 days) using the shared inner splitter and minimum inner RMSE; each selected model is refitted on all eligible outer-training rows. Seed 42; 300 trees; bootstrap=True; max_samples=None; 8 workers in this run. Every tree bootstraps the full training-row count with replacement. All 45 inputs are available to each forest; max_features controls only the candidate inputs per split.

July and later dates are discarded immediately after shared feature construction, before any model fitting, prediction or scoring. This runner has no test option. Expected counts and exact validation keys were checked against Member B's pooled Ridge hand-in before training.

## Search and chosen settings

To bound runtime, fixed the reduced grid before this run: max_features=0.33, max_depth=12, min_samples_leaf in {{10,50,100}}. This is 3 settings × 3 horizons × 4 folds = 36 search fits, plus 12 refits. The reduced grid is a computational-budget choice, not the result of searching outer-validation scores. It differs from the earlier 27-setting B19 experiment; no data were reduced. No claim is made that the reduced grid is globally optimal.

{to_markdown(chosen)}
Full candidate scores: `results/search_log.csv`. Split audit: `results/fold_checks.csv` and `results/inner_splits.csv`.

## Four-fold validation against the same-row baseline

{to_markdown(summary)}
Metrics are recomputed on concatenated validation predictions, not an average of fold scores. Baseline is past-H log realized volatility using the team's metric code. Relative baseline R² is 1 − model SSE / baseline SSE. Per-fold metrics: `results/self_check.csv`.

## Feature importance

Mean over four refitted folds of summed impurity-based feature importance within each group:

{to_markdown(mean_group)}
These are descriptive split importances, not causal effects or an ablation estimate; correlated inputs can share importance. Details: `results/feature_importance.csv` and `results/feature_group_importance_by_fold.csv`.

## Runtime and limitations

Training/verification wall time: {manifest['run_wall_seconds']:.1f} seconds; feature preparation: {manifest['preparation_seconds']:.1f} seconds. Total model fit time: {manifest['total_fit_seconds']:.1f} seconds. Versions, hashes, per-stage timings and completion checks are in `results/manifest.json`, `results/protocol.json`, `results/search_log.csv`, and `results/refit_runtime.csv`.

This is the pooled-only hand-in, not per-asset or asset-normalized setups. The shared loader excludes zero future/past volatility outcomes, so evaluation is conditional on those retained outcomes. The earlier B19 experiment is preserved on the old `member-a` branch; it is not part of this hand-in. July is not evaluated in this run; historical July use in the earlier full-protocol snapshot cannot be undone and should be disclosed when the team assesses test-set independence. This reduced grid was fixed without inspecting July scores.

Only `member_a/` is added. No copies of shared packages or nested environment/lock files are included.
"""
    (HERE / "HAND_IN.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE_TABLE)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    cache, out = HERE / ".cache", HERE / "results"
    cache.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    source_hashes = {path: digest(ROOT / path) for path in SOURCE_PATHS}
    protocol = dict(data_sha256=digest(args.data), sources=source_hashes, features=FEATURES,
                    grid=GRID, trees=TREES, seed=SEED, jobs=args.jobs, bootstrap=True,
                    max_samples=None, validation_months=[3, 4, 5, 6], horizons=list(EXPECTED_ROWS),
                    expected_rows=EXPECTED_ROWS, include_test=False)
    # JSON normalization makes integer horizon keys stable on resume.
    protocol = json.loads(json.dumps(protocol))
    if (out / "protocol.json").exists() and json.loads((out / "protocol.json").read_text()) != protocol:
        raise ValueError("Protocol/source/data changed: use a clean Member A results/cache directory")
    dump(out / "protocol.json", protocol)
    table_path, metadata_path = cache / "shared45_Jan_Jun.parquet", cache / "table_metadata.json"
    if table_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["protocol"] != protocol or metadata["table_sha256"] != digest(table_path):
            raise ValueError("Cached table does not match protocol/hash")
        table = validation_table(pd.read_parquet(table_path))
    else:
        tick = time.perf_counter()
        table = validation_table(load_feature_table(args.data))
        columns = list(dict.fromkeys(["asset", "timestamp"] + FEATURES + [f"y_{h}" for h in EXPECTED_ROWS]))
        table = table[columns].copy()
        table.to_parquet(table_path, index=False)
        metadata = dict(protocol=protocol, preparation_seconds=time.perf_counter() - tick,
                        table_sha256=digest(table_path))
        dump(metadata_path, metadata)
    preflight(table).to_csv(out / "fold_checks.csv", index=False)
    print(f"PREFLIGHT PASSED: 45 features; counts {EXPECTED_ROWS}; exact Member B keys; January–June only", flush=True)
    if args.prepare_only:
        return
    if args.verify_only:
        check = verify_predictions(table, HERE / "preds")
        print(to_markdown(check.loc[check.fold.eq("all")]), flush=True)
        print("VERIFIED: 3 shared-format files; expected rows; no July", flush=True)
        return
    tick_run = time.perf_counter()
    logs = json.loads((cache / "search.json").read_text()) if (cache / "search.json").exists() else []
    chosen, runtimes, splits, importance, predictions = [], [], [], [], []
    for h in EXPECTED_ROWS:
        rows = horizon_rows(table, h)
        X, y = rows[FEATURES].to_numpy(dtype="float32"), rows[f"y_{h}"].to_numpy(dtype=float)
        assert np.isfinite(X).all() and np.isfinite(y).all()
        for fold, train, val in folds(rows.timestamp, include_test=False):
            fit, hold = inner_masks(rows, train, h)
            splits.append(dict(horizon=h, fold=fold, fit_rows=int(fit.sum()), hold_rows=int(hold.sum()),
                               fit_last=str(rows.timestamp[fit].max()), hold_first=str(rows.timestamp[hold].min()),
                               hold_last=str(rows.timestamp[hold].max()), val_first=str(rows.timestamp[val].min())))
            pd.DataFrame(splits).to_csv(out / "inner_splits.csv", index=False)
            for cid, config in enumerate(GRID):
                if any(r["horizon"] == h and r["fold"] == fold and r["config_id"] == cid for r in logs):
                    continue
                model = estimator(config, args.jobs)
                tick = time.perf_counter()
                model.fit(X[fit], y[fit])
                fit_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                pred = model.predict(X[hold])
                predict_seconds = time.perf_counter() - tick
                rmse = float(np.sqrt(np.mean((y[hold] - pred) ** 2)))
                logs.append(dict(horizon=h, fold=fold, config_id=cid, **config, inner_rmse=rmse,
                                 fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                                 fit_rows=int(fit.sum()), hold_rows=int(hold.sum())))
                dump(cache / "search.json", logs)
                pd.DataFrame(logs).to_csv(out / "search_log.csv", index=False)
                print(f"H{h} fold={fold} config={cid} inner_RMSE={rmse:.6f} fit={fit_seconds:.1f}s ({len(logs)}/36)", flush=True)
                del model
                gc.collect()
            best = min((r for r in logs if r["horizon"] == h and r["fold"] == fold),
                       key=lambda r: (r["inner_rmse"], r["config_id"]))
            chosen.append({key: best[key] for key in ["horizon", "fold", "config_id", "min_samples_leaf",
                                                      "max_features", "max_depth", "inner_rmse"]})
            checkpoint = cache / f"H{h}_fold{fold}.parquet"
            stage_path = cache / f"H{h}_fold{fold}.json"
            if checkpoint.exists() and stage_path.exists():
                p = validate_predictions(pd.read_parquet(checkpoint))
                stage = json.loads(stage_path.read_text())
                assert stage["config_id"] == best["config_id"]
            else:
                model = estimator(GRID[best["config_id"]], args.jobs)
                tick = time.perf_counter()
                model.fit(X[train], y[train])
                fit_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                pred = model.predict(X[val])
                predict_seconds = time.perf_counter() - tick
                p = validate_predictions(rows.loc[val, ["asset", "timestamp"]].assign(
                    horizon=h, fold=fold, model="rf", setup="pooled", variant="main", y_pred=pred))
                stage = dict(horizon=h, fold=fold, config_id=best["config_id"], fit_seconds=fit_seconds,
                             predict_seconds=predict_seconds, train_rows=int(train.sum()), val_rows=int(val.sum()),
                             importance=model.feature_importances_.tolist())
                p.to_parquet(checkpoint, index=False)
                dump(stage_path, stage)
                del model
                gc.collect()
            assert len(p) == int(val.sum()) and np.isfinite(p.y_pred).all()
            pd.testing.assert_frame_equal(p[["asset", "timestamp"]].reset_index(drop=True),
                                          rows.loc[val, ["asset", "timestamp"]].reset_index(drop=True), check_dtype=False)
            predictions.append(p)
            runtimes.append({k: v for k, v in stage.items() if k != "importance"})
            importance.extend(dict(horizon=h, fold=fold, feature=f, importance=value,
                                   group="price_volatility" if f in PRICE_VOL_FEATURES else "trading_activity")
                              for f, value in zip(FEATURES, stage["importance"]))
            pd.DataFrame(chosen).to_csv(out / "hyperparameters.csv", index=False)
            pd.DataFrame(runtimes).to_csv(out / "refit_runtime.csv", index=False)
            print(f"H{h} fold={fold} REFIT COMPLETE ({len(p):,} validation rows)", flush=True)
        save_predictions(pd.concat([p for p in predictions if int(p.horizon.iloc[0]) == h], ignore_index=True),
                         HERE / "preds", member="A")
        del X, y, rows
        gc.collect()
    checks = verify_predictions(table, HERE / "preds")
    checks.to_csv(out / "self_check.csv", index=False)
    imp = pd.DataFrame(importance)
    imp.to_csv(out / "feature_importance.csv", index=False)
    assert len(logs) == 36 and len(runtimes) == 12
    manifest = dict(completed=True, completed_search_fits=len(logs), completed_refits=len(runtimes),
                    run_wall_seconds=time.perf_counter() - tick_run,
                    preparation_seconds=metadata["preparation_seconds"],
                    total_fit_seconds=sum(r["fit_seconds"] for r in logs + runtimes),
                    prediction_counts=EXPECTED_ROWS, july_training_rows=0, july_predictions=0, july_scored_rows=0,
                    feature_count=len(FEATURES), versions=dict(python=platform.python_version(),
                    sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__),
                    prediction_sha256={p.name: digest(p) for p in sorted((HERE / "preds").glob("*.parquet"))})
    hand_in(checks, pd.DataFrame(chosen), imp, manifest)
    dump(out / "manifest.json", manifest)
    print(to_markdown(checks.loc[checks.fold.eq("all")]), flush=True)
    print("COMPLETE: all 3 horizons; 36 searches, 12 refits; no July fit/predict/score", flush=True)


if __name__ == "__main__":
    main()
