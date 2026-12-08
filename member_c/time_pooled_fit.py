"""Task 3: time pooled XGBoost search fits at H = 15 and estimate the cost of the 40-configuration budget.

    uv run python -m member_c.time_pooled_fit                 # full timing run (about 20-60 min)
    uv run python -m member_c.time_pooled_fit --pilot         # one fit, to check everything works

What it measures:
- search fits (early stopping on the inner holdout) of the plain pooled model, all 17 assets;
- on fold 1 (smallest training set) and fold 4 (largest), so cost can be interpolated for folds 2, 3
  and the July run;
- for the default config plus 5 configs drawn at random from the shared 40, so the average is an
  unbiased estimate of the average over all 40;
- with only Alay's 30 features (the only finished group besides Haocheng's, whose code we don't have
  yet), and again with 50 extra random-noise columns as a stand-in for the ~80 features the final
  table will have. Noise columns cost the same to build histograms for; they are a cost proxy only.

Uses the team fold splitter (member_d/folds.py; the recorded run used an identical stand-in). Numbers are
for budgeting, not results. Historical: run before the revised plan fixed the main table at 45 features.
Writes member_c/results/timing_pooled_H15.csv (one row per fit, LOG_COLUMNS format plus a
feature_set column) and prints a budget estimate.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from member_c.base_table import load_base_table
from member_c.features_activity import ACTIVITY_FEATURES, add_activity_features
from member_c.xgb_protocol import N_CONFIGS, sample_configs
from member_c.xgb_runner import search_fit, search_matrices
from member_d.folds import folds as team_folds, inner_holdout_days

H = 15
OUT = Path(__file__).resolve().parent / "results" / "timing_pooled_H15.csv"
N_NOISE = 50


def pick_configs(n_random=5, seed=1):
    configs = sample_configs()
    ids = [0] + sorted(random.Random(seed).sample(range(1, N_CONFIGS), n_random))
    return [configs[i] for i in ids]


def add_noise(df, n, seed=0):
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(rng.standard_normal((len(df), n), dtype=np.float32),
                         columns=[f"noise_{i}" for i in range(n)], index=df.index)
    return pd.concat([df, noise], axis=1), list(noise.columns)


def fit_rows_per_fold(df):
    """Rows the search model trains on (fit days, valid H target) for every fold incl. July."""
    counts = {}
    for name, train, _ in team_folds(df["timestamp"], include_test=True):
        fit_days, _ = inner_holdout_days(df.loc[train, "session_date"])
        counts[name] = int((train & df["session_date"].isin(fit_days) & df[f"target_valid_{H}"]).sum())
    return counts


def estimate(log, fit_rows):
    """Seconds per training row per fit, by feature set, scaled to the full pooled search."""
    lines = []
    for fs, g in log.groupby("feature_set"):
        rate = (g["train_seconds"] / g["n_train_rows"]).mean()
        per_horizon = sum(fit_rows.values()) * rate * N_CONFIGS          # 40 configs x 5 folds (incl. July)
        lines.append(f"- {fs} ({int(g['n_features'].iloc[0])} features): mean {g['train_seconds'].mean():.1f} s "
                     f"per fit, median {g['best_iteration'].median() + 1:.0f} trees. Full pooled search "
                     f"(40 configs x 5 fold runs) ~ {per_horizon / 3600:.1f} h per horizon, "
                     f"~ {3 * per_horizon / 3600:.1f} h for H = 5, 15, 30.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="one fit on fold 4 with the default config")
    args = ap.parse_args()

    df = add_activity_features(load_base_table())
    base = list(ACTIVITY_FEATURES)
    df, noise_cols = add_noise(df, N_NOISE)
    fit_rows = fit_rows_per_fold(df)
    print("search-stage training rows per fold:", fit_rows, flush=True)

    folds = {name: train for name, train, _ in team_folds(df["timestamp"])}
    if args.pilot:
        plan = [("4", "activity_only", pick_configs()[:1])]
    else:
        configs = pick_configs()
        plan = [("1", "activity_only", configs), ("4", "activity_only", configs),
                ("4", f"activity_plus_{N_NOISE}_noise", configs)]

    rows = []
    for fold, feature_set, configs in plan:
        feats = base + (noise_cols if "noise" in feature_set else [])
        mats = search_matrices(df, folds[fold], H, feats)
        for cfg in configs:
            _, row = search_fit(cfg, mats, setup="pooled", fold=fold, H=H)
            row["feature_set"] = feature_set
            rows.append(row)
            print(f"fold {fold} | {feature_set} | config {cfg['config_id']:>2} | lr {cfg['learning_rate']:.3f} "
                  f"depth {cfg['max_depth']:>2} | {row['best_iteration'] + 1:>4} trees | "
                  f"{row['train_seconds']:6.1f} s | holdout RMSE {row['inner_rmse']:.4f}", flush=True)

    log = pd.DataFrame(rows)
    if not args.pilot:
        OUT.parent.mkdir(exist_ok=True)
        log.to_csv(OUT, index=False)
        print(f"\nwrote {OUT}")
    print("\nBudget estimate (pooled search, one setup):")
    print(estimate(log, fit_rows))


if __name__ == "__main__":
    main()
