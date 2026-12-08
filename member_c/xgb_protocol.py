"""XGBoost tuning protocol (Member C), version 0.4: aligned with the team plan "One Model per Person" (7 Dec 2026).

Member C's XGBoost model (member_c/pipeline.py) takes its settings from here.
See member_c/tuning_protocol.md for the rules and the reasoning behind each choice.

Typical use (regression, one fold, one H):

    from member_c.xgb_protocol import sample_configs, search_params, refit_params, inner_holdout_days
    from xgboost import XGBRegressor

    fit_days, holdout_days = inner_holdout_days(train_df["date"].unique())
    best = None
    for cfg in sample_configs():
        m = XGBRegressor(**search_params(cfg))
        m.fit(X_fit, y_fit, eval_set=[(X_hold, y_hold)], verbose=False)
        score = m.best_score                       # holdout RMSE
        if best is None or score < best[0]:
            best = (score, cfg, m.best_iteration)
    _, cfg, best_it = best
    final = XGBRegressor(**refit_params(cfg, best_it)).fit(X_train, y_train)

This module only needs the Python standard library, so it can be imported anywhere.
"""

import math
import os
import random

PROTOCOL_VERSION = "0.4"

# Seeds
SEARCH_SEED = 4500            # draws the 40 configurations; same list for everyone
MODEL_SEED = 42               # XGBoost random_state
SEED_CHECK_SEEDS = (42, 43, 44)

# Per-asset tuning is adopted only if own tuning beats borrowed settings by more than BOTH
# 2 x that asset's seed noise and this share of the borrowed RMSE, for at least 2 of the 4 check assets.
PER_ASSET_MIN_RELATIVE_GAIN = 0.01
PER_ASSET_MIN_WINS = 2

# Budget and early stopping
N_CONFIGS = 40  # confirmed by the timing run (member_c/results/timing_pooled_H15.csv)
MAX_TREES = 5000
EARLY_STOPPING_ROUNDS = 100

# Inner holdout: last 20% of the training part's trading days, at least 5 days
INNER_HOLDOUT_FRACTION = 0.20
INNER_HOLDOUT_MIN_DAYS = 5

# Threads: fix this per machine and record it in the log. Timing comparisons need the same value.
N_JOBS = os.cpu_count()

# Settings that are never tuned
FIXED_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "max_bin": 256,
    "gamma": 0.0,
    "random_state": MODEL_SEED,
    "n_jobs": N_JOBS,
}

# Overrides for a top-decile classifier (planned for Member A before the revised plan; unused now)
CLASSIFIER_OVERRIDES = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",   # early stopping then maximizes PR-AUC
}

# Configuration 0 of the search: common defaults for tabular data. Fixed, so the 40 configurations never change.
DEFAULT_TUNED = {
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 10.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
}

# Search ranges: (sampling, low, high)
SEARCH_SPACE = {
    "learning_rate": ("log", 0.02, 0.2),
    "max_depth": ("int", 3, 10),
    "min_child_weight": ("log", 1.0, 200.0),
    "subsample": ("uniform", 0.5, 1.0),
    "colsample_bytree": ("uniform", 0.4, 1.0),
    "reg_alpha": ("log", 0.001, 10.0),
    "reg_lambda": ("log", 0.1, 100.0),
}

TUNED_NAMES = tuple(SEARCH_SPACE)

LOG_COLUMNS = (
    "protocol_version", "member", "setup", "asset", "H", "fold", "config_id", "stage",
    *TUNED_NAMES,
    "best_iteration", "n_train_rows", "n_features", "inner_rmse", "val_rmse",
    "train_seconds", "n_jobs", "machine", "xgboost_version",
)


def _draw(rng, kind, low, high):
    if kind == "int":
        return rng.randint(low, high)
    if kind == "log":
        return math.exp(rng.uniform(math.log(low), math.log(high)))
    return rng.uniform(low, high)


def sample_configs(n=N_CONFIGS, seed=SEARCH_SEED):
    """Return the shared list of n configurations. Config 0 is the default."""
    rng = random.Random(seed)
    configs = [{"config_id": 0, **DEFAULT_TUNED}]
    for i in range(1, n):
        cfg = {"config_id": i}
        for name, (kind, low, high) in SEARCH_SPACE.items():
            cfg[name] = _draw(rng, kind, low, high)
        configs.append(cfg)
    return configs


def _tuned_only(config):
    return {k: config[k] for k in TUNED_NAMES}


def search_params(config, classifier=False):
    """XGBoost constructor kwargs for a search fit (early stopping on the inner holdout)."""
    params = {**FIXED_PARAMS, **_tuned_only(config),
              "n_estimators": MAX_TREES, "early_stopping_rounds": EARLY_STOPPING_ROUNDS}
    if classifier:
        params.update(CLASSIFIER_OVERRIDES)
    return params


def refit_params(config, best_iteration, classifier=False, seed=MODEL_SEED):
    """Constructor kwargs for the refit on the whole training part: fixed tree count, no early stopping."""
    params = {**FIXED_PARAMS, **_tuned_only(config),
              "n_estimators": int(best_iteration) + 1, "random_state": seed}
    if classifier:
        params.update(CLASSIFIER_OVERRIDES)
    return params


def default_params(classifier=False):
    """For B's and E's runs: defaults with early stopping (tree count still chosen per model)."""
    return search_params({"config_id": 0, **DEFAULT_TUNED}, classifier=classifier)


def inner_holdout_days(trading_days):
    # Same rule as member_d.folds.inner_holdout_days, which the pipeline uses; kept here so this file
    # needs only the standard library.
    """Split a training part's trading days into (fit_days, holdout_days).

    The holdout is the last 20% of days (at least 5). Splitting between days gives the
    H-minute gap automatically, because no target window crosses the close.
    """
    days = sorted(set(trading_days))
    n_hold = max(INNER_HOLDOUT_MIN_DAYS, math.ceil(INNER_HOLDOUT_FRACTION * len(days)))
    if len(days) - n_hold < INNER_HOLDOUT_MIN_DAYS:
        raise ValueError(f"only {len(days)} training days: too few for a fit/holdout split")
    return days[:-n_hold], days[-n_hold:]


if __name__ == "__main__":
    print(f"XGBoost protocol {PROTOCOL_VERSION}: {N_CONFIGS} configs, seed {SEARCH_SEED}\n")
    header = ["id"] + list(TUNED_NAMES)
    print("  ".join(f"{h[:10]:>10}" for h in header))
    for cfg in sample_configs():
        row = [str(cfg["config_id"])] + [
            str(cfg[k]) if k == "max_depth" else f"{cfg[k]:.4g}" for k in TUNED_NAMES]
        print("  ".join(f"{v:>10}" for v in row))
