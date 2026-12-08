"""Building blocks for running XGBoost under the tuning protocol (Member C).

Handles, for one fold and one horizon:
- the inner-holdout split of the training part (search stage) or the whole training part (refit stage);
- fitting the time-of-day profile on exactly the rows the model is fitted on (optional extra; the
  main result uses the shared 45 features without it);
- one search fit with early stopping, timed, returning a row for the run log.

    mats = search_matrices(df, train_mask, H=15, base_features=SHARED_FEATURES, use_tod=False)
    model, row = search_fit(cfg, mats, setup="pooled", fold="1", H=15)
"""

import functools
import os
import platform
import subprocess
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

from member_c.features_activity import apply_tod_profile, fit_tod_profile
from member_c.xgb_protocol import FIXED_PARAMS, LOG_COLUMNS, PROTOCOL_VERSION, TUNED_NAMES, search_params
from member_d.folds import inner_holdout_days  # the team's copy of the rule (same as xgb_protocol's)


@functools.lru_cache(maxsize=1)
def machine_name():
    """Short description of the machine, for the run log."""
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        chip = ""
    return f"{chip or platform.processor()} ({os.cpu_count()} cores, {platform.system()})"


@dataclass
class Split:
    X: pd.DataFrame
    y: pd.Series
    rows: pd.DataFrame  # asset, timestamp, session_date of the rows in X (for prediction files)


@dataclass
class Matrices:
    train: Split  # what the model is fitted on
    eval: Split   # inner holdout (search) or validation month (refit)


def _split(df, mask, H, profile, base_features):
    rows = df[mask & df[f"target_valid_{H}"] & df[f"y_{H}"].notna()]  # y_H is NaN on zero-volatility rows
    parts = [rows[list(base_features)]]
    if profile is not None:
        parts.append(apply_tod_profile(rows, profile))
    X = pd.concat(parts, axis=1).astype("float32")
    return Split(X=X, y=rows[f"y_{H}"], rows=rows[["asset", "timestamp", "session_date"]])


def search_matrices(df, train_mask, H, base_features, use_tod=True):
    """Fit days vs inner-holdout days of one fold's training part. Profile fitted on fit days only."""
    fit_days, hold_days = inner_holdout_days(df.loc[train_mask, "session_date"])
    fit_mask = train_mask & df["session_date"].isin(fit_days)
    hold_mask = train_mask & df["session_date"].isin(hold_days)
    profile = fit_tod_profile(df[fit_mask]) if use_tod else None
    return Matrices(_split(df, fit_mask, H, profile, base_features),
                    _split(df, hold_mask, H, profile, base_features))


def refit_matrices(df, train_mask, val_mask, H, base_features, use_tod=True):
    """Whole training part vs the validation month. Profile fitted on the whole training part."""
    profile = fit_tod_profile(df[train_mask]) if use_tod else None
    return Matrices(_split(df, train_mask, H, profile, base_features),
                    _split(df, val_mask, H, profile, base_features))


def search_fit(cfg, mats, *, setup, fold, H, asset="all", member="C"):
    """One search fit with early stopping on the inner holdout. Returns (model, log_row)."""
    model = XGBRegressor(**search_params(cfg))
    start = time.perf_counter()
    model.fit(mats.train.X, mats.train.y, eval_set=[(mats.eval.X, mats.eval.y)], verbose=False)
    seconds = time.perf_counter() - start
    row = {
        "protocol_version": PROTOCOL_VERSION, "member": member, "setup": setup, "asset": asset,
        "H": H, "fold": fold, "config_id": cfg["config_id"], "stage": "search",
        **{k: cfg[k] for k in TUNED_NAMES},
        "best_iteration": model.best_iteration, "n_train_rows": len(mats.train.X),
        "n_features": mats.train.X.shape[1], "inner_rmse": float(model.best_score), "val_rmse": np.nan,
        "train_seconds": seconds, "n_jobs": FIXED_PARAMS["n_jobs"], "machine": machine_name(),
        "xgboost_version": xgboost.__version__,
    }
    assert list(row) == list(LOG_COLUMNS)
    return model, row
