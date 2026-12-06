"""Write prediction files in Haocheng's shared format until his pred_io.py is in the repo.

Format (Haocheng's handoff, section 1.1): one row per forecast with columns
    asset, timestamp, horizon, fold, model, setup, variant, y_pred
- y_pred is the forecast of y = log(RV + eps) (regression) or a probability (classification);
- out-of-sample rows only; the first seven columns are unique; no missing values;
- one file per (model, setup, variant, horizon), all folds together, named
  {member}_{model}_{setup}_{variant}_H{horizon}.parquet

Swap save_predictions for pred_io.save_predictions once it is shared; the columns are identical.
"""

from pathlib import Path

import pandas as pd

PRED_COLUMNS = ("asset", "timestamp", "horizon", "fold", "model", "setup", "variant", "y_pred")
KEY_COLUMNS = PRED_COLUMNS[:-1]
MODELS = {"baseline", "ridge", "lasso", "xgb", "logit", "xgb_clf"}
SETUPS = {"per_asset", "pooled", "pooled_id_norm", "none"}
FOLDS = {"1", "2", "3", "4", "test", "loao"}


def validate_predictions(df):
    """Raise ValueError if df breaks the shared format."""
    if tuple(df.columns) != PRED_COLUMNS:
        raise ValueError(f"columns must be exactly {PRED_COLUMNS}, got {tuple(df.columns)}")
    if df["y_pred"].isna().any() or df[list(KEY_COLUMNS)].isna().any().any():
        raise ValueError("missing values: leave out rows the model cannot predict instead of writing NaN")
    if df.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("duplicate forecasts: the first seven columns must be unique")
    for col, allowed in (("model", MODELS), ("setup", SETUPS), ("fold", FOLDS)):
        bad = set(df[col].astype(str).unique()) - allowed
        if bad:
            raise ValueError(f"unknown {col} values {sorted(bad)}")
    if not set(df["horizon"].unique()) <= {5, 15, 30}:
        raise ValueError("horizon must be 5, 15 or 30")
    if df["timestamp"].dt.tz is None:
        raise ValueError("timestamp must be timezone-aware (America/New_York)")


def save_predictions(df, out_dir, member="C"):
    """Validate, then write one Parquet file per (model, setup, variant, horizon). Returns the paths."""
    df = df[list(PRED_COLUMNS)].copy()
    df["asset"] = df["asset"].astype(str)
    df["fold"] = df["fold"].astype(str)
    df["horizon"] = df["horizon"].astype(int)
    validate_predictions(df)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (model, setup, variant, h), part in df.groupby(["model", "setup", "variant", "horizon"], sort=True):
        path = out_dir / f"{member}_{model}_{setup}_{variant}_H{h}.parquet"
        part.sort_values(["fold", "asset", "timestamp"]).to_parquet(path, index=False)
        paths.append(path)
    return paths
