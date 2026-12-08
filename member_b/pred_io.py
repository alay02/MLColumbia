"""Shared prediction file format: validate, save and load.

See PREDICTION_FORMAT.md for the specification. Every member's models write
their forecasts through save_predictions so the results can be merged.

    from member_b.pred_io import save_predictions, load_predictions
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["asset", "timestamp", "horizon", "fold", "model", "setup", "variant", "y_pred"]
KEY = ["asset", "timestamp", "horizon", "fold", "model", "setup", "variant"]
FOLDS = {"1", "2", "3", "4", "test", "loao"}
SETUPS = {"per_asset", "pooled", "pooled_id_norm", "none"}
HORIZONS = {5, 15, 30}
TIMEZONE = "America/New_York"
_HAS_OFFSET = r"(?:Z|[+-]\d{2}:?\d{2})$"


def ny_timestamps(ts: pd.Series) -> pd.Series:
    """Return timestamps as timezone-aware New York time; raise if the timezone is missing.

    Accepts timezone-aware datetimes, or strings that carry a UTC offset
    (how a CSV file stores them, for example 2021-03-01 09:35:00-05:00).
    """
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        out = ts
    elif pd.api.types.is_datetime64_any_dtype(ts):
        raise ValueError(f"timestamp has no timezone; it must be timezone-aware {TIMEZONE}")
    else:
        text = ts.astype(str)
        if not text.str.contains(_HAS_OFFSET).all():
            raise ValueError(f"timestamp has no timezone; it must be timezone-aware {TIMEZONE}")
        out = pd.to_datetime(text, utc=True)
    return out.dt.tz_convert(TIMEZONE).dt.as_unit("ns")


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def validate_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Check a prediction table against the format; return it in column order."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[COLUMNS].copy()
    df["fold"] = df["fold"].astype(str)
    df["horizon"] = df["horizon"].astype(int)
    df["timestamp"] = ny_timestamps(df["timestamp"])
    if df["y_pred"].isna().any():
        raise ValueError("y_pred contains NaN")
    for col, allowed in (("fold", FOLDS), ("setup", SETUPS), ("horizon", HORIZONS)):
        bad = set(df[col].unique()) - allowed
        if bad:
            raise ValueError(f"unexpected {col} values: {sorted(bad, key=str)}")
    if df.duplicated(KEY).any():
        raise ValueError("duplicate prediction rows for the same key")
    return df


def save_predictions(df: pd.DataFrame, out_dir: Path | str, member: str) -> Path:
    """Write one file per (model, setup, variant, horizon) found in df.

    Returns the output directory. Files are Parquet when pyarrow is installed,
    otherwise gzip-compressed CSV with the same columns.
    """
    df = validate_predictions(df)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "parquet" if _has_parquet() else "csv.gz"
    for (model, setup, variant, horizon), part in df.groupby(["model", "setup", "variant", "horizon"]):
        path = out_dir / f"{member}_{model}_{setup}_{variant}_H{horizon}.{ext}"
        if ext == "parquet":
            part.to_parquet(path, index=False)
        else:
            part.to_csv(path, index=False)
    return out_dir


def load_predictions(pred_dir: Path | str) -> pd.DataFrame:
    """Load and validate every prediction file in a directory."""
    parts = []
    for path in sorted(Path(pred_dir).iterdir()):
        if path.name.endswith(".parquet"):
            parts.append(pd.read_parquet(path))
        elif path.name.endswith(".csv.gz") or path.name.endswith(".csv"):
            parts.append(pd.read_csv(path, dtype={"fold": str, "timestamp": str}))
    if not parts:
        raise FileNotFoundError(f"no prediction files in {pred_dir}")
    return validate_predictions(pd.concat(parts, ignore_index=True))
