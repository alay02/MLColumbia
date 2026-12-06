"""Load Brant's base table (release data-v1) with the right types.

    from member_c.base_table import load_base_table
    df = load_base_table()          # first call parses the CSV (about 30 s) and caches a Parquet copy

The cache is data/trade_data.parquet next to the CSV. It is git-ignored and rebuilt
automatically if the CSV is newer.
"""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "data" / "trade_data.csv.gz"
EXPECTED_SHA256 = "6b0ff2de10cf1b951f8fc876e870697a7cb22c905bdf615c3ebac20d7e8afcd9"
TIMEZONE = "America/New_York"

# Columns that are targets or depend on the future. Never use them as features.
TARGET_COLUMNS = (
    "rv_fwd_5", "y_5", "target_valid_5",
    "rv_fwd_15", "y_15", "target_valid_15",
    "rv_fwd_30", "y_30", "target_valid_30",
)
# Coverage metadata from the cleaning step. Not a feature either.
NOT_FEATURE_COLUMNS = TARGET_COLUMNS + ("source_edge_unavailable",)

# Boolean columns that can be empty in the CSV (empty = unknown).
_NULLABLE_BOOL = ("has_trade", "quote_crossed")


def _to_bool(series, nullable):
    mapped = series.map({True: True, False: False, "True": True, "False": False})
    return mapped.astype("boolean") if nullable else mapped.fillna(False).astype(bool)


def read_base_csv(path=DEFAULT_CSV):
    """Parse the CSV exactly as Brant's notes describe."""
    df = pd.read_csv(path, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
    df["asset"] = df["asset"].astype("category")
    df["minute_of_session"] = df["minute_of_session"].astype("int16")
    for col in df.columns:
        if col.endswith(("_valid", "_observed")) or col.startswith("target_valid_") or col in (
            "source_edge_unavailable", "no_trade_assumed", "price_usable", "ret_valid",
            "quote_pair_available", "has_trade", "quote_crossed",
        ):
            df[col] = _to_bool(df[col], nullable=col in _NULLABLE_BOOL)
    return df.sort_values(["asset", "timestamp"], kind="stable").reset_index(drop=True)


def load_base_table(path=DEFAULT_CSV, use_cache=True):
    """Return the base table sorted by (asset, timestamp), using a Parquet cache when possible."""
    path = Path(path)
    cache = path.with_name(path.name.replace(".csv.gz", ".parquet"))
    if use_cache and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return pd.read_parquet(cache)
    df = read_base_csv(path)
    if use_cache:
        df.to_parquet(cache, index=False)
    return df
