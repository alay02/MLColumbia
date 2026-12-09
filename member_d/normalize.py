"""Per-asset feature normalization for the pooled_id_norm setup (Member D, Ben).

The spec's third pipeline is "a pooled model with asset identifiers and asset-specific
normalized features". Each feature is z-scored with its own asset's mean and standard
deviation, so a value means "high or low for this asset" rather than "high or low
across all assets". For example, a volume that is huge for TGP is ordinary for TSLA.

Drop-in replacement for the stand-ins in member_b/standins.py (same names, arguments
and return types):

    from member_d.normalize import fit_asset_stats, apply_asset_norm, asset_dummies
    stats = fit_asset_stats(train_rows, features)          # training rows of the fold only
    X = apply_asset_norm(rows, stats, features)            # NumPy array, columns in `features` order
    ids = asset_dummies(rows, assets)                      # one-hot asset identifiers

Rules
    * Fit on the rows the model is fitted on, never on validation or test rows. During a
      hyperparameter search that means the inner-holdout fit days; for the refit, the
      whole training part of the fold. (Same rule as Alay's time-of-day profile.)
    * Missing values stay missing. NaN and +-inf in the input give NaN in the output, and
      they are ignored when computing the mean and standard deviation.
    * A feature with zero or undefined spread for an asset is only centered (divided by 1),
      the same as the stand-in.
    * An asset with no training rows has no statistics, so all its normalized features are
      NaN. This happens for COIN in folds 1-2 and for the held-out asset in
      leave-one-asset-out. Filter such assets out first (member_d.folds.eligible_assets)
      or let XGBoost treat them as missing.
    * Normalize only per-asset quantities (returns, volatility, activity, spreads).
      Calendar features such as minute of the day, and cross-asset averages, mean the
      same thing for every asset and should be passed through unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _values(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Feature values as floats, with +-inf replaced by NaN."""
    x = df[features].to_numpy(dtype=float, na_value=np.nan, copy=True)  # copy: pandas 3 may return a read-only view
    x[~np.isfinite(x)] = np.nan
    return x


def fit_asset_stats(train: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per-asset mean and standard deviation of each feature, from the given rows only.

    Returns a DataFrame indexed by asset (string) with columns (feature, "mean" | "std"),
    the same layout as the stand-in. NaN and +-inf values are ignored.
    """
    x = pd.DataFrame(_values(train, features), columns=features)
    x["asset"] = train["asset"].astype(str).to_numpy()
    stats = x.groupby("asset")[features].agg(["mean", "std"])
    stats.index.name = "asset"
    return stats


def apply_asset_norm(df: pd.DataFrame, stats: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Z-score each feature with its own asset's statistics. Returns a float array (rows x features)."""
    asset = df["asset"].astype(str).to_numpy()
    mean = stats.xs("mean", axis=1, level=1)[features].reindex(asset).to_numpy(dtype=float)
    std = stats.xs("std", axis=1, level=1)[features].reindex(asset).to_numpy(dtype=float)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    return (_values(df, features) - mean) / std


def asset_dummies(df: pd.DataFrame, assets: list[str]) -> np.ndarray:
    """One-hot asset identifiers, one column per name in `assets` (in that order).

    Column names for a model: [f"asset={a}" for a in assets]. An asset not in the list
    gets a row of zeros.
    """
    asset = df["asset"].astype(str).to_numpy()
    return (asset[:, None] == np.asarray(assets, dtype=str)[None, :]).astype(float)
