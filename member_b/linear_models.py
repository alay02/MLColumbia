"""Role B: Ridge and Lasso regression under the three training setups.

Setups
    per_asset       one model per asset, fitted on that asset's rows only
    pooled          one model on all assets, raw features, no asset information
    pooled_id_norm  one model on all assets, features z-scored per asset with
                    training-period statistics, plus one-hot asset identifiers

For every fold, everything is fitted on the training rows only:
  1. the last 20% of training days are held out as an inner validation set;
  2. the regularization strength alpha is chosen by inner-validation RMSE;
  3. the scaler and the model are refitted on all training rows at that alpha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from standins import apply_asset_norm, fit_asset_stats, monthly_folds

SETUPS = ("per_asset", "pooled", "pooled_id_norm")
MODELS = ("ridge", "lasso")
ALPHAS = {
    "ridge": np.logspace(0, 7, 15),        # penalty on the sum of squared coefficients
    "lasso": np.logspace(-4.5, -0.5, 13),  # penalty on the sum of absolute coefficients
}
INNER_VAL_SHARE = 0.2
MIN_TRAIN_ROWS = 2000  # an asset needs this many training rows to get its own model/statistics


def _estimator(model: str, alpha: float):
    if model == "ridge":
        return Ridge(alpha=alpha)
    # precompute=True solves on the Gram matrix, which is fast when rows >> features
    return Lasso(alpha=alpha, max_iter=20000, warm_start=True, precompute=True)


def fit_with_alpha_search(X: np.ndarray, y: np.ndarray, days: np.ndarray, model: str):
    """Choose alpha on an inner time split, then refit on all rows.

    Returns (scaler, fitted estimator, path) where path is a list of dicts with
    alpha, inner-validation RMSE and the standardized coefficients at that alpha.
    """
    unique_days = np.sort(np.unique(days))
    cut = unique_days[int(len(unique_days) * (1 - INNER_VAL_SHARE))]
    inner_val = days >= cut

    scaler = StandardScaler().fit(X[~inner_val])
    X_in, X_out = scaler.transform(X[~inner_val]), scaler.transform(X[inner_val])
    est, path = None, []
    for alpha in sorted(ALPHAS[model], reverse=True):  # strong to weak, so Lasso warm-starts
        est = _estimator(model, alpha) if est is None else est.set_params(alpha=alpha)
        est.fit(X_in, y[~inner_val])
        rmse = np.sqrt(np.mean((est.predict(X_out) - y[inner_val]) ** 2))
        path.append({"alpha": alpha, "inner_rmse": rmse, "coef": est.coef_.copy()})
    best_alpha = min(path, key=lambda p: p["inner_rmse"])["alpha"]

    scaler = StandardScaler().fit(X)
    final = _estimator(model, best_alpha).fit(scaler.transform(X), y)
    return scaler, final, path


def _design(train: pd.DataFrame, val: pd.DataFrame, features: list[str], setup: str,
            assets: list[str]):
    """Build (X_train, X_val, column names) for one setup."""
    if setup != "pooled_id_norm":
        return train[features].to_numpy(), val[features].to_numpy(), list(features)
    stats = fit_asset_stats(train, features)
    blocks = []
    for part in (train, val):
        dummies = (part["asset"].to_numpy()[:, None] == np.array(assets)[None, :]).astype(float)
        blocks.append(np.hstack([apply_asset_norm(part, stats, features), dummies]))
    return blocks[0], blocks[1], list(features) + [f"asset={a}" for a in assets]


def _fit_predict(train, val, features, setup, model, assets):
    X_tr, X_va, names = _design(train, val, features, setup, assets)
    days = train["timestamp"].dt.normalize().to_numpy()
    scaler, est, path = fit_with_alpha_search(X_tr, train["y"].to_numpy(), days, model)
    pred = est.predict(scaler.transform(X_va)) if len(val) else np.array([])
    coefs = pd.DataFrame({"feature": names, "coef": est.coef_, "alpha": est.alpha})
    paths = pd.concat([pd.DataFrame({"feature": names, "coef": p["coef"], "alpha": p["alpha"],
                                     "inner_rmse": p["inner_rmse"]}) for p in path])
    return pred, coefs, paths


def run_setup(df: pd.DataFrame, features: list[str], horizon: int, setup: str, model: str,
              include_test: bool = False):
    """Train one (setup, model) on every fold for one horizon.

    df needs asset, timestamp, the feature columns and y_{horizon}.
    Returns (predictions, final coefficients, regularization paths). Coefficients
    are on standardized features, so their sizes are comparable across features.
    """
    data = df[["asset", "timestamp"] + features].assign(y=df[f"y_{horizon}"])
    data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    all_assets = sorted(data["asset"].unique())
    preds, coefs, paths = [], [], []

    for fold, train_mask, val_mask in monthly_folds(data["timestamp"], include_test):
        train, val = data[train_mask], data[val_mask]
        counts = train["asset"].value_counts()
        ready = [a for a in all_assets if counts.get(a, 0) >= MIN_TRAIN_ROWS]

        if setup == "per_asset":
            groups = [(a, train[train["asset"] == a], val[val["asset"] == a]) for a in ready]
        elif setup == "pooled":
            groups = [("ALL", train, val)]  # also predicts assets unseen in training
        else:
            groups = [("ALL", train[train["asset"].isin(ready)], val[val["asset"].isin(ready)])]

        for scope, tr, va in groups:
            if len(tr) == 0:
                continue
            pred, c, p = _fit_predict(tr, va, features, setup, model, ready)
            preds.append(va[["asset", "timestamp"]].assign(fold=fold, y_pred=pred))
            coefs.append(c.assign(fold=fold, scope=scope))
            paths.append(p.assign(fold=fold, scope=scope))

    tag = {"horizon": horizon, "model": model, "setup": setup}
    return (pd.concat(preds, ignore_index=True).assign(**tag, variant="main"),
            pd.concat(coefs, ignore_index=True).assign(**tag),
            pd.concat(paths, ignore_index=True).assign(**tag))
