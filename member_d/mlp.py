"""Member D's model under the team plan ("One Model per Person"): a pooled neural network (MLP).

Training procedure for one fold and one horizon (plan Part 1, "Choosing hyperparameters"):

    1. Split the fold's training days into fit days (first 80%) and inner-holdout days
       (last 20%, at least 5) with member_d.folds.inner_holdout_days.
    2. For each candidate setting: scale inputs and target on the fit rows, train one pass
       (epoch) over the fit rows at a time, score RMSE on the holdout rows after each pass,
       and stop when it has not improved for PATIENCE passes. Record the best RMSE and the
       epoch where it happened.
    3. Pick the setting with the lowest holdout RMSE.
    4. Refit that setting on all training rows (scaler refitted too) for the chosen number of
       epochs, then predict the validation month.

The validation month is never used to choose anything.

Scaling: inputs are standardized with a scaler fitted on the training rows only. The target
is also standardized (mean and std of the training rows) and transformed back after
prediction; this only helps the optimizer and does not change what is predicted.
"""
from __future__ import annotations

import copy
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 42
BATCH_SIZE = 1024
MAX_EPOCHS = 60
PATIENCE = 5


class Scaled:
    """Inputs and target standardized with statistics from the rows passed to fit()."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Scaled":
        self.x = StandardScaler().fit(X)
        self.y_mean, self.y_std = float(y.mean()), float(y.std())
        return self

    def X(self, X: np.ndarray) -> np.ndarray:
        return self.x.transform(X)

    def y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_mean) / self.y_std

    def y_back(self, z: np.ndarray) -> np.ndarray:
        return z * self.y_std + self.y_mean


def make_mlp(cfg: dict, seed: int = SEED) -> MLPRegressor:
    """An untrained MLP for one hyperparameter setting.

    cfg keys: hidden (tuple of layer widths), lr (Adam learning rate), alpha (L2 weight decay).
    """
    return MLPRegressor(hidden_layer_sizes=tuple(cfg["hidden"]), activation="relu", solver="adam",
                        learning_rate_init=cfg["lr"], alpha=cfg["alpha"], batch_size=BATCH_SIZE,
                        shuffle=True, random_state=seed)


def _one_epoch(model: MLPRegressor, X: np.ndarray, y: np.ndarray) -> None:
    """One pass over all rows in mini-batches (partial_fit does exactly one pass)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.partial_fit(X, y)


def search_fit(cfg: dict, X_fit, y_fit, X_hold, y_hold, seed: int = SEED,
               max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE) -> dict:
    """Train with early stopping on the inner holdout. Returns the result and the learning curve."""
    sc = Scaled().fit(X_fit, y_fit)
    Xf, yf, Xh = sc.X(X_fit), sc.y(y_fit), sc.X(X_hold)
    model = make_mlp(cfg, seed)
    best = {"rmse": np.inf, "epoch": 0}
    curve, t0 = [], time.time()
    for epoch in range(1, max_epochs + 1):
        _one_epoch(model, Xf, yf)
        rmse = float(np.sqrt(np.mean((sc.y_back(model.predict(Xh)) - y_hold) ** 2)))
        curve.append({"epoch": epoch, "holdout_rmse": rmse, "train_loss": float(model.loss_)})
        if rmse < best["rmse"]:
            best = {"rmse": rmse, "epoch": epoch, "model": copy.deepcopy(model)}
        elif epoch - best["epoch"] >= patience:
            break
    return {"cfg": cfg, "holdout_rmse": best["rmse"], "best_epoch": best["epoch"],
            "epochs_run": len(curve), "seconds": time.time() - t0, "curve": pd.DataFrame(curve)}


def refit_predict(cfg: dict, epochs: int, X_train, y_train, X_val, seed: int = SEED) -> np.ndarray:
    """Refit on all training rows for a fixed number of epochs and predict y on the log scale."""
    sc = Scaled().fit(X_train, y_train)
    Xt, yt = sc.X(X_train), sc.y(y_train)
    model = make_mlp(cfg, seed)
    for _ in range(epochs):
        _one_epoch(model, Xt, yt)
    return sc.y_back(model.predict(sc.X(X_val)))
