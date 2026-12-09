"""Quick test of the MLP procedure: fold 1, H = 15, two settings. Not a result.

Run from the repo root:  uv run python -m member_d.mlp_smoke
"""
from __future__ import annotations

import time

import numpy as np

from member_b.feature_table import FEATURES, load_feature_table
from member_b.metrics import baseline_log_rv, regression_metrics
from member_d.folds import folds, inner_holdout_days
from member_d.mlp import refit_predict, search_fit

H = 15
CONFIGS = [
    {"id": 0, "hidden": (64, 32), "lr": 1e-3, "alpha": 1e-4},
    {"id": 1, "hidden": (128, 64), "lr": 1e-3, "alpha": 1e-3},
]


def main() -> None:
    t0 = time.time()
    df = load_feature_table()
    rows = df.dropna(subset=FEATURES + [f"y_{H}"]).reset_index(drop=True)
    print(f"H={H}: {len(rows):,} usable rows ({time.time() - t0:.0f}s to load)")

    fold, train, val = next(folds(rows["timestamp"]))
    tr, va = rows[train], rows[val]
    day = tr["timestamp"].dt.normalize()
    fit_days, hold_days = inner_holdout_days(day)
    fit, hold = day.isin(fit_days).to_numpy(), day.isin(hold_days).to_numpy()
    X, y = tr[FEATURES].to_numpy(float), tr[f"y_{H}"].to_numpy(float)
    print(f"fold {fold}: {fit.sum():,} fit rows ({len(fit_days)} days), {hold.sum():,} holdout rows "
          f"({len(hold_days)} days), {len(va):,} validation rows")

    results = []
    for cfg in CONFIGS:
        r = search_fit(cfg, X[fit], y[fit], X[hold], y[hold])
        results.append(r)
        print(f"  config {cfg['id']} {cfg['hidden']}: holdout RMSE {r['holdout_rmse']:.4f} at epoch "
              f"{r['best_epoch']} of {r['epochs_run']} ({r['seconds']:.0f}s)")
    best = min(results, key=lambda r: r["holdout_rmse"])

    t1 = time.time()
    y_pred = refit_predict(best["cfg"], best["best_epoch"], X, y, va[FEATURES].to_numpy(float))
    print(f"refit config {best['cfg']['id']} for {best['best_epoch']} epochs ({time.time() - t1:.0f}s)")

    y_true, y_base = va[f"y_{H}"].to_numpy(float), baseline_log_rv(va, H).to_numpy(float)
    m, b = regression_metrics(y_true, y_pred, y_base), regression_metrics(y_true, y_base)
    print(f"\nvalidation (March), {m['n']:,} rows")
    print(f"  {'':10} {'RMSE':>7} {'MAE':>7} {'QLIKE':>7} {'rank':>7}")
    for name, s in (("MLP", m), ("baseline", b)):
        print(f"  {name:10} {s['rmse']:7.4f} {s['mae']:7.4f} {s['qlike']:7.3f} {s['rank_corr']:7.4f}")
    print(f"  R2 vs baseline: {m['r2_vs_baseline']:.3f}")
    assert np.isfinite(y_pred).all()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
