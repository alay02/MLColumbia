"""Sanity checks for member_b/metrics.py on synthetic data.

    python -m member_b.check_metrics
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from member_b.metrics import dm_test, qlike_loss, regression_metrics


def main():
    rng = np.random.default_rng(0)
    n_days, per_day, assets = 60, 50, ["A", "B", "C"]
    rows = [(a, d) for a in assets for d in range(n_days) for _ in range(per_day)]
    df = pd.DataFrame(rows, columns=["asset", "day"])
    level = df["asset"].map({"A": -6.0, "B": -5.0, "C": -4.0})
    signal = rng.normal(0, 0.3, len(df))
    df["y"] = level + signal + rng.normal(0, 0.3, len(df))
    df["good"] = level + signal
    df["bad"] = level + 0.5 * signal

    # QLIKE on log-vol errors equals r - log r - 1 with r the variance ratio.
    sigma_true, sigma_pred = np.exp(df["y"]), np.exp(df["good"])
    r = sigma_true ** 2 / sigma_pred ** 2
    assert np.allclose(qlike_loss(df["y"] - df["good"]), r - np.log(r) - 1)
    assert qlike_loss(np.zeros(3)).sum() == 0

    m = regression_metrics(df["y"], df["good"], df["bad"], asset=df["asset"], day=df["day"])
    # Pooled ranking is helped by the asset levels; within-asset ranking is not.
    assert m["rank_corr_within_asset"] < m["rank_corr"]
    assert m["rmse_ci_low"] < m["rmse"] < m["rmse_ci_high"]
    assert abs(m["bias"]) < 0.02
    # The better forecast must have a clearly negative DM statistic, and the sign flips.
    assert m["dm_t_vs_baseline"] < -3 and m["dm_t_qlike_vs_baseline"] < -3
    flipped = dm_test((df["y"] - df["bad"]) ** 2, (df["y"] - df["good"]) ** 2, df["day"])["t"]
    assert np.isclose(flipped, -m["dm_t_vs_baseline"])
    # Without asset/day the plan's five metrics come back unchanged and nothing else is needed.
    assert set(regression_metrics(df["y"], df["good"])) == {"n", "mae", "rmse", "qlike", "rank_corr", "bias"}
    print("metrics checks passed")


if __name__ == "__main__":
    main()
