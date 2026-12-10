"""Verify the published hand-in from raw data without fitting any model.

Run from the repository root: python -m member_a.verify_hand_in --data PATH
This deliberately reloads the shared feature table instead of trusting RF caches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from member_b.base_table import BASE_TABLE
from member_b.feature_table import FEATURES, load_feature_table
from member_b.hand_in import self_check
from member_b.pred_io import COLUMNS, load_predictions
from member_d.folds import folds

HERE = Path(__file__).resolve().parent
EXPECTED = {5: 443235, 15: 430437, 30: 409684}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE_TABLE)
    args = parser.parse_args()
    manifest = json.loads((HERE / "results/manifest.json").read_text())
    protocol = json.loads((HERE / "results/protocol.json").read_text())
    assert manifest["completed"]
    assert manifest["completed_search_fits"] == 36 and manifest["completed_refits"] == 12
    assert protocol["features"] == FEATURES and len(FEATURES) == 45
    files = sorted((HERE / "preds").iterdir())
    assert {p.name for p in files} == {f"A_rf_pooled_main_H{h}.parquet" for h in EXPECTED}
    for path in files:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["prediction_sha256"][path.name]
        assert list(pd.read_parquet(path).columns) == COLUMNS
    pred = load_predictions(HERE / "preds")
    assert str(pred.timestamp.dt.tz) == "America/New_York"
    assert set(pred.horizon) == set(EXPECTED)
    assert set(pred.fold) == {"1", "2", "3", "4"}
    assert set(pred.model) == {"rf"} and set(pred.setup) == {"pooled"} and set(pred.variant) == {"main"}
    assert pred.timestamp.dt.month.between(3, 6).all() and np.isfinite(pred.y_pred).all()
    table = load_feature_table(args.data)
    table = table.loc[table.timestamp.lt(pd.Timestamp("2021-07-01", tz="America/New_York"))].copy()
    checks = []
    for h, count in EXPECTED.items():
        part = pred.loc[pred.horizon.eq(h)]
        assert len(part) == count
        rows = table.dropna(subset=FEATURES + [f"y_{h}"]).reset_index(drop=True)
        keys = pd.concat([rows.loc[val, ["asset", "timestamp"]].assign(fold=fold)
                          for fold, _, val in folds(rows.timestamp, include_test=False)])
        columns = ["asset", "timestamp", "fold"]
        pd.testing.assert_frame_equal(part[columns].sort_values(columns).reset_index(drop=True),
                                      keys.sort_values(columns).reset_index(drop=True), check_dtype=False)
        checks.append(self_check(part, table, h))
    actual = pd.concat(checks, ignore_index=True)
    saved = pd.read_csv(HERE / "results/self_check.csv", dtype={"fold": str})
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), saved.reset_index(drop=True),
                                  check_dtype=False, rtol=1e-10, atol=1e-12)
    print(actual.loc[actual.fold.eq("all"), ["horizon", "rows", "rmse", "baseline_rmse"]].to_string(index=False))
    print("PASS: raw shared loader, 45 features, exact keys/counts, file hashes/schema, finite predictions, metrics, no July")


if __name__ == "__main__":
    main()
