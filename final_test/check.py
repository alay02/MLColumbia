"""Checks on the July test run. Run from the repo root after run_test_fold and compare --test:

    uv run python -m final_test.check

Raises an error if any check fails:
    1. the test fold trains on rows before 1 July only, and leaves a gap of more than H minutes;
    2. every prediction file holds July rows only, fold "test", no duplicates, no missing values;
    3. all fitted models predicted exactly the same rows, and these are all usable July rows;
    4. RMSE and R2 recomputed here, without member_b.metrics, match member_b/comparison_test/overall.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from member_b.feature_table import FEATURES, load_feature_table
from member_b.pred_io import ny_timestamps, validate_predictions
from member_d.folds import check_folds, folds

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HORIZONS = (5, 15, 30)
FITTED = {"ridge": "B", "lasso": "B", "pls": "E", "rf": "A", "xgb": "C", "mlp": "D"}
KEY = ["asset", "timestamp"]
JULY = (pd.Timestamp("2021-07-01", tz="America/New_York"), pd.Timestamp("2021-08-01", tz="America/New_York"))


def main() -> None:
    df = load_feature_table()
    df["asset"] = df["asset"].astype(str)
    reported = pd.read_csv(ROOT / "member_b" / "comparison_test" / "overall.csv").set_index(["horizon", "model"])
    lines = []
    for h in HORIZONS:
        rows = df.dropna(subset=FEATURES + [f"y_{h}"]).reset_index(drop=True)

        # 1. the fold itself
        checks = check_folds(rows["timestamp"], horizon=h, include_test=True).set_index("fold")
        train, val = next((tr, va) for name, tr, va in folds(rows["timestamp"], include_test=True) if name == "test")
        assert rows.loc[train, "timestamp"].max() < JULY[0], "a training row is not before 1 July"
        assert rows.loc[val, "timestamp"].between(JULY[0], JULY[1], inclusive="left").all()
        assert checks.loc["test", "gap_minutes"] > h
        expected = rows.loc[val, KEY].assign(timestamp=lambda d: ny_timestamps(d["timestamp"]))
        expected = expected.sort_values(KEY).reset_index(drop=True)

        truth = rows[KEY].assign(timestamp=ny_timestamps(rows["timestamp"]), y=rows[f"y_{h}"],
                                 baseline=rows[f"log_rv_{h}"])
        for model, member in FITTED.items():
            # 2. the file
            p = validate_predictions(pd.read_parquet(HERE / "preds" / f"{member}_{model}_pooled_main_H{h}.parquet"))
            p["asset"] = p["asset"].astype(str)
            assert set(p["fold"]) == {"test"} and set(p["model"]) == {model} and set(p["horizon"]) == {h}
            assert p["timestamp"].between(JULY[0], JULY[1], inclusive="left").all(), f"{model}: a row outside July"
            assert not p.duplicated(KEY).any() and np.isfinite(p["y_pred"]).all()
            # 3. the rows
            got = p[KEY].sort_values(KEY).reset_index(drop=True)
            pd.testing.assert_frame_equal(got, expected, check_dtype=False)
            # 4. the scores
            m = p.merge(truth, on=KEY, how="left", validate="one_to_one")
            assert m[["y", "baseline"]].notna().all().all()
            sse, sse_base = float(np.sum((m["y"] - m["y_pred"]) ** 2)), float(np.sum((m["y"] - m["baseline"]) ** 2))
            rmse, r2 = float(np.sqrt(sse / len(m))), 1 - sse / sse_base
            rep = reported.loc[(h, model)]
            assert int(rep["n"]) == len(m), (h, model, int(rep["n"]), len(m))
            assert abs(rep["rmse"] - rmse) < 1e-9 and abs(rep["r2_vs_baseline"] - r2) < 1e-9, (h, model, rmse, r2)
            lines.append({"horizon": h, "model": model, "rows": len(m), "days": m["timestamp"].dt.normalize().nunique(),
                          "stocks": m["asset"].nunique(), "rmse": rmse, "baseline_rmse": float(np.sqrt(sse_base / len(m))),
                          "r2_vs_baseline": r2})
        print(f"H={h}: train rows {int(train.sum()):,} up to {rows.loc[train, 'timestamp'].max()}, "
              f"July rows {int(val.sum()):,}, gap {int(checks.loc['test', 'gap_minutes'])} minutes")
    print(pd.DataFrame(lines).round(4).to_string(index=False))
    print("All checks passed.")


if __name__ == "__main__":
    main()
