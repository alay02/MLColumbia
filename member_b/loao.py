"""Leave-one-asset-out test for the pooled Ridge model (project brief, section 6).

Run from the repo root (about 15 minutes):

    uv run python -m member_b.loao

Question: how much does a pooled model lose on a stock it has never seen?

For every validation fold 1 to 4 and every stock, a pooled Ridge is trained on the fold's
training months using the other 16 stocks only, and predicts the held-out stock's validation
month (member_d.folds.leave_one_asset_out). Alpha is chosen on the inner holdout as usual.
Each forecast is then compared, on exactly the same rows, with
    * the ordinary pooled Ridge of the same fold, which did see the stock in training
      (member_b/preds/B_ridge_pooled_main_H*.parquet), and
    * the baseline.
The July test fold is not used.

Writes to member_b/results/:
    loao_summary.csv    one row per horizon: RMSE of the three forecasts and the Diebold-Mariano t
    loao_by_asset.csv   the same by held-out stock
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from member_b import linear_models as lm
from member_b.feature_table import FEATURES, load_feature_table
from member_b.metrics import baseline_log_rv, dm_test
from member_b.pred_io import ny_timestamps, validate_predictions
from member_d.folds import leave_one_asset_out

HERE = Path(__file__).resolve().parent
HORIZONS = (5, 15, 30)
KEY = ["asset", "timestamp"]


def rmse(error) -> float:
    return float(np.sqrt(np.mean(np.square(error))))


def run_horizon(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per held-out (asset, timestamp): y, baseline, ordinary pooled forecast, LOAO forecast."""
    data = df[KEY + FEATURES].assign(y=df[f"y_{horizon}"], baseline=baseline_log_rv(df, horizon))
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["y"]).reset_index(drop=True)
    data["asset"] = data["asset"].astype(str)
    parts = []
    for fold, asset, train_mask, val_mask in leave_one_asset_out(data["timestamp"], data["asset"]):
        train, val = data[train_mask], data[val_mask]
        pred, coefs, _ = lm._fit_predict(train, val, FEATURES, "pooled", "ridge", [])
        parts.append(val[KEY + ["y", "baseline"]].assign(fold=fold, loao=pred, alpha=float(coefs["alpha"].iloc[0])))
    out = pd.concat(parts, ignore_index=True)
    out["timestamp"] = ny_timestamps(out["timestamp"])

    pooled = validate_predictions(pd.read_parquet(HERE / "preds" / f"B_ridge_pooled_main_H{horizon}.parquet"))
    pooled = pooled[KEY + ["y_pred"]].rename(columns={"y_pred": "pooled"})
    pooled["asset"] = pooled["asset"].astype(str)
    merged = out.merge(pooled, on=KEY, how="inner", validate="one_to_one")
    assert len(merged) == len(out) == len(pooled), (len(merged), len(out), len(pooled))
    assert merged[["y", "baseline", "pooled", "loao"]].notna().all().all()
    return merged.assign(horizon=horizon, day=merged["timestamp"].dt.normalize())


def summarize(rows: pd.DataFrame) -> dict:
    e = {name: rows["y"] - rows[name] for name in ("baseline", "pooled", "loao")}
    sse_base = float(np.sum(e["baseline"] ** 2))
    return {"rows": len(rows), "rmse_baseline": rmse(e["baseline"]), "rmse_pooled": rmse(e["pooled"]),
            "rmse_loao": rmse(e["loao"]), "loao_minus_pooled": rmse(e["loao"]) - rmse(e["pooled"]),
            "r2_pooled": 1 - float(np.sum(e["pooled"] ** 2)) / sse_base,
            "r2_loao": 1 - float(np.sum(e["loao"] ** 2)) / sse_base}


def main() -> None:
    t0 = time.time()
    df = load_feature_table()
    summary, by_asset = [], []
    for horizon in HORIZONS:
        rows = run_horizon(df, horizon)
        e_loao, e_pooled = rows["y"] - rows["loao"], rows["y"] - rows["pooled"]
        dm = dm_test(e_loao ** 2, e_pooled ** 2, rows["day"])
        summary.append({"horizon": horizon, **summarize(rows), "dm_t_loao_vs_pooled": dm["t"], "days": dm["days"],
                        "stocks_where_loao_is_worse": int(sum(
                            summarize(part)["loao_minus_pooled"] > 0 for _, part in rows.groupby("asset")))})
        by_asset += [{"horizon": horizon, "asset": asset, **summarize(part)} for asset, part in rows.groupby("asset")]
        print(f"H={horizon}: {len(rows):,} rows, pooled {summary[-1]['rmse_pooled']:.4f}, "
              f"leave-one-asset-out {summary[-1]['rmse_loao']:.4f}, DM t {dm['t']:.2f} ({time.time() - t0:.0f}s)",
              flush=True)
    results = HERE / "results"
    pd.DataFrame(summary).to_csv(results / "loao_summary.csv", index=False)
    pd.DataFrame(by_asset).to_csv(results / "loao_by_asset.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
