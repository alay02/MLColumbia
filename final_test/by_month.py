"""Ridge against every other fitted model, month by month. Run from the repo root:

    uv run python -m final_test.by_month

The five out-of-sample months are the validation months of folds 1 to 4 (March to June) and the July test.
For each month, horizon and model the table gives, on the common rows:

    rmse_gap            RMSE of Ridge minus RMSE of the model (positive: the model is better than Ridge)
    days_model_better   number of trading days on which the model has the lower mean squared error
    mse_gap             the same gap in mean squared error, split into two parts that add up exactly:
    level_part            from the average error of each stock over the month (is the model too high or
                          too low for a stock for the whole month?)
    rest_part             from everything else (how well the model follows the changes within a stock)

Writes final_test/results/ridge_vs_others_by_month.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from member_b.compare import HORIZONS, common_rows, load_all_predictions
from member_b.feature_table import load_feature_table

OUT = Path(__file__).resolve().parent / "results" / "ridge_vs_others_by_month.csv"
REFERENCE = "ridge"
MONTH = {"1": "March", "2": "April", "3": "May", "4": "June", "test": "July"}


def split(y: pd.Series, pred: pd.Series, asset: pd.Series) -> tuple[float, float]:
    """(level part, rest) of the mean squared error; the two add up to the MSE."""
    error = y - pred
    level = float((error.groupby(asset, observed=True).transform("mean") ** 2).mean())
    return level, float((error ** 2).mean()) - level


def main() -> None:
    truth = load_feature_table()
    lines = []
    for test in (False, True):
        preds = load_all_predictions(test=test)
        for h in HORIZONS:
            wide, models, _ = common_rows(preds, truth, h)
            for fold, part in wide.groupby("fold", sort=True):
                level_ref, rest_ref = split(part["y"], part[REFERENCE], part["asset"])
                loss_ref = (part["y"] - part[REFERENCE]) ** 2
                for m in models:
                    if m in ("baseline", REFERENCE):
                        continue
                    level, rest = split(part["y"], part[m], part["asset"])
                    daily = (loss_ref - (part["y"] - part[m]) ** 2).groupby(part["day"]).mean()
                    lines.append({
                        "horizon": h, "fold": fold, "month": MONTH[str(fold)], "rows": len(part), "days": len(daily),
                        "model": m, "rmse_ridge": np.sqrt(level_ref + rest_ref), "rmse_model": np.sqrt(level + rest),
                        "rmse_gap": np.sqrt(level_ref + rest_ref) - np.sqrt(level + rest),
                        "days_model_better": int((daily > 0).sum()),
                        "mse_gap": (level_ref + rest_ref) - (level + rest),
                        "level_part": level_ref - level, "rest_part": rest_ref - rest,
                    })
    table = pd.DataFrame(lines)
    assert np.allclose(table["mse_gap"], table["level_part"] + table["rest_part"])
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)
    for m in sorted(table["model"].unique()):
        part = table[table["model"] == m]
        gap = part.pivot(index="month", columns="horizon", values="rmse_gap").reindex(MONTH.values()).round(4)
        won = part.pivot(index="month", columns="horizon", values="days_model_better").reindex(MONTH.values())
        days = part.pivot(index="month", columns="horizon", values="days").reindex(MONTH.values())
        print(f"\n{m}: RMSE of Ridge minus RMSE of {m}  |  days on which {m} is better")
        print(gap.join(won.astype("Int64").astype(str).add("/").add(days.astype("Int64").astype(str)), rsuffix=" days").to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
