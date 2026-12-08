"""Role B: merge every member's prediction files into the main results table.

Usage:
    python -m member_b.merge_results --preds member_b/outputs/preds \
        --targets member_b/outputs/targets.csv.gz --out member_b/outputs

The targets table needs asset, timestamp and y_5 / y_15 / y_30. For now it is
written by run_role_b.py; later it comes from Member A's base table.

Each model is scored on its own prediction rows across validation folds 1-4.
The baseline (model == "baseline") is restricted to the same rows before the
out-of-sample R2 is computed, so the comparison is like for like. The test
fold is reported separately and only if prediction files contain it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from member_b.metrics import regression_metrics
from member_b.pred_io import load_predictions, ny_timestamps

HERE = Path(__file__).resolve().parent
GROUP = ["model", "setup", "variant", "horizon"]
ROW_KEY = ["asset", "timestamp", "horizon", "fold"]


def load_targets(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    wide = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    wide["timestamp"] = ny_timestamps(wide["timestamp"])
    long = wide.melt(id_vars=["asset", "timestamp"], var_name="horizon", value_name="y_true")
    long["horizon"] = long["horizon"].str.replace("y_", "").astype(int)
    return long.dropna(subset=["y_true"])


def build_results(preds: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, setup, variant, horizon, split) with all metrics."""
    scored = preds.merge(targets, on=["asset", "timestamp", "horizon"], how="left")
    if scored["y_true"].isna().any():
        raise ValueError("some predictions have no matching target row")
    baseline = (scored[scored["model"] == "baseline"][ROW_KEY + ["y_pred"]]
                .rename(columns={"y_pred": "y_base"}))
    scored = scored.merge(baseline, on=ROW_KEY, how="left")
    scored["split"] = scored["fold"].where(scored["fold"].isin(["test", "loao"]), "validation")

    rows = []
    for keys, part in scored.groupby(GROUP + ["split"]):
        has_base = part["y_base"].notna().all()
        metrics = regression_metrics(part["y_true"], part["y_pred"],
                                     part["y_base"] if has_base else None)
        rows.append(dict(zip(GROUP + ["split"], keys), n_assets=part["asset"].nunique(), **metrics))
    order = ["split", "horizon", "model", "setup", "variant"]
    return pd.DataFrame(rows).sort_values(order).reset_index(drop=True)


def to_markdown(results: pd.DataFrame) -> str:
    cols = ["split", "horizon", "model", "setup", "variant", "n", "n_assets",
            "mae", "rmse", "r2_vs_baseline", "qlike", "rank_corr"]
    cols = [c for c in cols if c in results.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(" --- " for _ in cols) + "|"]
    for _, row in results[cols].iterrows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preds", default=str(HERE / "outputs" / "preds"))
    parser.add_argument("--targets", default=str(HERE / "outputs" / "targets.csv.gz"))
    parser.add_argument("--out", default=str(HERE / "outputs"))
    args = parser.parse_args()

    results = build_results(load_predictions(args.preds), load_targets(args.targets))
    out = Path(args.out)
    results.to_csv(out / "main_results.csv", index=False)
    (out / "main_results.md").write_text(to_markdown(results))
    print(to_markdown(results))


if __name__ == "__main__":
    main()
