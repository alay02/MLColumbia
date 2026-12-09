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
Each model row also carries the baseline's RMSE and QLIKE on that model's rows
(baseline_rmse, baseline_qlike); the standalone baseline row uses all of the
baseline's own rows, so its raw numbers are not on the same rows as the models.

A second table (pairwise_dm) tests, per split and horizon, every model against
the model with the lowest RMSE, with a Diebold-Mariano test on the rows both
models predicted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import numpy as np

from member_b.metrics import dm_test, qlike_loss, regression_metrics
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

    scored["day"] = scored["timestamp"].dt.date

    rows = []
    for keys, part in scored.groupby(GROUP + ["split"]):
        has_base = part["y_base"].notna().all()
        y_base = part["y_base"] if has_base else None
        metrics = regression_metrics(part["y_true"], part["y_pred"], y_base,
                                     asset=part["asset"], day=part["day"])
        if has_base:
            base_err = part["y_true"] - part["y_base"]
            metrics["baseline_rmse"] = float(np.sqrt((base_err ** 2).mean()))
            metrics["baseline_qlike"] = float(qlike_loss(base_err).mean())
        rows.append(dict(zip(GROUP + ["split"], keys), n_assets=part["asset"].nunique(), **metrics))
    order = ["split", "horizon", "model", "setup", "variant"]
    return pd.DataFrame(rows).sort_values(order).reset_index(drop=True)


def pairwise_dm(preds: pd.DataFrame, targets: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Diebold-Mariano tests of every model against the lowest-RMSE model, per split and horizon.

    Only rows that both models predicted are used. Negative t: the other model
    has lower loss than the best one (only possible on the common rows).
    """
    scored = preds.merge(targets, on=["asset", "timestamp", "horizon"], how="left")
    scored["split"] = scored["fold"].where(scored["fold"].isin(["test", "loao"]), "validation")
    scored["e"] = scored["y_true"] - scored["y_pred"]
    scored["name"] = scored["model"] + "/" + scored["setup"] + "/" + scored["variant"]
    results = results.assign(name=results["model"] + "/" + results["setup"] + "/" + results["variant"])

    rows = []
    for (split, horizon), res in results.groupby(["split", "horizon"]):
        candidates = res[res["model"] != "baseline"]
        if candidates.empty:
            continue
        best = candidates.loc[candidates["rmse"].idxmin(), "name"]
        part = scored[(scored["split"] == split) & (scored["horizon"] == horizon)]
        wide = part.pivot_table(index=ROW_KEY, columns="name", values="e", aggfunc="first")
        day = wide.index.get_level_values("timestamp").date
        for other in res["name"]:
            if other == best:
                continue
            both = wide[[best, other]].notna().all(axis=1).to_numpy()
            e_other, e_best = wide.loc[both, other].to_numpy(), wide.loc[both, best].to_numpy()
            sq = dm_test(e_other ** 2, e_best ** 2, day[both])
            ql = dm_test(qlike_loss(e_other), qlike_loss(e_best), day[both])
            rows.append({"split": split, "horizon": horizon, "best": best, "other": other,
                         "n_common": int(both.sum()), "days": sq["days"],
                         "rmse_best": float(np.sqrt((e_best ** 2).mean())),
                         "rmse_other": float(np.sqrt((e_other ** 2).mean())),
                         "dm_t_sq": sq["t"], "dm_t_qlike": ql["t"]})
    return pd.DataFrame(rows)


MAIN_COLS = ["split", "horizon", "model", "setup", "variant", "n", "n_assets",
             "mae", "rmse", "rmse_ci_low", "rmse_ci_high", "baseline_rmse", "r2_vs_baseline",
             "qlike", "baseline_qlike", "rank_corr", "rank_corr_within_asset", "bias",
             "dm_t_vs_baseline", "dm_t_qlike_vs_baseline"]


def to_markdown(results: pd.DataFrame, cols=MAIN_COLS) -> str:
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

    preds, targets = load_predictions(args.preds), load_targets(args.targets)
    results = build_results(preds, targets)
    dm = pairwise_dm(preds, targets, results)
    out = Path(args.out)
    results.to_csv(out / "main_results.csv", index=False)
    (out / "main_results.md").write_text(to_markdown(results))
    dm.to_csv(out / "pairwise_dm.csv", index=False)
    (out / "pairwise_dm.md").write_text(to_markdown(dm, list(dm.columns)))
    print(to_markdown(results))
    print(to_markdown(dm, list(dm.columns)))


if __name__ == "__main__":
    main()
