"""Part 4: compare every model's forecasts on the same rows.

Run from the repo root (about 2 minutes):

    python -m member_b.compare                         validation folds 1 to 4
    python -m member_b.compare --test                  the July test (forecasts in final_test/preds)
    python -m member_b.compare --extra some/folder     (also include these files, any variant)

Reads every member_*/preds/*_pooled_main_H*.parquet file, keeps validation folds
1 to 4, and for each horizon keeps the common rows: the (asset, timestamp) rows
for which every model has a forecast. Targets and the baseline come from the
shared feature table. All numbers come from member_b.metrics.

With --test the forecasts come from final_test/preds (fold "test", made by
final_test/run_test_fold.py) and the output goes to member_b/comparison_test/.

Writes to member_b/comparison/:
    rows.csv        rows per model and common rows
    overall.csv     every metric, per horizon and model (baseline included)
    by_fold.csv, by_asset.csv, by_time.csv, by_regime.csv    RMSE and R2 in each slice
    dm_pairwise.csv Diebold-Mariano t-statistics between every pair of models
    error_corr.csv  correlation between the models' forecast errors
    figures/        rmse_by_horizon.png, r2_by_asset.png, rmse_by_time.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from member_b.feature_table import load_feature_table
from member_b.metrics import baseline_log_rv, dm_test, regression_metrics
from member_b.pred_io import load_predictions

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "comparison"
OUT_TEST = Path(__file__).resolve().parent / "comparison_test"
TEST_PREDS = REPO / "final_test" / "preds"
SPLIT_LABEL = "Validation"  # set to "July test" by --test; used in the figure labels
HORIZONS = (5, 15, 30)
VALIDATION_FOLDS = ("1", "2", "3", "4")
MODEL_ORDER = ["baseline", "ridge", "lasso", "pls", "rf", "xgb", "mlp"]
LABELS = {"baseline": "Baseline", "ridge": "Ridge", "lasso": "Lasso", "pls": "PLS",
          "rf": "Random Forest", "xgb": "XGBoost", "mlp": "MLP"}
KEY = ["asset", "timestamp"]
# minute_of_session: 0 is 9:30. The first forecast of a day is at 9:59 (minute 29).
TIME_BUCKETS = [("Open (to 10:30)", 0, 60), ("Midday (10:30 to 15:00)", 60, 330),
                ("Close (from 15:00)", 330, 390)]
REGIMES = ["Low-volatility stocks", "Medium", "High-volatility stocks"]


def load_all_predictions(extra_dirs=(), test=False) -> pd.DataFrame:
    """Main-variant pooled predictions from every member folder, validation folds only.

    Files in extra_dirs are added whatever their variant. Use this for a model that
    is not in a member_*/preds folder or was not trained on the shared 45 features.
    With test=True: the July test forecasts in final_test/preds instead.
    """
    if test:
        preds = load_predictions(TEST_PREDS)
        return preds[(preds["setup"] == "pooled") & (preds["variant"] == "main") & (preds["fold"] == "test")]
    parts = [load_predictions(d) for d in sorted(REPO.glob("member_*/preds")) if any(d.iterdir())]
    preds = pd.concat(parts, ignore_index=True)
    preds = preds[preds["variant"] == "main"]
    for d in extra_dirs:
        extra = load_predictions(d)
        print(f"extra: {d}: {sorted(extra['model'].unique())}, variant {sorted(extra['variant'].unique())}")
        preds = pd.concat([preds, extra], ignore_index=True)
    return preds[(preds["setup"] == "pooled") & preds["fold"].isin(VALIDATION_FOLDS)]


def common_rows(preds: pd.DataFrame, truth: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, list, dict]:
    """One row per (asset, timestamp) with y, every model's forecast and the baseline's."""
    part = preds[preds["horizon"] == horizon]
    wide = part.pivot(index=KEY + ["fold"], columns="model", values="y_pred")
    counts = wide.notna().sum().to_dict()
    wide = wide.dropna().reset_index()
    models = [m for m in MODEL_ORDER if m in wide.columns]
    t = truth[KEY + ["minute_of_session"]].assign(
        y=truth[f"y_{horizon}"], baseline=baseline_log_rv(truth, horizon))
    wide = wide.merge(t, on=KEY, how="left", validate="one_to_one")
    assert wide[["y", "baseline"]].notna().all().all(), "a common row has no target or baseline"
    wide["day"] = wide["timestamp"].dt.normalize()
    return wide, ["baseline"] + models, counts


def slice_table(wide, models, by, horizon) -> pd.DataFrame:
    rows = []
    for value, part in wide.groupby(by, observed=True, sort=False):
        for m in models:
            met = regression_metrics(part["y"], part[m], part["baseline"])
            rows.append({"horizon": horizon, by: value, "model": m, "rows": met["n"],
                         "rmse": met["rmse"], "r2_vs_baseline": met["r2_vs_baseline"], "bias": met["bias"]})
    return pd.DataFrame(rows)


def add_slices(wide: pd.DataFrame) -> pd.DataFrame:
    wide = wide.copy()
    wide["time_of_day"] = pd.cut(wide["minute_of_session"], [b[1] for b in TIME_BUCKETS] + [390],
                                 labels=[b[0] for b in TIME_BUCKETS], right=False)
    level = wide.groupby("asset")["y"].mean().sort_values()
    groups = np.array_split(level.index.to_numpy(), 3)  # terciles of the stock's mean log volatility
    regime = {a: REGIMES[i] for i, g in enumerate(groups) for a in g}
    wide["regime"] = pd.Categorical(wide["asset"].map(regime), REGIMES, ordered=True)
    return wide.sort_values(["regime", "time_of_day"])


def compare_horizon(preds, truth, horizon):
    wide, models, counts = common_rows(preds, truth, horizon)
    wide = add_slices(wide)
    fitted = models[1:]
    overall = []
    best = min(fitted, key=lambda m: ((wide["y"] - wide[m]) ** 2).mean())
    for m in models:
        met = regression_metrics(wide["y"], wide[m], wide["baseline"], asset=wide["asset"], day=wide["day"])
        met["dm_t_vs_best"] = (np.nan if m == best else dm_test(
            (wide["y"] - wide[m]) ** 2, (wide["y"] - wide[best]) ** 2, wide["day"])["t"])
        overall.append({"horizon": horizon, "model": m, **met})
    pairs = [{"horizon": horizon, "model_a": a, "model_b": b,
              **dm_test((wide["y"] - wide[a]) ** 2, (wide["y"] - wide[b]) ** 2, wide["day"])}
             for a in models for b in models if a != b]
    errors = pd.DataFrame({m: wide["y"] - wide[m] for m in models})
    corr = errors.corr().rename_axis("model_a").reset_index().melt(
        "model_a", var_name="model_b", value_name="error_corr").assign(horizon=horizon)
    rows = [{"horizon": horizon, "model": m, "rows": int(counts[m])} for m in fitted]
    rows.append({"horizon": horizon, "model": "common", "rows": len(wide)})
    return {"overall": pd.DataFrame(overall), "dm_pairwise": pd.DataFrame(pairs), "error_corr": corr,
            "rows": pd.DataFrame(rows),
            "by_fold": slice_table(wide, models, "fold", horizon),
            "by_asset": slice_table(wide, models, "asset", horizon),
            "by_time": slice_table(wide, models, "time_of_day", horizon),
            "by_regime": slice_table(wide, models, "regime", horizon),
            "regimes": wide[["asset", "regime"]].drop_duplicates().assign(horizon=horizon)}


# ------------------------------------------------------------------ figures
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"baseline": "#8a8a8a", "ridge": "#257de0", "lasso": "#00b894", "pls": "#f2a600",
          "rf": "#008a17", "xgb": "#f47230", "mlp": "#ee7fac"}
MARKERS = {"baseline": "X", "ridge": "o", "lasso": "s", "pls": "D", "rf": "P", "xgb": "^", "mlp": "v"}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left"})


def plot_rmse_by_horizon(overall, out):
    """One panel per horizon: RMSE of each fitted model with its day-bootstrap 95% interval."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1))
    for ax, h in zip(axes, HORIZONS):
        part = overall[(overall["horizon"] == h) & (overall["model"] != "baseline")].reset_index(drop=True)
        base = overall[(overall["horizon"] == h) & (overall["model"] == "baseline")]["rmse"].iloc[0]
        y = np.arange(len(part))[::-1]
        ax.errorbar(part["rmse"], y, xerr=[part["rmse"] - part["rmse_ci_low"], part["rmse_ci_high"] - part["rmse"]],
                    fmt="o", color=COLORS["ridge"], ecolor=AXIS, elinewidth=2, ms=6, capsize=0)
        for yi, v in zip(y, part["rmse"]):
            ax.annotate(f"{v:.4f}", (v, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_yticks(y, [LABELS[m] for m in part["model"]])
        ax.set_ylim(-0.6, len(part) - 0.3)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"H = {h} min")
        ax.set_xlabel(f"{SPLIT_LABEL} RMSE (baseline {base:.3f})")
        ax.margins(x=0.08)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_r2_by_asset(by_asset, out, horizon=15):
    part = by_asset[(by_asset["horizon"] == horizon) & (by_asset["model"] != "baseline")]
    order = part.groupby("asset")["r2_vs_baseline"].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for m in [m for m in MODEL_ORDER if m in set(part["model"])]:
        s = part[part["model"] == m].set_index("asset")["r2_vs_baseline"].reindex(order)
        ax.scatter(s.values, range(len(s)), color=COLORS[m], marker=MARKERS[m], s=34, label=LABELS[m],
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel(f"Out-of-sample R² against the baseline, H = {horizon} min")
    ax.set_title("Gain over the baseline by stock")
    ax.legend(frameon=False, ncol=1, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_rmse_by_time(by_time, out):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=False)
    buckets = [b[0] for b in TIME_BUCKETS]
    for ax, h in zip(axes, HORIZONS):
        part = by_time[by_time["horizon"] == h]
        for m in [m for m in MODEL_ORDER if m in set(part["model"])]:
            s = part[part["model"] == m].set_index("time_of_day")["rmse"].reindex(buckets)
            ax.plot(range(3), s.values, color=COLORS[m], marker=MARKERS[m], ms=5, lw=1.5, label=LABELS[m])
        ax.set_xticks(range(3), ["Open", "Midday", "Close"])
        ax.set_title(f"H = {h} min")
        ax.set_ylabel(f"{SPLIT_LABEL} RMSE")
    # one legend for the whole figure: a model can be missing at one horizon
    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    order = [LABELS[m] for m in MODEL_ORDER if LABELS[m] in handles]
    fig.legend([handles[k] for k in order], order, frameon=False, fontsize=8, ncol=len(order),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--extra", action="append", default=[], metavar="DIR",
                        help="folder of extra prediction files to include, any variant (repeatable)")
    parser.add_argument("--test", action="store_true",
                        help="compare the July test forecasts in final_test/preds; writes to comparison_test/")
    args = parser.parse_args()
    global OUT, SPLIT_LABEL
    if args.test:
        OUT, SPLIT_LABEL = OUT_TEST, "July test"
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    preds = load_all_predictions(args.extra, test=args.test)
    print("models:", sorted(preds["model"].unique()))
    truth = load_feature_table()
    results = [compare_horizon(preds, truth, h) for h in HORIZONS]
    tables = {name: pd.concat([r[name] for r in results], ignore_index=True) for name in results[0]}
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    plot_rmse_by_horizon(tables["overall"], OUT / "figures" / "rmse_by_horizon.png")
    plot_r2_by_asset(tables["by_asset"], OUT / "figures" / "r2_by_asset.png")
    plot_rmse_by_time(tables["by_time"], OUT / "figures" / "rmse_by_time.png")
    cols = ["horizon", "model", "n", "rmse", "rmse_ci_low", "rmse_ci_high", "mae", "r2_vs_baseline",
            "qlike", "rank_corr", "rank_corr_within_asset", "bias", "dm_t_vs_baseline", "dm_t_vs_best"]
    print(tables["rows"].to_string(index=False))
    print(tables["overall"][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
