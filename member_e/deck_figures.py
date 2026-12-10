"""Figures for the Member E slides (member_e/figures/), drawn from files the pipeline already wrote.

    uv run python -m member_e.deck_figures --comparison-dir member_b

Inputs:
- results/k_path.csv, results/hyperparameters.csv: Stage 1 (main run, main's own rows)
- results/fig_variance_explained.csv: Stage 1, H = 15, fold 4 training fit
- results/stage2/ladder.csv and results/stage2/preds/: Stage 2 (variant common rows)
- <comparison-dir>/comparison/overall.csv and <comparison-dir>/comparison_test/overall.csv: the team comparison
  (validation and July test, six models on the same rows), written by member_b/merge_results.py on main
- the shared feature table (y_15, log_rv_15) for errors and the baseline

Nothing is refit; no number here is chosen on validation or test data. Prints the numbers behind each figure.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from member_b.metrics import baseline_log_rv, dm_test
from member_e.pipeline import COLORS, GRID, INK, INK2, _style

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
TOL = 0.001
FOMC_DAYS = ["2021-03-17", "2021-04-28", "2021-06-16"]  # validation FOMC statement days (report/fomc.md)
MODELS6 = ["ridge", "lasso", "pls", "rf", "xgb", "mlp"]


def practical_k(path: pd.DataFrame, hyper: pd.DataFrame, H: int) -> dict:
    """Smallest k whose mean inner-holdout RMSE (folds 1-4) is within TOL of OLS's mean inner-holdout RMSE."""
    ols = hyper[(hyper.horizon == H) & (hyper.model == "pcr")].inner_rmse_ols.mean()
    out = {"ols": ols}
    for m, kmax in (("pls", 30), ("pcr", 45)):
        mean = path[(path.horizon == H) & (path.model == m) & (path.k <= kmax)].groupby("k").inner_rmse.mean()
        out[m] = int(mean[mean <= ols + TOL].index.min())
        out[m + "_curve"] = mean
    return out


def fig_rmse_vs_k(path, hyper):
    pk = practical_k(path, hyper, 15)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    _style(ax)
    ax.axhspan(pk["ols"], pk["ols"] + TOL, color=COLORS["ols"], alpha=0.12, linewidth=0,
               label=f"within {TOL} of OLS")
    ax.axhline(pk["ols"], color=COLORS["ols"], linestyle="--", linewidth=1.2, label="OLS (all 45 features)")
    for m in ("pls", "pcr"):
        c = pk[m + "_curve"]
        ax.plot(c.index, c.values, color=COLORS[m], linewidth=2.2, label=m.upper())
        k = pk[m]
        ax.plot([k], [c.loc[k]], "o", color=COLORS[m], markersize=8, zorder=5)
        ax.annotate(f"{m.upper()}: k = {k}", (k, c.loc[k]), xytext=(8, 16), textcoords="offset points",
                    color=COLORS[m], fontsize=11, fontweight="bold")
    ax.set_ylim(pk["ols"] - 0.003, 0.345)
    ax.set_xlim(0, 46)
    ax.set_xlabel("number of components k", color=INK2, fontsize=10)
    ax.set_ylabel("inner-holdout RMSE (mean over folds 1-4)", color=INK2, fontsize=10)
    ax.set_title("H = 15 min, main run (45 features): practical k = first k inside the band", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "pls_pcr_rmse_vs_k_H15.png", dpi=200)
    plt.close(fig)


def fig_y_share(comp):
    comp = comp[comp.component <= 30]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    _style(ax)
    ax.plot(comp.component, comp.pls_y_share, "o-", color=COLORS["pls"], markersize=4.5, linewidth=1.6,
            label="PLS component")
    ax.plot(comp.component, comp.pca_y_share, "o-", color=COLORS["pcr"], markersize=4.5, linewidth=1.6,
            label="PCA component")
    for pc in (11, 12):
        v = comp.loc[comp.component == pc, "pca_y_share"].item()
        ax.annotate(f"PC{pc}", (pc, v), xytext=(6, 6 if pc == 11 else -14), textcoords="offset points",
                    color=COLORS["pcr"], fontsize=10, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlabel("component", color=INK2, fontsize=10)
    ax.set_ylabel("share of target variance explained (log scale)", color=INK2, fontsize=10)
    ax.set_title("H = 15 min, fold 4 training fit: target variance explained by each component", color=INK,
                 fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "pls_pcr_y_variance_per_component.png", dpi=200)
    plt.close(fig)
    return comp.set_index("component").loc[[1, 2, 3, 11, 12], ["pca_x_share", "pca_y_share"]]


def model_gaps(path):
    d = pd.read_csv(path)
    d = d[d.model.isin(MODELS6)]
    out = {}
    for H, g in d.groupby("horizon"):
        r = g.set_index("model").rmse
        out[int(H)] = (r.max() - r.min(), r.idxmax(), r.idxmin(), int(g.n.iloc[0]))
    return out


def fig_features_vs_models(ladder, val_gap, test_gap):
    L = ladder[ladder.model == "pls"].set_index(["horizon", "variant", "vs"]).delta_rmse
    gain = {H: -L[(H, "hist_cal", "main")] for H in (5, 15, 30)}
    hist15, cal15 = -L[(15, "hist", "main")], -L[(15, "hist_cal", "hist")]
    Hs = [5, 15, 30]
    x = np.arange(3)
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    _style(ax)
    feat_c, val_c, test_c = COLORS["pls"], "#9a9a9a", "#4d4d4d"
    for i, H in enumerate(Hs):
        if H == 15:
            ax.bar(x[i] - w, hist15, w, color=feat_c, label="New features: previous-day volatility")
            ax.bar(x[i] - w, cal15, w, bottom=hist15, color="#9cc3f0", label="New features: calendar (on top)")
        else:
            ax.bar(x[i] - w, gain[H], w, color=feat_c)
    ax.bar(x, [val_gap[H][0] for H in Hs], w, color=val_c, label="Largest gap between model classes, validation")
    ax.bar(x + w, [test_gap[H][0] for H in Hs], w, color=test_c, label="Largest gap between model classes, July test")
    for i, H in enumerate(Hs):
        for dx, v in ((-w, gain[H]), (0, val_gap[H][0]), (w, test_gap[H][0])):
            ax.text(x[i] + dx, v + 0.0003, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, [f"H = {H} min" for H in Hs])
    ax.set_ylabel("RMSE difference (log volatility)", color=INK2, fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_ylim(0, max(gain.values()) * 1.25)
    ax.set_title("New features (PLS hist_cal vs main) against the spread between the six models", color=INK,
                 fontsize=11)
    fig.text(0.01, 0.01, "Feature gain: variant's common rows (0.5-0.7% fewer), validation folds 1-4, not tested on "
             "July.\nModel gaps: max minus min RMSE of Ridge, Lasso, PLS, RF, XGBoost and MLP on the main rows "
             "(validation folds 1-4; July test).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "features_vs_model_class.png", dpi=200)
    plt.close(fig)
    return gain, hist15, cal15


def load_errors(H=15):
    """Validation rows of the Stage 2 common set with y, the baseline and the PLS variant forecasts."""
    from member_b.feature_table import load_feature_table
    ft = load_feature_table()[["asset", "timestamp", f"y_{H}", f"log_rv_{H}"]]
    pdir = RES / "stage2" / "preds"
    df = None
    for v in ("main_common", "tod", "tod_close", "cal", "hist_cal"):
        p = pd.read_parquet(pdir / f"E_pls_pooled_{v}_H{H}.parquet")[["asset", "timestamp", "y_pred"]]
        p = p.rename(columns={"y_pred": v})
        df = p if df is None else df.merge(p, on=["asset", "timestamp"], how="inner", validate="1:1")
    n = len(df)
    df = df.merge(ft, on=["asset", "timestamp"], how="left", validate="1:1")
    assert len(df) == n and df[f"y_{H}"].notna().all() and df[f"log_rv_{H}"].notna().all()
    df["baseline"] = baseline_log_rv(df, H)
    df["y"] = df[f"y_{H}"]
    df["day"] = df.timestamp.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    return df


def fig_dm(df):
    sq = {v: (df.y - df[v]) ** 2 for v in ("tod", "tod_close", "cal")}
    pairs = [("tod_close", "tod", "(a) + closing-auction overlap: tod_close vs tod"),
             ("cal", "tod_close", "(b) + FOMC flags: cal vs tod_close")]
    fomc = pd.to_datetime(FOMC_DAYS)
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True)
    out = {}
    for ax, (a, b, title) in zip(axes, pairs):
        _style(ax)
        d = (sq[a] - sq[b]).groupby(df.day).mean()
        t = dm_test(sq[a], sq[b], df.day)
        out[a] = (t, int((d < 0).sum()), len(d), d.loc[d.index.isin(fomc)])
        colors = [COLORS["pcr"] if day in set(fomc) else COLORS["pls"] for day in d.index]
        ax.bar(np.arange(len(d)), d.values, color=colors, width=0.8)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(f"{title}   DM t = {t['t']:.1f}; lower on {int((d < 0).sum())} of {len(d)} days",
                     color=INK, fontsize=10, loc="left")
        ax.set_ylabel("daily mean\nsq.-error difference", color=INK2, fontsize=9)
        if a == "cal":
            for i, day in enumerate(d.index):
                if day in set(fomc):
                    right = i > len(d) * 0.7
                    ax.annotate(f"FOMC {day:%d %b}: {d.iloc[i]:+.4f}", (i, min(d.iloc[i] / 2, -0.006)),
                                xytext=(-8 if right else 8, 0), textcoords="offset points",
                                ha="right" if right else "left", va="center", color=COLORS["pcr"], fontsize=8.5)
    ticks = np.arange(0, len(d), 10)
    axes[1].set_xticks(ticks, [f"{d.index[i]:%d %b}" for i in ticks])
    axes[1].set_xlabel("validation trading day (86 days, March-June 2021); orange = FOMC statement day",
                       color=INK2, fontsize=9)
    fig.suptitle("PLS, H = 15 min: per-day loss difference, variant minus previous rung (negative = better)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "dm_close_vs_fomc_H15.png", dpi=200)
    plt.close(fig)
    return out


def fig_bias(df):
    # forecast time = timestamp of the row (the forecast is made at the end of that minute), New York time
    ts = df.timestamp.dt.tz_convert("America/New_York")
    mins = ts.dt.hour * 60 + ts.dt.minute
    slot = (mins // 30) * 30
    lab = {s: f"{s // 60:02d}:{s % 60:02d}" for s in sorted(slot.unique())}
    series = {"PLS main (45 features)": df.y - df.main_common, "PLS hist_cal (variant)": df.y - df.hist_cal,
              "Baseline": df.y - df.baseline}
    cols = {"PLS main (45 features)": COLORS["pls"], "PLS hist_cal (variant)": "#9cc3f0", "Baseline": "#9a9a9a"}
    tab = pd.DataFrame({k: v.groupby(slot).mean() for k, v in series.items()})
    tab["rows"] = slot.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    _style(ax)
    x = np.arange(len(tab))
    w = 0.27
    for i, k in enumerate(series):
        ax.bar(x + (i - 1) * w, tab[k].values, w, color=cols[k], label=k)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(x, [lab[s] for s in tab.index])
    ax.set_xlabel("half hour in which the forecast is made (New York time)", color=INK2, fontsize=10)
    ax.set_ylabel("mean error y - forecast\n(positive = forecast too low)", color=INK2, fontsize=10)
    ax.set_title("H = 15 min, validation folds 1-4, variant's common rows: bias by time of day", color=INK,
                 fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "bias_by_halfhour_H15.png", dpi=200)
    plt.close(fig)
    tab.index = [lab[s] for s in tab.index]
    return tab


def fig_rank_corr(path, H=15):
    d = pd.read_csv(path)
    d = d[d.horizon == H].set_index("model").loc[["baseline", *MODELS6]]
    names = {"baseline": "Baseline", "ridge": "Ridge", "lasso": "Lasso", "pls": "PLS", "rf": "RF", "xgb": "XGBoost",
             "mlp": "MLP"}
    x = np.arange(len(d))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    _style(ax)
    ax.bar(x - w / 2, d.rank_corr, w, color="#9a9a9a", label="pooled over all stocks")
    ax.bar(x + w / 2, d.rank_corr_within_asset, w, color=COLORS["pls"], label="within each stock, averaged")
    for i, (a, b) in enumerate(zip(d.rank_corr, d.rank_corr_within_asset)):
        ax.text(i - w / 2, a + 0.005, f"{a:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.text(i + w / 2, b + 0.005, f"{b:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, [names[m] for m in d.index])
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("Spearman rank correlation", color=INK2, fontsize=10)
    ax.set_title(f"H = {H} min, validation folds 1-4: rank correlation, pooled vs within stock", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / f"rank_corr_pooled_vs_within_H{H}.png", dpi=200)
    plt.close(fig)
    return d[["rank_corr", "rank_corr_within_asset"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison-dir", default="member_b",
                    help="folder holding comparison/overall.csv and comparison_test/overall.csv")
    a = ap.parse_args()
    path, hyper = pd.read_csv(RES / "k_path.csv"), pd.read_csv(RES / "hyperparameters.csv")
    print("practical k, main run (Stage 1 rows; PLS grid 1-30, PCR 1-45):")
    for H in (5, 15, 30):
        pk = practical_k(path, hyper, H)
        print(f"  H={H}: PLS {pk['pls']}, PCR {pk['pcr']}  (OLS inner RMSE {pk['ols']:.4f})")
    fig_rmse_vs_k(path, hyper)
    print("PCA x/y shares, H=15 fold 4:\n", fig_y_share(pd.read_csv(RES / "fig_variance_explained.csv")).round(4))
    cdir = Path(a.comparison_dir)
    vg, tg = model_gaps(cdir / "comparison" / "overall.csv"), model_gaps(cdir / "comparison_test" / "overall.csv")
    gain, h15, c15 = fig_features_vs_models(pd.read_csv(RES / "stage2" / "ladder.csv"), vg, tg)
    print("figure 3:")
    for H in (5, 15, 30):
        print(f"  H={H}: feature gain {gain[H]:.4f} | validation gap {vg[H][0]:.4f} ({vg[H][1]}-{vg[H][2]}, n {vg[H][3]})"
              f" | July gap {tg[H][0]:.4f} ({tg[H][1]}-{tg[H][2]}, n {tg[H][3]})")
    print(f"  H=15 split: history {h15:.4f} ({h15 / gain[15]:.0%}), calendar {c15:.4f}")
    print("rank correlation H=15:\n", fig_rank_corr(cdir / "comparison" / "overall.csv").round(3).to_string())
    df = load_errors(15)
    print(f"common validation rows H=15: {len(df):,}, days {df.day.nunique()}")
    for k, (t, neg, n, fdays) in fig_dm(df).items():
        print(f"  {k}: DM t {t['t']:.2f}, lower on {neg}/{n} days; FOMC-day diffs {fdays.round(4).to_dict()}")
    print("bias by half hour:\n", fig_bias(df).round(4).to_string())


if __name__ == "__main__":
    main()
