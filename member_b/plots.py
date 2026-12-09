"""Role B: regularization-path and coefficient plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c2c2c2"
N_HIGHLIGHT = 6

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _select(table: pd.DataFrame, model, setup, horizon, fold, scope) -> pd.DataFrame:
    mask = ((table["model"] == model) & (table["setup"] == setup) & (table["horizon"] == horizon)
            & (table["fold"] == fold) & (table["scope"] == scope))
    return table[mask & ~table["feature"].str.startswith("asset=")]


def plot_regularization_path(paths: pd.DataFrame, coefs: pd.DataFrame, out: Path | str, *,
                             model="lasso", setup="pooled", horizon=15, fold="4", scope="ALL"):
    """Top: standardized coefficients against alpha. Bottom: inner-validation RMSE.

    The six features with the largest coefficients at the chosen alpha are
    coloured and labelled; the rest are drawn in grey.
    """
    path = _select(paths, model, setup, horizon, fold, scope)
    chosen = _select(coefs, model, setup, horizon, fold, scope)
    alpha_star = chosen["alpha"].iloc[0]
    top = chosen.reindex(chosen["coef"].abs().sort_values(ascending=False).index)["feature"]
    top = list(top.head(N_HIGHLIGHT))
    wide = path.pivot(index="alpha", columns="feature", values="coef").sort_index()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    for feat in wide.columns:
        if feat not in top:
            ax1.plot(wide.index, wide[feat], color=MUTED, lw=1, zorder=1)
    for i, feat in enumerate(top):
        ax1.plot(wide.index, wide[feat], color=SERIES[i], lw=2, zorder=2, label=feat)
    ax1.axvline(alpha_star, color=INK_2, lw=1, ls="--")
    ax1.axhline(0, color=AXIS, lw=1)
    ax1.set_xscale("log")
    ax1.set_ylabel("Standardized coefficient")
    ax1.set_title(f"{model.capitalize()} regularization path: {setup}, H={horizon}, fold {fold}"
                  + ("" if scope == "ALL" else f", {scope}"))
    ax1.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), labelcolor=INK_2)

    rmse = path.groupby("alpha")["inner_rmse"].first().sort_index()
    ax2.plot(rmse.index, rmse.values, color=SERIES[0], lw=2, marker="o", ms=4)
    ax2.axvline(alpha_star, color=INK_2, lw=1, ls="--")
    ax2.annotate(f"chosen alpha = {alpha_star:.2g}", (alpha_star, rmse.max()),
                 xytext=(5, -2), textcoords="offset points", va="top", fontsize=8, color=INK_2)
    ax2.set_ylabel("Inner-validation RMSE")
    ax2.set_xlabel("Regularization strength alpha (log scale); stronger penalty to the right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_coefficients(coefs: pd.DataFrame, out: Path | str, *, setup="pooled", horizon=15,
                      fold="4", scope="ALL"):
    """Ridge and Lasso coefficients side by side, features sorted by Lasso size."""
    lasso = _select(coefs, "lasso", setup, horizon, fold, scope).set_index("feature")["coef"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, max(5.2, 0.2 * len(lasso) + 1.2)), sharey=True)
    order = lasso.abs().sort_values().index
    for ax, model in zip(axes, ("ridge", "lasso")):
        c = _select(coefs, model, setup, horizon, fold, scope).set_index("feature")["coef"]
        c = c.reindex(order)
        ax.barh(range(len(c)), c.values, color=SERIES[0], height=0.62)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(range(len(c)), c.index, fontsize=7.5)
        ax.set_ylim(-0.7, len(c) - 0.3)
        ax.grid(axis="y", visible=False)
        ax.set_title(model.capitalize())
        ax.set_xlabel("Standardized coefficient")
    fig.suptitle(f"Final coefficients: {setup}, H={horizon}, fold {fold}"
                 + ("" if scope == "ALL" else f", {scope}"), x=0.02, ha="left", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
