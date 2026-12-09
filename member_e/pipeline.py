"""Member E (Ricky): PLS (main model) and PCR (comparison) under the team plan ("One Model per Person").

    uv run python -m member_e.pipeline --model both --horizons 5 15 30             # full main run
    uv run python -m member_e.pipeline --model both --horizons 5 15 30 --publish   # ... and write the hand-in files
    uv run python -m member_e.pipeline --horizons 15 --folds 1 --out member_e/results/timing   # timing check

Main result, per horizon H (5, 15, 30), one pooled model over all stocks, seed 42:
  inputs   exactly the 45 shared features (member_b.feature_table.FEATURES), nothing else
  rows     y_H and all 45 features present, no filling (y_H is already NaN on zero-volatility rows)
  folds    member_d.folds, folds 1-4 (validation March-June 2021). July and August are dropped right after the
           row counts are checked and never used.
  models   PLS: StandardScaler -> PLSRegression(scale=False)
           PCR: StandardScaler -> PCA -> OLS
  tuning   number of components k (PLS 1..30, PCR 1..45), chosen per horizon and fold by RMSE on the inner holdout
           (member_d.folds.inner_holdout_days: last 20% of the fold's training days). Scaler, PCA and PLS are
           fitted on the inner-fit rows only. Then everything is refitted on all training days with that k.
           The validation month is never used to choose.
  path     one fit per split scores every k: components are nested, so
             PCR: OLS on the first k principal-component scores
             PLS: beta_k = W[:, :k] @ solve(P[:, :k].T @ W[:, :k], q[:k])
           The official predictions come from a fresh sklearn fit with the chosen k; the run checks that they
           equal the path's predictions.
  OLS      ordinary least squares on all 45 (= k = 45 for both models) is recorded on the same rows as a
           reference row. It is a selectable candidate for PCR only (PCR grid 1-45), never for PLS.
           PCR grid widened from 1-30 to 1-45 because the chosen k sat at the upper edge in 7 of 12
           fold-horizon cases; PLS grid unchanged.

Outputs
  member_e/results/            summary.md, tables (CSV), PCR and PLS prediction files in results/preds/ (git-ignored)
  member_e/figures/            pls_pcr_rmse_vs_k.png, pls_w1_vs_p1.png, pls_pcr_variance_explained.png
  member_e/preds/              with --publish: E_pls_pooled_main_H{5,15,30}.parquet (the hand-in files)

Shared code used as is: member_b.feature_table (load_feature_table, FEATURES), member_b.metrics
(regression_metrics, baseline_log_rv), member_b.pred_io (save_predictions, validate_predictions),
member_b.linear_models (the pooled Ridge self-check), member_d.folds (folds, inner_holdout_days).
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import resource
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from member_b.feature_table import FEATURES, PRICE_VOL_FEATURES, load_feature_table
from member_b.metrics import baseline_log_rv, regression_metrics
from member_b.pred_io import save_predictions, validate_predictions
from member_d.folds import VALIDATION_FOLDS, folds, inner_holdout_days

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
FIGURES_DIR = HERE / "figures"
PUBLISH_DIR = HERE / "preds"

SEED = 42
HORIZONS = (5, 15, 30)
MODELS = ("pls", "pcr")
N_FEATURES = len(FEATURES)         # 45; k = 45 is OLS
PLS_K_MAX = 30                     # the plan: number of components about 1 to 30
PCR_K_MAX = 45                     # widened from 30: the chosen k sat at 30 in 7 of 12 fold-horizon cases.
                                   # k = 45 is OLS and is a selectable PCR candidate.
K_GRIDS = {"pls": tuple(range(1, PLS_K_MAX + 1)), "pcr": tuple(range(1, PCR_K_MAX + 1))}
PATH_KS = tuple(range(1, N_FEATURES + 1))  # every k is scored on the path; selection uses K_GRIDS[model]
GRID_NOTE = ("PCR grid widened from 1-30 to 1-45 because the chosen k sat at the upper edge in 7 of 12 "
             "fold-horizon cases; PLS grid unchanged.")
EXPECTED_ROWS = {5: 695_951, 15: 676_024, 30: 643_632}
# baseline on its own rows (folds 1-4, y_H and log_rv_H valid): member_b/results/main_results.md, exactly
EXPECTED_BASELINE_OWN = {5: (486_623, 0.5759), 15: (452_392, 0.3468), 30: (409_684, 0.2914)}
EXPECTED_RIDGE_RMSE = {5: 0.441, 15: 0.298, 30: 0.260}  # a rough sanity range only, not pass/fail
FIRST_DROPPED_DAY = "2021-07-01"   # July (test) and August (no fold): dropped, never used
MATCH_TOL = 1e-8                   # path vs fresh fit, and k = 45 vs OLS: max |diff| / std(y)
FIGURE_H, FIGURE_FOLD = 15, "4"
NOT_INPUTS = ("rv_fwd_", "y_", "target_valid_", "source_edge_unavailable")

assert len(FEATURES) == 45 and len(set(FEATURES)) == 45
assert not [f for f in FEATURES if f.startswith(NOT_INPUTS)], "a target or metadata column is in FEATURES"


# ---- the models and their component paths ---------------------------------------------------------------


def pls_path_coefs(pls: PLSRegression, ks) -> np.ndarray:
    """Coefficients (p x len(ks)) of the k-component PLS model, for every k, from one fit with >= max(ks) comps.

    beta_k = W_k (P_k' W_k)^-1 q_k, in the centered input space of the fit (pls._x_mean is subtracted first,
    the intercept is pls.intercept_ = mean of y, as in sklearn's predict). Needs scale=False.
    """
    W, P, q = pls.x_weights_, pls.x_loadings_, pls.y_loadings_[0]
    return np.column_stack([W[:, :k] @ np.linalg.solve(P[:, :k].T @ W[:, :k], q[:k]) for k in ks])


def pcr_path_coefs(pca: PCA, Xs: np.ndarray, y: np.ndarray, ks) -> np.ndarray:
    """Coefficients (p x len(ks)) of OLS on the first k principal-component scores, for every k.

    The scores of the fitting rows are centered and mutually orthogonal, so OLS on the first k columns is
    k separate one-variable regressions and the path is cumulative. Intercept = mean of y.
    """
    T = pca.transform(Xs)                       # (n x m) scores, centered on pca.mean_
    yc = y - y.mean()
    gamma = (T.T @ yc) / np.einsum("ij,ij->j", T, T)
    V = pca.components_.T                       # (p x m)
    return np.column_stack([V[:, :k] @ gamma[:k] for k in ks])


class PathFit:
    """Scaler plus PLS, PCR and OLS fitted once on one set of rows; predicts every k at once."""

    def __init__(self, X: np.ndarray, y: np.ndarray, models, ks=PATH_KS):
        self.models, self.ks = tuple(models), tuple(ks)
        assert self.ks[-1] == N_FEATURES, "the last path column must be k = 45 (OLS)"
        self.seconds = {}
        t = time.perf_counter()
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.y_mean = float(y.mean())
        scale_s = time.perf_counter() - t
        self.ols = LinearRegression().fit(Xs, y)
        self.coefs, self.centers, self.fits = {}, {}, {}
        for m in self.models:
            t = time.perf_counter()
            if m == "pls":
                fit = PLSRegression(n_components=N_FEATURES, scale=False).fit(Xs, y)
                self.coefs[m] = pls_path_coefs(fit, self.ks)
                self.centers[m] = fit._x_mean
                self.intercept_pls = float(np.ravel(fit.intercept_)[0])
            else:
                fit = PCA(n_components=N_FEATURES, svd_solver="full", random_state=SEED).fit(Xs)
                self.coefs[m] = pcr_path_coefs(fit, Xs, y, self.ks)
                self.centers[m] = fit.mean_
            self.fits[m] = fit
            self.seconds[m] = scale_s + time.perf_counter() - t
        del Xs

    def intercept(self, m):
        return self.intercept_pls if m == "pls" else self.y_mean

    def predict(self, X: np.ndarray) -> dict:
        """{model: (n x len(ks)) predictions, 'ols': (n,) predictions}."""
        Xs = self.scaler.transform(X)
        out = {m: (Xs - self.centers[m]) @ self.coefs[m] + self.intercept(m) for m in self.models}
        out["ols"] = self.ols.predict(Xs)
        return out


def fit_official(model: str, k: int, X: np.ndarray, y: np.ndarray):
    """A fresh sklearn fit with k components on all training rows; returns (predict function, seconds)."""
    t = time.perf_counter()
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    if model == "pls":
        est = PLSRegression(n_components=k, scale=False).fit(Xs, y)
        predict = lambda Z: np.ravel(est.predict(scaler.transform(Z)))
    else:
        pca = PCA(n_components=k, svd_solver="full", random_state=SEED).fit(Xs)
        ols = LinearRegression().fit(pca.transform(Xs), y)
        predict = lambda Z: ols.predict(pca.transform(scaler.transform(Z)))
    return predict, time.perf_counter() - t


def rmse(pred, y):
    e = pred - (y[:, None] if pred.ndim == 2 else y)
    return np.sqrt(np.mean(e ** 2, axis=0))


# ---- data ------------------------------------------------------------------------------------------------


def load_data(horizons):
    """Feature table with only the columns used here; row counts checked on the whole table, then July and
    August dropped."""
    df = load_feature_table()
    keep = ["asset", "timestamp", *FEATURES, *[f"y_{h}" for h in horizons], *[f"log_rv_{h}" for h in horizons]]
    df = df[list(dict.fromkeys(keep))]  # log_rv_H is also a feature; the only copy kept: the full table is released here
    counts = {}
    for h in horizons:
        counts[h] = int((df[f"y_{h}"].notna() & df[FEATURES].notna().all(axis=1)).sum())
    bad = {h: (counts[h], EXPECTED_ROWS[h]) for h in horizons if counts[h] != EXPECTED_ROWS[h]}
    if bad:
        raise SystemExit(f"usable row counts differ from the plan (found, expected): {bad}. Stopping.")
    df = df[df["timestamp"] < pd.Timestamp(FIRST_DROPPED_DAY, tz=df["timestamp"].dt.tz)].reset_index(drop=True)
    df["day"] = df["timestamp"].dt.normalize()
    return df, counts


# ---- one horizon -----------------------------------------------------------------------------------------


def run_horizon(df, H, models, fold_names, log):
    usable = (df[f"y_{H}"].notna() & df[FEATURES].notna().all(axis=1)).to_numpy()
    rows = df.loc[usable, ["asset", "timestamp", "day", f"y_{H}"]].reset_index(drop=True)
    rows["baseline"] = baseline_log_rv(df.loc[usable], H).to_numpy()
    X = df.loc[usable, FEATURES].to_numpy(dtype=np.float64)
    y = rows[f"y_{H}"].to_numpy(dtype=np.float64)
    if np.isnan(rows["baseline"]).any():
        raise SystemExit(f"H={H}: baseline missing on usable rows")
    ks = PATH_KS
    preds, hyper, path_rows, extra = [], [], [], {}

    for fold, train, val in folds(rows["timestamp"]):
        if fold not in fold_names:
            continue
        t_fold = time.perf_counter()
        days = rows.loc[train, "day"].to_numpy()
        fit_days, hold_days = inner_holdout_days(days)
        inner_fit = train & rows["day"].isin(fit_days).to_numpy()
        inner_hold = train & rows["day"].isin(hold_days).to_numpy()

        # search: one fit on the inner-fit rows scores every k on the inner holdout
        search = PathFit(X[inner_fit], y[inner_fit], models)
        p_hold = search.predict(X[inner_hold])
        # validation path: one fit on all training rows (figure and reference only, never used to choose)
        full = PathFit(X[train], y[train], models)
        p_val = full.predict(X[val])
        ols_hold, ols_val = rmse(p_hold["ols"], y[inner_hold]), rmse(p_val["ols"], y[val])
        sd = y[train].std()

        out = rows.loc[val, ["asset", "timestamp"]].copy()
        for m in models:
            hold_path, val_path = rmse(p_hold[m], y[inner_hold]), rmse(p_val[m], y[val])
            for k, a, b in zip(ks, hold_path, val_path):
                path_rows.append({"model": m, "horizon": H, "fold": fold, "k": k, "inner_rmse": a, "val_rmse": b})
            k_grid = K_GRIDS[m]
            assert ks[:len(k_grid)] == k_grid
            grid = np.asarray(hold_path[:len(k_grid)])
            j = int(np.argmin(grid))
            k_best = k_grid[j]
            predict, refit_s = fit_official(m, k_best, X[train], y[train])
            pred = predict(X[val])
            path_diff = float(np.max(np.abs(pred - p_val[m][:, j])) / sd)
            ols45_hold = float(np.max(np.abs(p_hold[m][:, -1] - p_hold["ols"])) / sd)
            ols45_val = float(np.max(np.abs(p_val[m][:, -1] - p_val["ols"])) / sd)
            out[m] = pred
            hyper.append({"model": m, "horizon": H, "fold": fold, "k_grid": f"1-{max(k_grid)}", "k": k_best, "inner_rmse": float(grid[j]),
                          "inner_rmse_ols": float(ols_hold), "val_rmse": float(rmse(pred, y[val])),
                          "train_rows": int(train.sum()), "inner_fit_rows": int(inner_fit.sum()),
                          "inner_holdout_rows": int(inner_hold.sum()), "val_rows": int(val.sum()),
                          "train_days": len(set(days)), "holdout_days": len(hold_days),
                          "search_fit_s": search.seconds[m], "refit_s": refit_s,
                          "refit_vs_path_maxdiff": path_diff,
                          "k45_vs_ols_maxdiff_holdout": ols45_hold, "k45_vs_ols_maxdiff_val": ols45_val})
            log(f"  H={H} fold {fold} {m.upper()}: k={k_best:2d}  inner RMSE {grid[j]:.4f} (OLS {ols_hold:.4f})  "
                f"val RMSE {rmse(pred, y[val]):.4f}  search {search.seconds[m]:.1f}s refit {refit_s:.1f}s  "
                f"refit-vs-path {path_diff:.1e}  k45-vs-OLS {max(ols45_hold, ols45_val):.1e}")
        out["ols"] = p_val["ols"]
        out["baseline"] = rows.loc[val, "baseline"].to_numpy()
        out["y"] = y[val]
        out["day"] = rows.loc[val, "day"].to_numpy()
        out["fold"] = fold
        preds.append(out)
        if H == FIGURE_H and fold == FIGURE_FOLD:
            extra = figure_data(full, X[train], y[train], models)
        log(f"  H={H} fold {fold}: {time.perf_counter() - t_fold:.1f}s, train {int(train.sum()):,} rows, "
            f"val {int(val.sum()):,}, peak RSS {peak_gb():.2f} GB")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(hyper), pd.DataFrame(path_rows), extra


def figure_data(full: PathFit, X, y, models):
    """PLS w1/p1 and the X- and y-variance explained per component (PLS and PCA), on the full-training fit."""
    if not set(models) >= {"pls", "pcr"}:
        return {}
    Xs = full.scaler.transform(X)
    Xc_ss = float(((Xs - Xs.mean(axis=0)) ** 2).sum())
    yc = y - y.mean()
    y_ss = float(yc @ yc)
    pls, pca = full.fits["pls"], full.fits["pcr"]
    T = pls.x_scores_
    tt = np.einsum("ij,ij->j", T, T)
    pls_x = tt * np.einsum("ij,ij->j", pls.x_loadings_, pls.x_loadings_) / Xc_ss
    pls_y = tt * pls.y_loadings_[0] ** 2 / y_ss
    S = pca.transform(Xs)
    pca_y = (S.T @ yc) ** 2 / (np.einsum("ij,ij->j", S, S) * y_ss)
    comp = pd.DataFrame({"component": np.arange(1, N_FEATURES + 1), "pls_x_share": pls_x, "pls_y_share": pls_y,
                         "pca_x_share": pca.explained_variance_ratio_, "pca_y_share": pca_y})
    w1, p1 = pls.x_weights_[:, 0], pls.x_loadings_[:, 0]
    sign = np.sign(w1 @ p1) or 1.0
    vec = pd.DataFrame({"feature": FEATURES, "w1": w1, "p1": p1 * sign,
                        "p1_normalized": p1 * sign / np.linalg.norm(p1),
                        "group": ["price/vol"] * len(PRICE_VOL_FEATURES)
                                 + ["activity"] * (N_FEATURES - len(PRICE_VOL_FEATURES))})
    return {"components": comp, "vectors": vec}


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2  # Linux: kB


# ---- tables ----------------------------------------------------------------------------------------------


def results_table(scored, H, models):
    names = [*models, "ols", "baseline"]
    rows = []
    for fold, part in [*sorted(scored.groupby("fold")), ("1-4" if scored["fold"].nunique() == 4 else "all", scored)]:
        for m in names:
            r = regression_metrics(part["y"], part[m], part["baseline"])
            rows.append({"model": m, "horizon": H, "fold": fold, "n": int(r["n"]), "rmse": r["rmse"],
                         "mae": r["mae"], "r2_vs_baseline": r["r2_vs_baseline"], "qlike": r["qlike"],
                         "spearman": r["rank_corr"]})
    return pd.DataFrame(rows)


def baseline_own_rows(df, H):
    """The baseline on its own rows: validation rows of folds 1-4 with y_H and log_rv_H valid (y_H is already NaN
    on zero-volatility rows), whether or not the 45 features are present. As in member_b/results/main_results.md."""
    val = np.zeros(len(df), dtype=bool)
    for _, _, v in folds(df["timestamp"]):
        val |= v
    ok = val & df[f"y_{H}"].notna().to_numpy() & df[f"log_rv_{H}"].notna().to_numpy()
    r = regression_metrics(df.loc[ok, f"y_{H}"], baseline_log_rv(df.loc[ok], H))
    return int(r["n"]), float(r["rmse"])


def ridge_self_check(df, H):
    """member_b's pooled Ridge on the 19 price/volatility features, on its own rows, folds 1-4."""
    from member_b import linear_models as lm
    preds, _, _ = lm.run_setup(df, list(PRICE_VOL_FEATURES), H, "pooled", "ridge")
    truth = df[["asset", "timestamp", f"y_{H}", f"log_rv_{H}"]]
    m = preds.merge(truth, on=["asset", "timestamp"], how="left")
    r = regression_metrics(m[f"y_{H}"], m["y_pred"], m[f"log_rv_{H}"])
    return float(r["rmse"]), int(r["n"])


def md_table(df, floats="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, (bool, np.bool_)):
                cells.append(str(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:.1e}" if 0 < abs(v) < 1e-4 else floats.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ---- figures ---------------------------------------------------------------------------------------------

COLORS = {"pls": "#257de0", "pcr": "#f47230", "ols": "#666666"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(paths: pd.DataFrame, extra: dict, models, horizons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES_DIR.mkdir(exist_ok=True)
    written = []

    # a. RMSE against k, inner holdout (top) and validation (bottom), one column per horizon
    fig, axes = plt.subplots(2, len(horizons), figsize=(4.2 * len(horizons), 6.4), squeeze=False)
    for col, H in enumerate(horizons):
        for row, (metric, label) in enumerate((("inner_rmse", "inner-holdout RMSE"),
                                               ("val_rmse", "validation RMSE"))):
            ax = axes[row, col]
            _style(ax)
            for m in models:
                p = paths[(paths["model"] == m) & (paths["horizon"] == H) & (paths["k"] <= max(K_GRIDS[m]))]
                for _, g in p.groupby("fold"):
                    ax.plot(g["k"], g[metric], color=COLORS[m], alpha=0.18, linewidth=1)
                mean = p.groupby("k")[metric].mean()
                ax.plot(mean.index, mean.values, color=COLORS[m], linewidth=2, label=m.upper())
            ols = paths[(paths["horizon"] == H) & (paths["k"] == N_FEATURES)].drop_duplicates("fold")[metric].mean()
            ax.axhline(ols, color=COLORS["ols"], linestyle="--", linewidth=1, label="OLS (k = 45), mean")
            lo = paths[(paths["horizon"] == H)].groupby(["model", "k"])[metric].mean().min()
            ax.set_ylim(lo - 0.004, lo + 0.06)
            ax.set_xlabel("number of components k", color=INK2, fontsize=9)
            if col == 0:
                ax.set_ylabel(label + "\n(mean over folds 1-4; faint: each fold)", color=INK2, fontsize=9)
            if row == 0:
                ax.set_title(f"H = {H} min", color=INK, fontsize=11)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("PLS gets close to OLS by k ≈ 5; PCR needs about 13 to 25 components; neither beats OLS (k = 45)", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pls_pcr_rmse_vs_k.png", dpi=150)
    plt.close(fig)
    written.append("pls_pcr_rmse_vs_k.png")

    if not extra:
        return written
    # b. first PLS weight vector w1 vs first loading vector p1
    vec = extra["vectors"]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    _style(ax)
    x = np.arange(len(vec))
    ax.bar(x - 0.2, vec["w1"], width=0.38, color=COLORS["pls"], label="w1 (weight: direction of max cov with y)")
    ax.bar(x + 0.2, vec["p1_normalized"], width=0.38, color="#9cc3f0",
           label="p1 / ||p1|| (loading: what t1 reconstructs in X)")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(len(PRICE_VOL_FEATURES) - 0.5, color=INK2, linestyle=":", linewidth=1)
    ax.text(len(PRICE_VOL_FEATURES) / 2, ax.get_ylim()[1], "19 price/volatility", ha="center", va="top",
            color=INK2, fontsize=8)
    ax.text(len(PRICE_VOL_FEATURES) + (N_FEATURES - len(PRICE_VOL_FEATURES)) / 2, ax.get_ylim()[1],
            "26 activity", ha="center", va="top", color=INK2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(vec["feature"], rotation=90, fontsize=6.5)
    ax.set_ylabel("coefficient (unit-length vectors)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(f"First PLS component: weight w1 vs loading p1 (H = {FIGURE_H}, fold {FIGURE_FOLD} training fit)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pls_w1_vs_p1.png", dpi=150)
    plt.close(fig)
    written.append("pls_w1_vs_p1.png")

    # c. share of X- and y-variance explained per component, PLS vs PCA
    comp = extra["components"]
    comp = comp[comp["component"] <= PLS_K_MAX]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (what, title) in zip(axes, (("x", "share of feature (X) variance"), ("y", "share of target (y) variance"))):
        _style(ax)
        ax.plot(comp["component"], comp[f"pls_{what}_share"], "o-", color=COLORS["pls"], markersize=4,
                linewidth=1.5, label="PLS component")
        ax.plot(comp["component"], comp[f"pca_{what}_share"], "o-", color=COLORS["pcr"], markersize=4,
                linewidth=1.5, label="PCA component")
        ax.set_yscale("log")
        ax.set_xlabel("component", color=INK2, fontsize=9)
        ax.set_title(title + " explained, per component", color=INK, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"H = {FIGURE_H}, fold {FIGURE_FOLD} training fit", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pls_pcr_variance_explained.png", dpi=150)
    plt.close(fig)
    written.append("pls_pcr_variance_explained.png")
    return written


# ---- main ------------------------------------------------------------------------------------------------


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="both", choices=("both", "pls", "pcr"))
    ap.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS), choices=HORIZONS)
    ap.add_argument("--folds", nargs="+", default=list(VALIDATION_FOLDS), choices=VALIDATION_FOLDS)
    ap.add_argument("--out", default=str(RESULTS_DIR), help="run outputs (default member_e/results)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--publish", action="store_true", help="write the PLS hand-in files to member_e/preds/")
    args = ap.parse_args(argv)
    models = MODELS if args.model == "both" else (args.model,)
    horizons = sorted(set(args.horizons))
    full_run = tuple(args.folds) == VALIDATION_FOLDS and "pls" in models
    if args.publish and not full_run:
        raise SystemExit("--publish needs PLS and all of folds 1-4")
    np.random.seed(SEED)
    out = Path(args.out).resolve()
    (out / "preds").mkdir(parents=True, exist_ok=True)
    lines_log = []

    def log(msg):
        print(msg, flush=True)
        lines_log.append(msg)

    start = time.perf_counter()
    command = "uv run python -m member_e.pipeline " + " ".join(shlex.quote(a) for a in (argv or sys.argv[1:]))
    log(f"{command}\nmodels {models} | horizons {horizons} | folds {args.folds} | output {out}")
    df, counts = load_data(horizons)
    log(f"loaded: usable rows {counts} (match the plan); {len(df):,} rows before July kept; "
        f"{time.perf_counter() - start:.0f}s, peak RSS {peak_gb():.2f} GB")

    all_results, all_hyper, all_paths, reproduction, ridge, extra, files = [], [], [], [], [], {}, {}
    for H in horizons:
        t_h = time.perf_counter()
        scored, hyper, paths, ex = run_horizon(df, H, models, args.folds, log)
        extra = ex or extra
        if full_run:
            n_own, rmse_own = baseline_own_rows(df, H)
            ok = n_own == EXPECTED_BASELINE_OWN[H][0] and round(rmse_own, 4) == EXPECTED_BASELINE_OWN[H][1]
            reproduction.append({"horizon": H, "rows": n_own, "expected_rows": EXPECTED_BASELINE_OWN[H][0],
                                 "rmse": rmse_own, "expected_rmse": EXPECTED_BASELINE_OWN[H][1], "match": ok})
            log(f"  H={H} reproduction check: baseline on its own rows n={n_own:,} RMSE {rmse_own:.4f} "
                f"(expected {EXPECTED_BASELINE_OWN[H][0]:,} / {EXPECTED_BASELINE_OWN[H][1]}): {'ok' if ok else 'MISMATCH'}")
            if not ok:
                raise SystemExit(f"reproduction check failed at H={H}: n={n_own:,}, RMSE {rmse_own:.4f}, expected "
                                 f"{EXPECTED_BASELINE_OWN[H]}. Stopping.")
            r_rmse, r_n = ridge_self_check(df, H)
            ridge.append({"horizon": H, "rows": r_n, "rmse": r_rmse, "plan_value": EXPECTED_RIDGE_RMSE[H]})
            log(f"  H={H} sanity: member_b pooled Ridge (19 price features) RMSE {r_rmse:.4f} on {r_n:,} rows")
        all_results.append(results_table(scored, H, models))
        all_hyper.append(hyper)
        all_paths.append(paths)
        for m in models:
            p = scored[["asset", "timestamp", "fold"]].assign(horizon=H, model=m, setup="pooled", variant="main",
                                                              y_pred=scored[m].to_numpy())
            p = validate_predictions(p)
            bad_t = ~p["timestamp"].between(pd.Timestamp("2021-03-01", tz="America/New_York"),
                                            pd.Timestamp(FIRST_DROPPED_DAY, tz="America/New_York"),
                                            inclusive="left")
            if bad_t.any() or p["y_pred"].isna().any() or not np.isfinite(p["y_pred"]).all():
                raise SystemExit(f"{m} H={H}: timestamps outside March-June 2021 or non-finite predictions")
            save_predictions(p, out / "preds", member="E")
            files[(m, H)] = out / "preds" / f"E_{m}_pooled_main_H{H}.parquet"
        log(f"H={H} done in {time.perf_counter() - t_h:.0f}s")
        del scored

    results = pd.concat(all_results, ignore_index=True)
    hyper = pd.concat(all_hyper, ignore_index=True)
    paths = pd.concat(all_paths, ignore_index=True)
    checks = {"reproduction": pd.DataFrame(reproduction), "ridge": pd.DataFrame(ridge)}
    results.to_csv(out / "results.csv", index=False)
    hyper.to_csv(out / "hyperparameters.csv", index=False)
    paths.to_csv(out / "k_path.csv", index=False)
    for name, t in checks.items():
        t.to_csv(out / f"check_{name}.csv", index=False)
    if extra:
        extra["components"].to_csv(out / "fig_variance_explained.csv", index=False)
        extra["vectors"].to_csv(out / "fig_w1_p1.csv", index=False)
    figs = [] if args.no_figures else make_figures(paths, extra, models, horizons)

    published = []
    if args.publish:
        PUBLISH_DIR.mkdir(exist_ok=True)
        for H in horizons:
            p = pd.read_parquet(files[("pls", H)])
            save_predictions(p, PUBLISH_DIR, member="E")
            published.append(PUBLISH_DIR / f"E_pls_pooled_main_H{H}.parquet")
        for path in published:  # re-read and validate what was written
            validate_predictions(pd.read_parquet(path))

    total = time.perf_counter() - start
    write_summary(out, command, models, horizons, args.folds, counts, checks, results, hyper, files, published,
                  figs, total, lines_log)
    print(f"done in {total / 60:.1f} min, peak RSS {peak_gb():.2f} GB")


def write_summary(out, command, models, horizons, fold_names, counts, checks, results, hyper, files, published,
                  figs, total, lines_log):
    import numpy, scipy
    L = [f"# Member E: PLS (main) and PCR, pooled, shared 45 features", "",
         f"Command: `{command}`  ", f"Run from the repo root. Total runtime {total / 60:.1f} min, "
         f"peak memory (max RSS) {peak_gb():.2f} GB, on {platform.machine()} / {platform.system()}.  ",
         f"Versions: python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
         f"numpy {numpy.__version__}, scipy {scipy.__version__}, pandas {pd.__version__}.", "",
         f"Models {', '.join(models)}; horizons {horizons}; folds {', '.join(fold_names)}. k grids: "
         + ", ".join(f"{m.upper()} 1-{max(K_GRIDS[m])}" for m in models)
         + ", chosen on the inner holdout (last 20% of training days). OLS = k = 45 (a PCR candidate; "
         "also shown as a reference row).", "", GRID_NOTE, "",
         "## Usable rows (whole table, before July is dropped)", "",
         md_table(pd.DataFrame([{"horizon": h, "rows": counts[h], "expected": EXPECTED_ROWS[h],
                                 "match": counts[h] == EXPECTED_ROWS[h]} for h in horizons])), "",
         "## 1. Reproduction check: baseline on its own rows", "",
         "Validation rows of folds 1-4 where y_H and log_rv_H are valid after the zero-volatility rule, whether or "
         "not the 45 features are present. Must equal member_b/results/main_results.md exactly (n and RMSE to 4 "
         "decimals).", "", md_table(checks["reproduction"]) if len(checks["reproduction"]) else "(not run)", "",
         "## 2. Self-check (the plan's table): main's complete-45 rows", "",
         "PLS, PCR, OLS (k = 45) and the baseline on the same rows, per fold and folds 1-4 together. The baseline "
         "differs from table 1 at H = 5 and 15 because rows with a missing feature are left out. R² is against the "
         "baseline on the same rows.", ""]
    for H in horizons:
        r = results[results["horizon"] == H].drop(columns="horizon")
        L += [f"### H = {H}", "", md_table(r[r["fold"].isin(["1-4", "all"])]), "", "Per fold:", "",
              md_table(r[~r["fold"].isin(["1-4", "all"])]), ""]
    L += ["## Sanity range: member_b pooled Ridge, 19 price features, its own rows", "",
          "A rough sanity range only, not a pass/fail check.", "",
          md_table(checks["ridge"]) if len(checks["ridge"]) else "(not run)", ""]
    L += ["## Chosen k (hyperparameter table)", "",
          md_table(hyper[["model", "horizon", "fold", "k_grid", "k", "inner_rmse", "inner_rmse_ols", "val_rmse", "train_rows",
                          "inner_fit_rows", "inner_holdout_rows", "search_fit_s", "refit_s"]]), "",
          "## Numerical checks", "",
          "Max |difference| / std(y_train): the official fresh sklearn fit vs the component path, and the "
          "path at k = 45 vs OLS.", "",
          md_table(hyper[["model", "horizon", "fold", "refit_vs_path_maxdiff", "k45_vs_ols_maxdiff_holdout",
                          "k45_vs_ols_maxdiff_val"]], floats="{:.1e}"), "",
          "## Prediction files (SHA-256)", ""]
    L += [f"- `{p.relative_to(HERE.parent)}` {sha256(p)}" for p in [*files.values(), *published]]
    L += ["", "Figures: " + ", ".join(f"`member_e/figures/{f}`" for f in figs), "", "## Log", "", "```",
          *lines_log, "```", ""]
    (out / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
