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
PUBLISH_VARIANTS_DIR = HERE / "preds_variants"   # variants, kept apart from the hand-in folder preds/
PUBLISHED_VARIANTS = ("hist_cal",)              # PLS only, H = 5 / 15 / 30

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


def make_scaler(X: np.ndarray, raw_mask=None) -> StandardScaler:
    """StandardScaler fitted on X. Columns where raw_mask is True are centered only (scale_ set to 1)."""
    scaler = StandardScaler().fit(X)
    if raw_mask is not None:
        raw_mask = np.asarray(raw_mask, dtype=bool)
        assert raw_mask.shape == (X.shape[1],)
        scaler.scale_ = np.where(raw_mask, 1.0, scaler.scale_)
    return scaler


class PathFit:
    """Scaler plus PLS, PCR and OLS fitted once on one set of rows; predicts every k = 1..p at once."""

    def __init__(self, X: np.ndarray, y: np.ndarray, models, ks=None, raw_mask=None):
        p = X.shape[1]
        self.models = tuple(models)
        self.ks = tuple(ks) if ks is not None else tuple(range(1, p + 1))
        assert self.ks[-1] == p, "the last path column must be k = p (OLS)"
        self.seconds = {}
        t = time.perf_counter()
        self.scaler = make_scaler(X, raw_mask)
        Xs = self.scaler.transform(X)
        self.y_mean = float(y.mean())
        scale_s = time.perf_counter() - t
        self.ols = LinearRegression().fit(Xs, y)
        self.coefs, self.centers, self.fits = {}, {}, {}
        for m in self.models:
            t = time.perf_counter()
            if m == "pls":
                fit = PLSRegression(n_components=p, scale=False).fit(Xs, y)
                self.coefs[m] = pls_path_coefs(fit, self.ks)
                self.centers[m] = fit._x_mean
                self.intercept_pls = float(np.ravel(fit.intercept_)[0])
            else:
                fit = PCA(n_components=p, svd_solver="full", random_state=SEED).fit(Xs)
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


def fit_official(model: str, k: int, X: np.ndarray, y: np.ndarray, raw_mask=None):
    """A fresh sklearn fit with k components on all training rows; returns (predict function, seconds)."""
    t = time.perf_counter()
    scaler = make_scaler(X, raw_mask)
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


# ---- stage 2: feature-set variants ------------------------------------------------------------------------
#
# Every variant is a separately named variant; the main result (stage 1, member_e/preds/) is never touched.
# Extra features come from member_e.features_extra.add_extra_features, called on the full loaded table (complete
# minute grid) before any row is dropped. All variants AND main are scored on the same "common rows": target and
# every column of hist_cal_ix present. k grid 1..p for every variant and both models (k = p is OLS, selectable).

STAGE2_DIR = RESULTS_DIR / "stage2"
REPORT_DIR = HERE / "report"
GROUP_ORDER = ("history", "tod", "close", "fomc")          # order the groups are appended in
VARIANTS = ("main", "tod", "tod_close", "cal", "hist", "hist_cal", "hist_cal_ix",
            "hist_cal_minus_history", "hist_cal_minus_tod", "hist_cal_minus_close", "hist_cal_minus_fomc",
            "hist_cal_rawdummies")
STAGE2_PLAN = {15: VARIANTS, 5: ("main", "hist_cal"), 30: ("main", "hist_cal")}
FILE_VARIANT = {"main": "main_common"}  # results/preds/ already holds stage 1's E_*_main_H*.parquet
LADDER = (("tod", "main"), ("tod_close", "tod"), ("cal", "tod_close"), ("hist", "main"),
          ("hist_cal", "hist"), ("hist_cal", "cal"), ("hist_cal_ix", "hist_cal"), ("hist_cal", "main"))
SLICE_VARIANTS = ("main", "cal", "hist_cal", "hist_cal_ix")
PRACTICAL_K_TOL = 0.001


def variant_groups(variant: str) -> list[str]:
    """Extra feature groups (names from features_extra.feature_groups) a variant adds to the 45."""
    full = list(GROUP_ORDER)
    table = {"main": [], "tod": ["tod"], "tod_close": ["tod", "close"], "cal": ["tod", "close", "fomc"],
             "hist": ["history"], "hist_cal": full, "hist_cal_ix": full + ["interaction"],
             "hist_cal_rawdummies": full}
    if variant.startswith("hist_cal_minus_"):
        drop = variant.removeprefix("hist_cal_minus_")
        assert drop in full, variant
        return [g for g in full if g != drop]
    return table[variant]


def variant_columns(variant: str, H: int) -> list[str]:
    from member_e.features_extra import feature_groups
    groups = feature_groups(H)
    cols = list(FEATURES)
    for g in variant_groups(variant):
        cols += groups[g]
    assert len(set(cols)) == len(cols)
    return cols


def raw_dummy_mask(variant: str, cols) -> np.ndarray | None:
    """hist_cal_rawdummies: the 0/1 columns (cal_tod_*, cal_fomc_*) are centered but not divided by their std."""
    if variant != "hist_cal_rawdummies":
        return None
    return np.array([c.startswith(("cal_tod_", "cal_fomc_")) for c in cols])


def load_stage2_data(horizons):
    """Feature table + extra features (built on the full table, complete minute grid), then July/August dropped."""
    from member_e.features_extra import add_extra_features
    df = load_feature_table()
    base = ["asset", "timestamp", "session_date", "minute_of_session", "ret", "ret_valid", "trade_open",
            "trade_close", "close", *FEATURES, *[f"y_{h}" for h in horizons], *[f"log_rv_{h}" for h in horizons]]
    df = df[list(dict.fromkeys(base))]
    counts = {h: int((df[f"y_{h}"].notna() & df[FEATURES].notna().all(axis=1)).sum()) for h in horizons}
    bad = {h: (counts[h], EXPECTED_ROWS[h]) for h in horizons if counts[h] != EXPECTED_ROWS[h]}
    if bad:
        raise SystemExit(f"usable row counts differ from the plan (found, expected): {bad}. Stopping.")
    df = add_extra_features(df, horizons=HORIZONS)      # on the full grid, before any row is dropped
    needed = set(base)
    for h in horizons:
        needed |= set(variant_columns("hist_cal_ix", h)) | {f"cal_fomc_in_window_{h}"}
    df = df[[c for c in df.columns if c in needed]]
    df = df[df["timestamp"] < pd.Timestamp(FIRST_DROPPED_DAY, tz=df["timestamp"].dt.tz)].reset_index(drop=True)
    df["day"] = df["timestamp"].dt.normalize()
    return df, counts


def run_variants(df, H, variants, models, fold_names, log):
    cols_all = variant_columns("hist_cal_ix", H)
    y_ok = df[f"y_{H}"].notna().to_numpy()
    main_ok = y_ok & df[FEATURES].notna().all(axis=1).to_numpy()
    common = y_ok & df[cols_all].notna().all(axis=1).to_numpy()
    assert not (common & ~main_ok).any()
    info_cols = ["asset", "timestamp", "day", "minute_of_session", f"y_{H}", f"cal_fomc_in_window_{H}",
                 "cal_fomc_after"]
    rows = df.loc[common, info_cols].reset_index(drop=True)
    rows["baseline"] = baseline_log_rv(df.loc[common], H).to_numpy()
    X_all = df.loc[common, cols_all].to_numpy(dtype=np.float64)
    y = rows[f"y_{H}"].to_numpy(dtype=np.float64)

    # rows: common vs main's own rows, per fold (validation) and per stock (all of Jan-Jun)
    row_info = {"lost_by_stock": pd.DataFrame({
        "main_rows": pd.Series(main_ok).groupby(df["asset"].to_numpy()).sum(),
        "common_rows": pd.Series(common).groupby(df["asset"].to_numpy()).sum()})}
    row_info["lost_by_stock"]["lost"] = row_info["lost_by_stock"]["main_rows"] - row_info["lost_by_stock"]["common_rows"]
    row_info["lost_by_stock"]["lost_days"] = [
        df.loc[(df["asset"] == a).to_numpy() & main_ok & ~common, "day"].nunique()
        for a in row_info["lost_by_stock"].index]
    per_fold, sparsity, fomc_rows = [], [], []
    main_ts = df.loc[main_ok, "timestamp"]
    main_val = {f: int(v.sum()) for f, _, v in folds(main_ts)}

    idx = {v: [cols_all.index(c) for c in variant_columns(v, H)] for v in variants}
    preds, hyper, path_rows, pca_rows = [], [], [], []
    extras = [c for c in cols_all if c not in FEATURES]
    for fold, train, val in folds(rows["timestamp"]):
        if fold not in fold_names:
            continue
        t_fold = time.perf_counter()
        days = rows.loc[train, "day"].to_numpy()
        fit_days, hold_days = inner_holdout_days(days)
        inner_fit = train & rows["day"].isin(fit_days).to_numpy()
        inner_hold = train & rows["day"].isin(hold_days).to_numpy()
        per_fold.append({"horizon": H, "fold": fold, "main_val_rows": main_val[fold], "common_val_rows": int(val.sum()),
                         "common_train_rows": int(train.sum()), "inner_fit_rows": int(inner_fit.sum()),
                         "inner_holdout_rows": int(inner_hold.sum())})
        Xtr_extra = X_all[np.ix_(train, [cols_all.index(c) for c in extras])]
        for j, c in enumerate(extras):
            v_ = Xtr_extra[:, j]
            sd = v_.std()
            sparsity.append({"horizon": H, "fold": fold, "column": c, "nonzero_share": float((v_ != 0).mean()),
                             "mean": float(v_.mean()), "std": float(sd), "scale_factor_1_over_std": float(1 / sd)})
        del Xtr_extra
        for part, mask in (("train", train), ("validation", val)):
            r = rows.loc[mask]
            inwin = r[f"cal_fomc_in_window_{H}"] == 1
            after = r["cal_fomc_after"] == 1
            fomc_rows.append({"horizon": H, "fold": fold, "part": part,
                              "fomc_days": int(r.loc[inwin | after, "day"].nunique()),
                              "rows_in_window": int(inwin.sum()), "rows_after_14h": int(after.sum()),
                              "fomc_dates": ", ".join(sorted(str(d.date()) for d in r.loc[inwin | after, "day"].unique()))})

        out = rows.loc[val, ["asset", "timestamp", "day", "minute_of_session", f"cal_fomc_in_window_{H}"]].copy()
        out["y"], out["baseline"], out["fold"] = y[val], rows.loc[val, "baseline"].to_numpy(), fold
        for v in variants:
            cols_v = variant_columns(v, H)
            ix = idx[v]
            # a column with no variation on the fold's training rows carries no information and makes k = p
            # ill-defined (at H = 30 the target is missing after 15:29, so cal_tod_1530 and ix_tod_1530 are
            # always 0): leave it out, and say so in the hyperparameter table
            const = [c for c, j in zip(cols_v, ix)
                     if np.ptp(X_all[inner_fit, j]) == 0 or np.ptp(X_all[train, j]) == 0]
            if const:
                keep = [(c, j) for c, j in zip(cols_v, ix) if c not in const]
                cols_v, ix = [c for c, _ in keep], [j for _, j in keep]
            raw = raw_dummy_mask(v, cols_v)
            p = len(cols_v)
            X_fit, X_hold = X_all[np.ix_(inner_fit, ix)], X_all[np.ix_(inner_hold, ix)]
            search = PathFit(X_fit, y[inner_fit], models, raw_mask=raw)
            p_hold = search.predict(X_hold)
            del X_fit, X_hold
            ols_hold = float(rmse(p_hold["ols"], y[inner_hold]))
            sd = y[train].std()
            X_tr, X_va = X_all[np.ix_(train, ix)], X_all[np.ix_(val, ix)]
            ols_scaler = make_scaler(X_tr, raw)
            ols = LinearRegression().fit(ols_scaler.transform(X_tr), y[train])
            out[f"ols__{v}"] = ols.predict(ols_scaler.transform(X_va))
            if "pcr" in models:
                cum = np.cumsum(search.fits["pcr"].explained_variance_ratio_)
                pca_rows.append({"horizon": H, "fold": fold, "variant": v, "p": p,
                                 **{f"k_{int(q * 100)}pct": int(np.searchsorted(cum, q) + 1) for q in (0.8, 0.9, 0.99)}})
            for m in models:
                path = rmse(p_hold[m], y[inner_hold])
                for k, a in zip(search.ks, path):
                    path_rows.append({"model": m, "variant": v, "horizon": H, "fold": fold, "k": k, "inner_rmse": a,
                                      "inner_rmse_ols": ols_hold})
                j = int(np.argmin(path))
                k_best = search.ks[j]
                predict, refit_s = fit_official(m, k_best, X_tr, y[train], raw_mask=raw)
                pred = predict(X_va)
                out[f"{m}__{v}"] = pred
                kp_vs_ols = float(np.max(np.abs(p_hold[m][:, -1] - p_hold["ols"])) / sd)
                hyper.append({"model": m, "variant": v, "horizon": H, "fold": fold, "p": p, "k_grid": f"1-{p}",
                              "dropped_constant": ", ".join(const),
                              "scaling": "std, 0/1 columns centered only" if raw is not None else "std (all columns)",
                              "k": k_best, "inner_rmse": float(path[j]), "inner_rmse_ols": ols_hold,
                              "val_rmse": float(rmse(pred, y[val])), "train_rows": int(train.sum()),
                              "search_fit_s": search.seconds[m], "refit_s": refit_s, "kp_vs_ols_maxdiff": kp_vs_ols})
                log(f"  H={H} fold {fold} {v:24s} {m.upper()}: p={p} k={k_best:2d} inner {path[j]:.4f} "
                    f"(OLS {ols_hold:.4f}) val {rmse(pred, y[val]):.4f}  search {search.seconds[m]:.1f}s "
                    f"refit {refit_s:.1f}s  k=p-vs-OLS {kp_vs_ols:.1e}")
            del X_tr, X_va, search, p_hold
        preds.append(out)
        log(f"  H={H} fold {fold}: {time.perf_counter() - t_fold:.0f}s, {len(variants)} variants, "
            f"peak RSS {peak_gb():.2f} GB")
    row_info["per_fold"] = pd.DataFrame(per_fold)
    return (pd.concat(preds, ignore_index=True), pd.DataFrame(hyper), pd.DataFrame(path_rows),
            pd.DataFrame(pca_rows), pd.DataFrame(sparsity), pd.DataFrame(fomc_rows), row_info)


def variant_metrics(scored, H, variants, models):
    rows = []
    groups = [*sorted(scored.groupby("fold")), ("1-4" if scored["fold"].nunique() == 4 else "all", scored)]
    for fold, part in groups:
        b = regression_metrics(part["y"], part["baseline"], part["baseline"], asset=part["asset"])
        rows.append({"model": "baseline", "variant": "-", "fold": fold, **_pick(b)})
        for v in variants:
            for m in (*models, "ols"):
                r = regression_metrics(part["y"], part[f"{m}__{v}"], part["baseline"], asset=part["asset"])
                rows.append({"model": m, "variant": v, "fold": fold, **_pick(r)})
    out = pd.DataFrame(rows)
    out.insert(0, "horizon", H)
    return out


def _pick(r):
    return {"n": int(r["n"]), "rmse": r["rmse"], "mae": r["mae"], "r2_vs_baseline": r["r2_vs_baseline"],
            "qlike": r["qlike"], "bias": r["bias"], "rank_corr_within_stock": r["rank_corr_within_asset"]}


def compare(scored, a, b, model, H, fomc_note):
    """Variant a vs variant b for one model: delta RMSE (a - b), folds where a is better, DM t on daily MSE."""
    from member_b.metrics import dm_test
    ea, eb = scored["y"] - scored[f"{model}__{a}"], scored["y"] - scored[f"{model}__{b}"]
    d_rmse = float(np.sqrt((ea ** 2).mean()) - np.sqrt((eb ** 2).mean()))
    better = sum(np.sqrt((ea[g.index] ** 2).mean()) < np.sqrt((eb[g.index] ** 2).mean())
                 for _, g in scored.groupby("fold"))
    dm = dm_test(ea ** 2, eb ** 2, scored["day"].to_numpy())
    if np.max(np.abs(ea - eb)) < 1e-9:   # same forecasts up to rounding (OLS ignores column scaling): no test
        dm["t"] = np.nan
    fomc_in = "fomc" in set(variant_groups(a)) ^ set(variant_groups(b))
    return {"horizon": H, "model": model, "variant": a, "vs": b, "rmse": float(np.sqrt((ea ** 2).mean())),
            "rmse_vs": float(np.sqrt((eb ** 2).mean())), "delta_rmse": d_rmse,
            "folds_better": f"{better}/{scored['fold'].nunique()}", "dm_t": dm["t"], "dm_days": dm["days"],
            "fomc_note": fomc_note if fomc_in else ""}


def slices(scored, H, variants, models):
    m = scored["minute_of_session"]
    masks = {f"(a) window reaches 15:50 (t >= {clock_label(380 - H)})": m >= 380 - H,
             f"(b) FOMC release in window (cal_fomc_in_window_{H} = 1)": scored[f"cal_fomc_in_window_{H}"] == 1,
             "(c) forecasts made 10:00-10:59": (m >= 30) & (m <= 89)}
    rows = []
    for name, mask in masks.items():
        part = scored[mask.to_numpy()]
        n_days = int(part["day"].nunique())
        cands = [("baseline", "-", "baseline")] + [(mm, v, f"{mm}__{v}") for v in variants if v in SLICE_VARIANTS
                                                   for mm in (*models, "ols")]
        for mm, v, col in cands:
            e = part["y"] - part[col]
            rows.append({"horizon": H, "slice": name, "model": mm, "variant": v, "n": len(part), "days": n_days,
                         "bias": float(e.mean()) if len(part) else np.nan,
                         "rmse": float(np.sqrt((e ** 2).mean())) if len(part) else np.nan})
    return pd.DataFrame(rows)


def clock_label(minute):
    t = 570 + int(minute)
    return f"{t // 60}:{t % 60:02d}"


def practical_k(paths, hyper):
    rows = []
    for (m, v, H), g in paths.groupby(["model", "variant", "horizon"], sort=False):
        mean = g.groupby("k")["inner_rmse"].mean()
        ols = g.drop_duplicates("fold")["inner_rmse_ols"].mean()
        ok = mean.index[mean.to_numpy() <= ols + PRACTICAL_K_TOL]
        h = hyper[(hyper["model"] == m) & (hyper["variant"] == v) & (hyper["horizon"] == H)].sort_values("fold")
        rows.append({"model": m, "variant": v, "horizon": H, "p": int(g["k"].max()),
                     "practical_k": int(ok.min()), "chosen_k_folds_1_4": " / ".join(str(k) for k in h["k"]),
                     "ols_inner_rmse_mean": ols, "inner_rmse_at_practical_k": float(mean[ok.min()])})
    return pd.DataFrame(rows)


CAVEATS = """## Caveats

- Sparse and 0/1 columns are standardized like every other column (except in `hist_cal_rawdummies`), which gives a
  rare dummy a full unit of variance and changes PCA's ordering of components. Per-column nonzero shares and scale
  factors: `sparsity.md`. Effect of not standardizing the dummies: `hist_cal` vs `hist_cal_rawdummies` in
  `practical_k.md` and `variants_H15.md`.
- FOMC effects rest on very few events (one statement day per validation month at most): `fomc.md`. Every comparison
  that adds or removes the fomc group is annotated with the validation FOMC days and rows it rests on.
- `cal_close_overlap_H` is nonzero only in the last minutes before the close (`sparsity.md`): judge it on slice (a)
  in `slices_H*.md`, not on overall RMSE.
- History features drop each stock's first trading day: all variants and main are scored on the same common rows
  (per-stock rows lost: `rows.md`).
- Validation numbers are for reporting only; no variant or k was chosen on them.
"""


def check_lookahead_all(log):
    """features_extra.check_no_lookahead on the full loaded table (all stocks, all months)."""
    import contextlib
    import io
    from member_e.features_extra import check_no_lookahead
    df = load_feature_table()
    cols = ["asset", "timestamp", "session_date", "minute_of_session", "ret", "ret_valid", "trade_open",
            "trade_close", "close"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        check_no_lookahead(df[cols].reset_index(drop=True))
    msg = buf.getvalue().strip()
    log(f"check_no_lookahead (all 17 stocks, full table; covers every cal_/hist_/tick_/ix_ column): {msg}")
    return msg


def make_variant_figure(paths, H=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [v for v in ("main", "hist", "hist_cal", "hist_cal_rawdummies") if v in set(paths["variant"])]
    if not show or H not in set(paths["horizon"]):
        return None
    p = paths[paths["horizon"] == H]
    fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4), sharey=True, squeeze=False)
    lo = p.groupby(["model", "variant", "k"])["inner_rmse"].mean().min()
    for ax, v in zip(axes[0], show):
        _style(ax)
        for m in ("pls", "pcr"):
            g = p[(p["model"] == m) & (p["variant"] == v)]
            if g.empty:
                continue
            for _, gf in g.groupby("fold"):
                ax.plot(gf["k"], gf["inner_rmse"], color=COLORS[m], alpha=0.15, linewidth=1)
            mean = g.groupby("k")["inner_rmse"].mean()
            ax.plot(mean.index, mean.values, color=COLORS[m], linewidth=2, label=m.upper())
        ols = p[p["variant"] == v].drop_duplicates("fold")["inner_rmse_ols"].mean()
        ax.axhline(ols, color=COLORS["ols"], linestyle="--", linewidth=1, label="OLS (k = p), mean")
        ax.axhline(ols + PRACTICAL_K_TOL, color=COLORS["ols"], linestyle=":", linewidth=0.8,
                   label="OLS + 0.001 (practical k)")
        ax.set_ylim(lo - 0.003, lo + 0.05)
        ax.set_title(f"{v} (p = {int(p[p['variant'] == v]['k'].max())})", color=INK, fontsize=10)
        ax.set_xlabel("number of components k", color=INK2, fontsize=9)
    axes[0, 0].set_ylabel("inner-holdout RMSE\n(mean over folds 1-4; faint: each fold)", color=INK2, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle(f"H = {H}: inner-holdout RMSE against k, PLS vs PCR, by feature set", color=INK, fontsize=11)
    fig.tight_layout()
    name = f"variants_rmse_vs_k_H{H}.png"
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)
    return name


def publish_variants():
    """Validated copies of the stage 2 PLS variant files in member_e/preds_variants/ (never in preds/)."""
    lo, hi = (pd.Timestamp(d, tz="America/New_York") for d in ("2021-03-01", FIRST_DROPPED_DAY))
    PUBLISH_VARIANTS_DIR.mkdir(exist_ok=True)
    for v in PUBLISHED_VARIANTS:
        for H in HORIZONS:
            src = STAGE2_DIR / "preds" / f"E_pls_pooled_{v}_H{H}.parquet"
            if not src.exists():
                raise SystemExit(f"{src} missing: run --stage2 first")
            p = validate_predictions(pd.read_parquet(src))
            if set(p["fold"]) != set(VALIDATION_FOLDS) or set(p["variant"]) != {v} or set(p["model"]) != {"pls"}:
                raise SystemExit(f"{src.name}: expected PLS, variant {v}, folds 1-4")
            if (~p["timestamp"].between(lo, hi, inclusive="left")).any():
                raise SystemExit(f"{src.name}: timestamps outside March-June 2021")
            save_predictions(p, PUBLISH_VARIANTS_DIR, member="E")
            out = PUBLISH_VARIANTS_DIR / src.name
            validate_predictions(pd.read_parquet(out))
            print(f"published {out.relative_to(HERE.parent)}: {len(p):,} rows, sha256 {sha256(out)}")


def main_stage2(args, log, command, start):
    models = MODELS if args.model == "both" else (args.model,)
    plan = {H: tuple(args.variants) if args.variants else STAGE2_PLAN[H] for H in sorted(set(args.horizons))}
    for H, vs in plan.items():
        bad = [v for v in vs if v not in VARIANTS]
        if bad:
            raise SystemExit(f"unknown variants {bad}")
        if "hist_cal_rawdummies" in vs and H != 15:
            raise SystemExit("hist_cal_rawdummies is an H = 15 robustness check only")
    full = args.variants is None and tuple(args.folds) == VALIDATION_FOLDS and set(plan) == set(HORIZONS)
    out = Path(args.out).resolve() if args.out != str(RESULTS_DIR) else STAGE2_DIR
    (out / "preds").mkdir(parents=True, exist_ok=True)
    lookahead = check_lookahead_all(log) if full else "(not run: partial run)"
    df, counts = load_stage2_data(sorted(plan))
    log(f"loaded with extra features: usable 45-feature rows {counts} (match the plan); {len(df):,} rows before "
        f"July; {time.perf_counter() - start:.0f}s, peak RSS {peak_gb():.2f} GB")
    res = {k: [] for k in ("metrics", "hyper", "paths", "pca", "sparsity", "fomc", "ladder", "slices", "per_fold",
                           "lost")}
    pred_files = []
    for H, vs in plan.items():
        t_h = time.perf_counter()
        scored, hyper, paths, pca, spars, fomc, row_info = run_variants(df, H, vs, models, args.folds, log)
        n_eda = 426_000
        if H == 15 and full and abs(len(scored) - n_eda) / n_eda > 0.02:
            raise SystemExit(f"H=15 common validation rows {len(scored):,} are more than 2% from the EDA's ~426k")
        res["hyper"].append(hyper)
        res["paths"].append(paths)
        res["pca"].append(pca)
        res["sparsity"].append(spars)
        res["fomc"].append(fomc)
        res["per_fold"].append(row_info["per_fold"])
        res["lost"].append(row_info["lost_by_stock"].reset_index(names="asset").assign(horizon=H))
        res["metrics"].append(variant_metrics(scored, H, vs, models))
        fv = fomc[fomc["part"] == "validation"]
        fomc_note = (f"FOMC: {int(fv['fomc_days'].sum())} validation days, {int(fv['rows_in_window'].sum()):,} "
                     f"in-window rows, {int(fv['rows_after_14h'].sum()):,} after-14:00 rows; effect estimated "
                     f"from {int(fv['fomc_days'].sum())} events")
        comps = [(a, b) for a, b in LADDER if a in vs and b in vs]
        comps += [(f"hist_cal_minus_{g}", "hist_cal") for g in GROUP_ORDER if f"hist_cal_minus_{g}" in vs]
        comps += [("hist_cal_rawdummies", "hist_cal")] if "hist_cal_rawdummies" in vs else []
        for a, b in comps:
            for m in (*models, "ols"):
                res["ladder"].append(compare(scored, a, b, m, H, fomc_note))
        res["slices"].append(slices(scored, H, vs, models))
        for m in models:
            for v in vs:
                p = scored[["asset", "timestamp", "fold"]].assign(
                    horizon=H, model=m, setup="pooled", variant=FILE_VARIANT.get(v, v), y_pred=scored[f"{m}__{v}"])
                p = validate_predictions(p)
                lo_, hi_ = (pd.Timestamp(d, tz="America/New_York") for d in ("2021-03-01", FIRST_DROPPED_DAY))
                if (~p["timestamp"].between(lo_, hi_, inclusive="left")).any() or not np.isfinite(p["y_pred"]).all():
                    raise SystemExit(f"{m} {v} H={H}: timestamps outside March-June 2021 or non-finite predictions")
                save_predictions(p, out / "preds", member="E")
                pred_files.append(out / "preds" / f"E_{m}_pooled_{FILE_VARIANT.get(v, v)}_H{H}.parquet")
        log(f"H={H} done in {time.perf_counter() - t_h:.0f}s ({len(vs)} variants)")
        del scored

    tables = {k: pd.concat(v, ignore_index=True) for k, v in res.items() if v and not isinstance(v[0], dict)}
    tables["ladder"] = pd.DataFrame(res["ladder"])
    tables["practical_k"] = practical_k(tables["paths"], tables["hyper"])
    for k, t in tables.items():
        t.to_csv(out / f"{k}.csv", index=False)
    fig = None if args.no_figures else make_variant_figure(tables["paths"])
    total = time.perf_counter() - start
    if full:
        write_stage2_reports(tables, plan, lookahead, command, total, fig)
    with open(out / "run_log.txt", "w") as f:
        f.write(f"{command}\n")
    log(f"stage 2 done in {total / 60:.1f} min, peak RSS {peak_gb():.2f} GB; outputs in {out}")
    return tables, pred_files


def write_stage2_reports(t, plan, lookahead, command, total, fig):
    import numpy, scipy, shutil
    REPORT_DIR.mkdir(exist_ok=True)
    head = (f"Command: `{command}` (run from the repo root). Stage 2 total runtime {total / 60:.1f} min, peak memory "
            f"(max RSS) {peak_gb():.2f} GB. python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
            f"numpy {numpy.__version__}, scipy {scipy.__version__}.  \n"
            f"Variants run: " + "; ".join(f"H = {H}: {', '.join(vs)}" for H, vs in plan.items())
            + ". At H = 5 and H = 30 only main and hist_cal were run (as planned).  \n"
            "All numbers are validation months (folds 1-4), every variant and main on the same common rows "
            "(target and every hist_cal_ix column present). k grid 1..p for every variant and both models "
            "(k = p is OLS and selectable); k chosen on the inner holdout only. Columns that are constant on a "
            "fold's training rows are left out (only cal_tod_1530 and ix_tod_1530 at H = 30, where no row after "
            "15:29 has a target), so p is 62 for hist_cal at H = 30 (cal_tod_1530 dropped).")
    hyper = t["hyper"]
    for H, vs in plan.items():
        m = t["metrics"][t["metrics"]["horizon"] == H].drop(columns="horizon")
        L = [f"# Variants, H = {H}", "", head, "", CAVEATS, "## Folds 1-4 pooled", "",
             md_table(m[m["fold"].isin(["1-4", "all"])].drop(columns="fold")), ""]
        for fold in sorted(set(m["fold"]) - {"1-4", "all"}):
            L += [f"## Fold {fold}", "", md_table(m[m["fold"] == fold].drop(columns="fold")), ""]
        (REPORT_DIR / f"variants_H{H}.md").write_text("\n".join(L))

        lad = t["ladder"][t["ladder"]["horizon"] == H].drop(columns="horizon")
        is_loo = lad["variant"].str.startswith("hist_cal_minus_") | (lad["variant"] == "hist_cal_rawdummies")
        L = [f"# Ladder and leave-one-out, H = {H}", "", head, "", CAVEATS,
             "delta_rmse = RMSE(variant) - RMSE(vs), negative = variant better. folds_better = folds where the "
             "variant's RMSE is lower. dm_t = Diebold-Mariano t on daily mean squared-error differences "
             "(member_b.metrics.dm_test, Newey-West, 5 day lags), negative = variant better; left empty where the "
             "two forecasts are identical up to rounding (OLS does not depend on column scaling). "
             "hist_cal vs main is the full step at every horizon. hist_cal_minus_history has the same columns as "
             "cal (in another order), so their results coincide.", "",
             "## Ladder (each rung vs the rung before it)", "",
             md_table(lad[~is_loo].drop(columns="fomc_note")), "",
             "## Leave one group out of hist_cal (and the dummy-scaling check)", "",
             md_table(lad[is_loo].drop(columns="fomc_note")), "", "## FOMC annotations", ""]
        notes = lad[lad["fomc_note"] != ""].drop_duplicates(["variant", "vs"])
        L += [f"- {r.variant} vs {r.vs}: {r.fomc_note}." for r in notes.itertuples()] or ["(none)"]
        (REPORT_DIR / f"ladder_H{H}.md").write_text("\n".join(L) + "\n")

        sl = t["slices"][t["slices"]["horizon"] == H].drop(columns="horizon")
        L = [f"# Slices, H = {H}", "", head, "", CAVEATS,
             "bias = mean of (y_true - y_pred): positive = forecasts too low. days = distinct trading days in the slice.",
             ""]
        for name, g in sl.groupby("slice", sort=False):
            L += [f"## {name}", "", md_table(g.drop(columns="slice")), ""]
        (REPORT_DIR / f"slices_H{H}.md").write_text("\n".join(L))

    pk = t["practical_k"]
    pca = t["pca"]
    pca_cmp = pca[pca["variant"].isin(["main", "hist_cal", "hist_cal_rawdummies"])]
    L = ["# Practical k", "", head, "",
         f"practical_k = the smallest k whose inner-holdout RMSE (mean over folds 1-4) is within {PRACTICAL_K_TOL} of "
         "that variant's OLS inner-holdout RMSE (mean over folds). chosen_k = the k picked per fold (minimum "
         "inner-holdout RMSE).", "", md_table(pk), "",
         "## PCA: components needed for 80 / 90 / 99% of the feature variance (inner-fit rows, per fold)", "",
         "For hist_cal_rawdummies the 0/1 columns are not divided by their std, so 'feature variance' mixes "
         "standardized columns with raw dummies.", "", md_table(pca_cmp), ""]
    (REPORT_DIR / "practical_k.md").write_text("\n".join(L))

    sp = t["sparsity"]
    L = ["# Sparsity of the extra columns (training rows of each fold, common rows)", "",
         "nonzero_share = share of training rows where the column is not 0. scale_factor = 1/std, the factor "
         "StandardScaler multiplies the (centered) column by (not applied to cal_tod_* and cal_fomc_* in "
         "hist_cal_rawdummies).", ""]
    for H in sorted(set(sp["horizon"])):
        L += [f"## H = {H}", "", md_table(sp[sp["horizon"] == H].drop(columns="horizon"), floats="{:.4g}"), ""]
    (REPORT_DIR / "sparsity.md").write_text("\n".join(L))
    fo = t["fomc"]
    (REPORT_DIR / "fomc.md").write_text("\n".join([
        "# FOMC events per fold (common rows)", "",
        "fomc_days = FOMC statement days with at least one row flagged; rows_in_window = rows with "
        "cal_fomc_in_window_H = 1 (the 14:00 release falls in the next H minutes); rows_after_14h = rows with "
        "cal_fomc_after = 1. Statement days Jan-Jun 2021: 27 Jan, 17 Mar, 28 Apr, 16 Jun.", "",
        md_table(fo), ""]))
    pf, lost = t["per_fold"], t["lost"]
    L = ["# Rows", "", "Common rows = target and every hist_cal_ix column present (a subset of main's own rows: "
         "target and all 45 features). Validation rows per fold:", "", md_table(pf), "",
         "Rows lost per stock (January-June, all rows the models use), main's rows minus common rows:", ""]
    for H in sorted(set(lost["horizon"])):
        g = lost[lost["horizon"] == H].drop(columns="horizon")
        tot = pd.DataFrame([{"asset": "total", "main_rows": g["main_rows"].sum(), "common_rows": g["common_rows"].sum(),
                             "lost": g["lost"].sum(), "lost_days": g["lost_days"].sum()}])
        L += [f"## H = {H}", "", md_table(pd.concat([g, tot], ignore_index=True)), ""]
    L += ["## check_no_lookahead", "", f"`{lookahead}`", ""]
    (REPORT_DIR / "rows.md").write_text("\n".join(L))
    hyper.to_csv(REPORT_DIR / "hyperparameters_variants.csv", index=False)
    for src, dst in ((RESULTS_DIR / "summary.md", "stage1_summary.md"),
                     (RESULTS_DIR / "hyperparameters.csv", "stage1_hyperparameters.csv")):
        if src.exists():
            shutil.copy(src, REPORT_DIR / dst)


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
    ap.add_argument("--stage2", action="store_true",
                    help="feature-set variants (H=15 all variants, H=5/30 main and hist_cal); outputs in "
                         "member_e/results/stage2/ and member_e/report/; never publishes")
    ap.add_argument("--variants", nargs="+", help="stage 2 only: run just these variants (partial run, no report)")
    ap.add_argument("--publish-variants", action="store_true",
                    help="copy the stage 2 PLS hist_cal files (H=5/15/30) from results/stage2/preds/ to "
                         "member_e/preds_variants/ after validating them; run --stage2 first")
    args = ap.parse_args(argv)
    if args.publish_variants:
        publish_variants()
        return
    if args.stage2:
        if args.publish:
            raise SystemExit("--publish is for the main result only; stage 2 variants are never published")
        np.random.seed(SEED)
        start = time.perf_counter()
        command = "uv run python -m member_e.pipeline " + " ".join(shlex.quote(a) for a in (argv or sys.argv[1:]))
        print(command, flush=True)
        main_stage2(args, lambda msg: print(msg, flush=True), command, start)
        return
    if args.variants:
        raise SystemExit("--variants needs --stage2")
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
    L += [f"- `{p.relative_to(HERE.parent) if p.is_relative_to(HERE.parent) else p}` {sha256(p)}"
          for p in [*files.values(), *published]]
    L += ["", "Figures: " + ", ".join(f"`member_e/figures/{f}`" for f in figs), "", "## Log", "", "```",
          *lines_log, "```", ""]
    (out / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
