"""Tests for the PLS / PCR component paths in member_e.pipeline.  Run: uv run --with pytest pytest member_e/test_pipeline.py

Synthetic data is used here only (never in the pipeline): 45 collinear columns (condition number about 240).
PLS with k = p matches OLS less tightly as the condition number grows (the Krylov basis degrades: about
1e-8 relative at 2,400 and 2e-8 at 6,000), so the real-data k = 45 check is reported by the pipeline, not asserted here.
"""
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from member_e.pipeline import K_GRIDS, PATH_KS, PathFit, pcr_path_coefs, pls_path_coefs

P = 45
RTOL = 1e-8


def synthetic(n=3000, p=P, seed=42):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 8))
    X = latent @ rng.normal(size=(8, p)) + 0.05 * rng.normal(size=(n, p))   # nearly collinear
    X[:, :5] += rng.normal(size=(n, 5))                                       # some independent columns
    X = X * rng.uniform(0.1, 10, size=p) + rng.normal(size=p)                 # unequal scales and means
    y = X @ rng.normal(size=p) * 0.05 + latent[:, 3] + rng.normal(size=n)
    Xs = StandardScaler().fit_transform(X)
    return Xs, y


def rel_err(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


@pytest.fixture(scope="module")
def data():
    Xs, y = synthetic()
    Xnew, _ = synthetic(n=500, seed=7)
    return Xs, y, Xnew


@pytest.mark.parametrize("k", [1, 3, 10, 30])
def test_pls_path_equals_fresh_fit(data, k):
    Xs, y, Xnew = data
    big = PLSRegression(n_components=30, scale=False).fit(Xs, y)
    beta = pls_path_coefs(big, [k])[:, 0]
    path = (Xnew - big._x_mean) @ beta + big.intercept_[0]
    fresh = np.ravel(PLSRegression(n_components=k, scale=False).fit(Xs, y).predict(Xnew))
    assert rel_err(path, fresh) < RTOL


@pytest.mark.parametrize("k", [1, 3, 10, 30])
def test_pcr_path_equals_fresh_fit(data, k):
    Xs, y, Xnew = data
    pca = PCA(n_components=P, svd_solver="full").fit(Xs)
    beta = pcr_path_coefs(pca, Xs, y, [k])[:, 0]
    path = (Xnew - pca.mean_) @ beta + y.mean()
    pk = PCA(n_components=k, svd_solver="full").fit(Xs)
    fresh = LinearRegression().fit(pk.transform(Xs), y).predict(pk.transform(Xnew))
    assert rel_err(path, fresh) < RTOL


def test_k_equals_p_is_ols(data):
    Xs, y, Xnew = data
    ols = LinearRegression().fit(Xs, y).predict(Xnew)
    pls = PLSRegression(n_components=P, scale=False).fit(Xs, y)
    pls_pred = (Xnew - pls._x_mean) @ pls_path_coefs(pls, [P])[:, 0] + pls.intercept_[0]
    pca = PCA(n_components=P, svd_solver="full").fit(Xs)
    pcr_pred = (Xnew - pca.mean_) @ pcr_path_coefs(pca, Xs, y, [P])[:, 0] + y.mean()
    assert rel_err(pcr_pred, ols) < RTOL
    assert rel_err(pls_pred, ols) < RTOL


def test_pathfit_predict_matches(data):
    """PathFit (scaler inside, both models) gives the same predictions as the pieces above, and its k = 45 is OLS."""
    Xs, y, Xnew = data
    X_raw = Xs * 3.0 + 1.0
    fit = PathFit(X_raw, y, ("pls", "pcr"))
    pred = fit.predict(Xnew * 3.0 + 1.0)
    for m in ("pls", "pcr"):
        assert pred[m].shape == (len(Xnew), P)   # every k = 1..45 on the path
        assert rel_err(pred[m][:, -1], pred["ols"]) < RTOL
    fresh = np.ravel(PLSRegression(n_components=10, scale=False).fit(Xs, y).predict(Xnew))
    assert rel_err(pred["pls"][:, 9], fresh) < RTOL


def test_grids():
    """Per-model grids: PLS 1-30, PCR 1-45 (k = 45 = OLS is a PCR candidate); both are prefixes of the path."""
    assert K_GRIDS["pls"] == tuple(range(1, 31)) and K_GRIDS["pcr"] == tuple(range(1, P + 1))
    for grid in K_GRIDS.values():
        assert PATH_KS[:len(grid)] == grid


# ---- stage 2 -------------------------------------------------------------------------------------------------

from member_b.feature_table import FEATURES  # noqa: E402
from member_e.pipeline import VARIANTS, make_scaler, raw_dummy_mask, variant_columns  # noqa: E402

TOD = ["cal_tod_1030", "cal_tod_1100", "cal_tod_1130", "cal_tod_1200", "cal_tod_1230", "cal_tod_1300",
       "cal_tod_1330", "cal_tod_1400", "cal_tod_1430", "cal_tod_1500", "cal_tod_1530"]
HIST = ["hist_log_rv_prev_day", "hist_log_rv_prev_lasthour", "hist_log_rv_prev_5d", "hist_log_abs_gap"]
IX = [c.replace("cal_tod_", "ix_tod_") for c in TOD]


def expected_columns(H):
    close, fomc = [f"cal_close_overlap_{H}"], [f"cal_fomc_in_window_{H}", "cal_fomc_after"]
    f = list(FEATURES)
    hist_cal = f + HIST + TOD + close + fomc
    return {
        "main": f, "tod": f + TOD, "tod_close": f + TOD + close, "cal": f + TOD + close + fomc,
        "hist": f + HIST, "hist_cal": hist_cal, "hist_cal_ix": hist_cal + IX + [f"ix_close_overlap_{H}"],
        "hist_cal_minus_history": f + TOD + close + fomc, "hist_cal_minus_tod": f + HIST + close + fomc,
        "hist_cal_minus_close": f + HIST + TOD + fomc, "hist_cal_minus_fomc": f + HIST + TOD + close,
        "hist_cal_rawdummies": hist_cal,
    }


@pytest.mark.parametrize("H", [5, 15, 30])
def test_variant_columns_exact(H):
    exp = expected_columns(H)
    assert set(exp) == set(VARIANTS)
    for v in VARIANTS:
        assert variant_columns(v, H) == exp[v], v
    assert len(exp["hist_cal"]) == 63 and len(exp["hist_cal_ix"]) == 75
    banned = ("rv_fwd_", "y_", "target_valid_", "source_edge_unavailable", "hist_log_rv_slope_5d",
              "cal_minutes", "tick_", "hist_curve_", "hist_prev_curve_")
    for v in VARIANTS:
        assert not [c for c in variant_columns(v, H) if c.startswith(banned)], v


def test_rawdummies_scaling():
    """Only cal_tod_* and cal_fomc_* skip the division by std; every column is centered on training-fold means."""
    cols = variant_columns("hist_cal_rawdummies", 15)
    mask = raw_dummy_mask("hist_cal_rawdummies", cols)
    dummies = {c for c in cols if c.startswith(("cal_tod_", "cal_fomc_"))}
    assert {c for c, m in zip(cols, mask) if m} == dummies and len(dummies) == 13
    assert "cal_close_overlap_15" not in dummies
    assert raw_dummy_mask("hist_cal", variant_columns("hist_cal", 15)) is None

    rng = np.random.default_rng(42)
    n = 4000
    X = rng.normal(size=(n, len(cols))) * rng.uniform(0.5, 5, size=len(cols)) + rng.normal(size=len(cols))
    X[:, mask] = (rng.uniform(size=(n, mask.sum())) < 0.08).astype(float)   # sparse 0/1 columns
    train = np.arange(n) < 3000
    sc = make_scaler(X[train], mask)
    np.testing.assert_allclose(sc.mean_, X[train].mean(axis=0), rtol=0, atol=1e-12)     # training-fold means
    np.testing.assert_array_equal(sc.scale_[mask], 1.0)
    np.testing.assert_allclose(sc.scale_[~mask], X[train][:, ~mask].std(axis=0), rtol=1e-12)
    Z = sc.transform(X[~train])
    np.testing.assert_allclose(Z[:, mask], X[~train][:, mask] - X[train][:, mask].mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(Z[:, ~mask], (X[~train][:, ~mask] - X[train][:, ~mask].mean(axis=0))
                               / X[train][:, ~mask].std(axis=0), rtol=1e-10, atol=1e-12)
