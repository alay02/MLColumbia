"""Tests for the PLS / PCR component paths in member_e.pipeline.  Run: uv run pytest member_e/test_pipeline.py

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
