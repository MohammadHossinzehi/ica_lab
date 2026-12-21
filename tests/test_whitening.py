import numpy as np
import pytest

from ica_lab.whitening import covariance, sym_decorrelation, whiten


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    return rng.standard_normal((4, 4)) @ rng.laplace(size=(4, 3000)) + rng.normal(size=(4, 1))


@pytest.mark.parametrize("method", ["pca", "zca"])
def test_whitened_covariance_is_identity(X, method):
    Z, wh = whiten(X, method=method)
    assert np.allclose(Z.mean(axis=1), 0, atol=1e-12)
    assert np.allclose(covariance(Z), np.eye(4), atol=1e-10)


def test_zca_is_symmetric_and_closest_to_identity(X):
    _, wz = whiten(X, method="zca")
    _, wp = whiten(X, method="pca")
    assert np.allclose(wz.K, wz.K.T)
    # Every whitening matrix is R @ K_zca for an orthogonal R. ZCA (R = I)
    # maximises the trace, i.e. is the whitening closest to the identity.
    assert np.trace(wz.K) >= np.trace(wp.K) - 1e-12


def test_dewhitening_round_trip(X):
    Z, wh = whiten(X)
    assert np.allclose(wh.undo(Z), X)
    assert np.allclose(wh.K @ wh.K_inv, np.eye(4))
    assert np.allclose(wh.apply(X), Z)


def test_dimension_reduction_keeps_leading_subspace():
    rng = np.random.default_rng(1)
    S = rng.laplace(size=(2, 4000))
    A = rng.standard_normal((6, 2))
    X = A @ S + 1e-6 * rng.standard_normal((6, 4000))
    Z, wh = whiten(X, n_components=2)
    assert Z.shape == (2, 4000)
    assert np.allclose(covariance(Z), np.eye(2), atol=1e-10)
    assert wh.explained_variance_ratio.sum() > 0.999999
    assert np.allclose(wh.undo(Z), X, atol=1e-4)


def test_rank_deficient_data_is_rejected():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((3, 2)) @ rng.standard_normal((2, 500))
    with pytest.raises(ValueError, match="numerical rank 2"):
        whiten(X)
    Z, _ = whiten(X, n_components=2)
    assert Z.shape[0] == 2


@pytest.mark.parametrize("bad", [np.zeros(5), np.ones((5, 3)), np.array([[1.0, np.nan], [0, 1]])])
def test_input_validation(bad):
    with pytest.raises(ValueError):
        whiten(bad)


def test_zca_rejects_reduction(X):
    with pytest.raises(ValueError):
        whiten(X, n_components=2, method="zca")


def test_sym_decorrelation_is_polar_factor():
    rng = np.random.default_rng(3)
    W = rng.standard_normal((5, 5))
    Q = sym_decorrelation(W)
    assert np.allclose(Q @ Q.T, np.eye(5))
    # polar factor from the SVD: W = U S V^T -> U V^T
    U, _, Vt = np.linalg.svd(W)
    assert np.allclose(Q, U @ Vt)
