import numpy as np
import pytest

from conftest import assert_scaled_permutation
from ica_lab import amari_index, fastica, sir_db
from ica_lab.fastica import CONTRASTS, fastica_whitened
from ica_lab.whitening import whiten


@pytest.mark.parametrize("algorithm", ["symmetric", "deflation"])
@pytest.mark.parametrize("fun", sorted(CONTRASTS))
def test_separates_five_sources(mixture, algorithm, fun):
    S, A, X = mixture
    res = fastica(X, algorithm=algorithm, fun=fun, seed=0)
    assert res.converged
    assert amari_index(res.unmixing, A) < 0.04
    assert sir_db(S, res.sources).min() > 18
    assert_scaled_permutation(res.unmixing @ A, tol=0.12)


@pytest.mark.parametrize("algorithm", ["symmetric", "deflation"])
def test_rotation_is_orthogonal_in_whitened_space(mixture, algorithm):
    _, _, X = mixture
    Z, _ = whiten(X)
    W, *_ = fastica_whitened(Z, algorithm=algorithm, seed=1)
    assert np.allclose(W @ W.T, np.eye(5), atol=1e-10)


def test_estimated_sources_are_white(mixture):
    _, _, X = mixture
    res = fastica(X, seed=2)
    C = res.sources @ res.sources.T / res.sources.shape[1]
    assert np.allclose(C, np.eye(5), atol=1e-8)


def test_fixed_point_is_a_fixed_point(mixture):
    """One more update from the converged solution must not move it."""
    _, _, X = mixture
    Z, _ = whiten(X)
    W, *_ = fastica_whitened(Z, tol=1e-12, max_iter=2000, seed=3)
    W2, n_iter, ok, _ = fastica_whitened(Z, w_init=W, max_iter=1, tol=1e-6)
    assert ok and n_iter == 1
    assert np.allclose(np.abs(np.sum(W * W2, axis=1)), 1, atol=1e-6)


def test_transform_and_inverse(mixture):
    _, _, X = mixture
    res = fastica(X, seed=4)
    assert np.allclose(res.transform(X), res.sources)
    assert np.allclose(res.inverse_transform(res.sources), X)


def test_overdetermined_mixture_with_reduction():
    from ica_lab.signals import make_sources, random_mixing
    S = make_sources(("square", "laplace", "sawtooth"), n_samples=5000, seed=5)
    A = random_mixing(7, 3, seed=6)
    res = fastica(A @ S, n_components=3, seed=0)
    assert res.unmixing.shape == (3, 7)
    assert amari_index(res.unmixing, A) < 0.04


def test_custom_contrast_matches_builtin(mixture):
    _, A, X = mixture
    def mytanh(U, alpha):
        t = np.tanh(U)
        return t, (1 - t * t).mean(axis=-1)
    a = fastica(X, fun=mytanh, seed=9)
    b = fastica(X, fun="logcosh", seed=9)
    assert np.allclose(a.unmixing, b.unmixing)
    assert a.method.endswith("custom")


def test_bad_arguments(mixture):
    _, _, X = mixture
    with pytest.raises(ValueError):
        fastica(X, fun="nope")
    with pytest.raises(ValueError):
        fastica(X, algorithm="parallel")
    with pytest.raises(ValueError):
        fastica(X, w_init=np.eye(3))


def test_agrees_with_scikit_learn(mixture):
    sk = pytest.importorskip("sklearn.decomposition")
    _, A, X = mixture
    ours = fastica(X, seed=0)
    ref = sk.FastICA(n_components=5, whiten="unit-variance", random_state=0, max_iter=1000, tol=1e-6)
    ref.fit(X.T)
    # Both unmixing matrices must invert A up to scaled permutation, so ours
    # times sklearn's mixing must also be a scaled permutation.
    assert amari_index(ours.unmixing, ref.mixing_) < 0.02
    assert amari_index(ref.components_, A) < 0.04
