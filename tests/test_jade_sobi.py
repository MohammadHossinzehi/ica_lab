import numpy as np
import pytest

from conftest import assert_scaled_permutation
from ica_lab import amari_index, amuse, fastica, jade, joint_diagonalize, off, sobi
from ica_lab.jade import cumulant_matrices, cumulant_matrix
from ica_lab.signals import ar_gaussian_sources, make_sources, random_mixing
from ica_lab.whitening import whiten


def _random_orthogonal(n, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return q * np.sign(np.diag(r))


# joint diagonalisation ---------------------------------------------------

@pytest.mark.parametrize("n,K", [(2, 1), (3, 4), (6, 10), (8, 3)])
def test_exact_joint_diagonalisation(n, K):
    U = _random_orthogonal(n, n * 10 + K)
    rng = np.random.default_rng(K)
    mats = [U @ np.diag(rng.standard_normal(n)) @ U.T for _ in range(K)]
    V, D, sweeps, ok, hist = joint_diagonalize(mats)
    assert ok
    assert off(D) < 1e-20 * max(1.0, off(np.array(mats)))
    assert np.allclose(V.T @ V, np.eye(n))
    # V recovers U up to signed permutation
    assert_scaled_permutation(V.T @ U, tol=1e-6)
    assert np.allclose(np.einsum("ji,kjl,lm->kim", V, np.array(mats), V), D, atol=1e-10)


def test_off_criterion_never_increases():
    rng = np.random.default_rng(1)
    mats = []
    for _ in range(6):
        B = rng.standard_normal((5, 5))
        mats.append(B + B.T)                                 # not jointly diagonalisable
    _, _, _, _, hist = joint_diagonalize(mats)
    assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:]))
    assert hist[-1] < hist[0]


def test_single_matrix_matches_eigendecomposition():
    rng = np.random.default_rng(2)
    B = rng.standard_normal((5, 5)); M = B + B.T
    V, D, *_ = joint_diagonalize([M])
    assert np.allclose(np.sort(np.diag(D[0])), np.linalg.eigvalsh(M))


def test_warm_start():
    U = _random_orthogonal(4, 3)
    mats = [U @ np.diag(d) @ U.T for d in np.random.default_rng(4).standard_normal((3, 4))]
    V, D, sweeps, ok, _ = joint_diagonalize(mats, V0=U)
    assert ok and sweeps == 1


# JADE -------------------------------------------------------------------

def test_cumulant_matrix_of_gaussian_is_near_zero():
    Z = np.random.default_rng(5).standard_normal((3, 200_000))
    Z, _ = whiten(Z)
    assert np.abs(cumulant_matrices(Z)).max() < 0.05


def test_cumulant_matrix_formula_for_independent_sources():
    """For independent unit variance sources Q(e_i e_i^T) = kurt_i e_i e_i^T."""
    S = make_sources(("uniform", "laplace", "square"), n_samples=400_000, seed=6)
    S = S - S.mean(1, keepdims=True)
    k = (S ** 4).mean(1) - 3
    for i in range(3):
        M = np.zeros((3, 3)); M[i, i] = 1
        Q = cumulant_matrix(S, M)
        expected = np.zeros((3, 3)); expected[i, i] = k[i]
        assert np.allclose(Q, expected, atol=0.05)


def test_jade_separates(mixture):
    S, A, X = mixture
    res = jade(X)
    assert res.converged
    assert amari_index(res.unmixing, A) < 0.04
    assert_scaled_permutation(res.unmixing @ A, tol=0.12)


def test_jade_is_deterministic(mixture):
    _, _, X = mixture
    assert np.array_equal(jade(X).unmixing, jade(X).unmixing)


def test_jade_agrees_with_fastica(mixture):
    _, _, X = mixture
    assert amari_index(jade(X).unmixing, fastica(X, seed=0).mixing) < 0.04


# second order methods ---------------------------------------------------

@pytest.fixture(scope="module")
def gaussian_ar():
    S = ar_gaussian_sources((0.95, 0.6, -0.5, 0.2), n_samples=8000, seed=11)
    A = random_mixing(4, seed=12)
    return S, A, A @ S


def test_sobi_separates_gaussian_sources(gaussian_ar):
    _, A, X = gaussian_ar
    assert amari_index(sobi(X).unmixing, A) < 0.04


def test_amuse_separates_gaussian_sources(gaussian_ar):
    _, A, X = gaussian_ar
    res = amuse(X, lag=1)
    assert amari_index(res.unmixing, A) < 0.04
    # eigenvalues are the lag one autocorrelations, sorted
    assert np.allclose(res.autocorrelations, [0.95, 0.6, 0.2, -0.5], atol=0.05)


def test_higher_order_methods_fail_on_gaussian_sources(gaussian_ar):
    """Gaussian sources are only identifiable through their spectra."""
    _, A, X = gaussian_ar
    s = amari_index(sobi(X).unmixing, A)
    assert amari_index(fastica(X, seed=0, max_iter=200).unmixing, A) > 4 * s
    assert amari_index(jade(X).unmixing, A) > 4 * s


def test_amuse_fails_with_equal_autocorrelation_but_sobi_does_not():
    """Two AR(2) processes share rho(1) but differ at other lags."""
    rng = np.random.default_rng(13)
    T = 20000
    # rho(1) = a1 / (1 - a2) for AR(2); both equal 0.5 here.
    params = [(0.5, 0.0), (0.25, 0.5)]
    S = np.zeros((2, T)); e = rng.standard_normal((2, T))
    for i, (a1, a2) in enumerate(params):
        for t in range(2, T):
            S[i, t] = a1 * S[i, t - 1] + a2 * S[i, t - 2] + e[i, t]
    S = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    A = random_mixing(2, seed=14)
    X = A @ S
    assert amari_index(sobi(X, lags=range(1, 20)).unmixing, A) < 0.05
    assert amari_index(amuse(X, lag=1).unmixing, A) > 0.1


def test_sobi_rejects_bad_lags(gaussian_ar):
    _, _, X = gaussian_ar
    with pytest.raises(ValueError):
        sobi(X, lags=[0, 1])
