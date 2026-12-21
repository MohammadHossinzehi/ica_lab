import numpy as np
import pytest

from ica_lab.metrics import (amari_index, brute_force_assignment, excess_kurtosis,
                             hungarian, match_sources, negentropy, sir_db)


def test_amari_zero_for_scaled_permutations():
    rng = np.random.default_rng(0)
    for n in range(1, 7):
        P = np.eye(n)[rng.permutation(n)] * rng.uniform(-5, 5, n)
        A = rng.standard_normal((n, n))
        assert amari_index(P @ np.linalg.inv(A), A) == pytest.approx(0, abs=1e-12)


def test_amari_bounds_and_worst_case():
    rng = np.random.default_rng(1)
    for _ in range(50):
        v = amari_index(rng.standard_normal((4, 4)), np.eye(4))
        assert 0 < v <= 1
    assert amari_index(np.ones((4, 4)), np.eye(4)) == pytest.approx(1.0)


def test_amari_rejects_non_square():
    with pytest.raises(ValueError):
        amari_index(np.ones((2, 3)), np.ones((3, 3)))


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
def test_hungarian_matches_brute_force(n):
    rng = np.random.default_rng(n)
    for _ in range(20):
        C = rng.standard_normal((n, n))
        h, b = hungarian(C), brute_force_assignment(C)
        assert C[np.arange(n), h].sum() == pytest.approx(C[np.arange(n), b].sum())
        assert sorted(h) == list(range(n))


def test_hungarian_with_ties():
    C = np.zeros((4, 4))
    assert sorted(hungarian(C)) == [0, 1, 2, 3]


def test_match_sources_recovers_permutation_and_sign():
    rng = np.random.default_rng(2)
    S = rng.laplace(size=(4, 3000))
    perm = np.array([2, 0, 3, 1]); signs = np.array([1, -1, -1, 1])
    S_est = np.empty_like(S)
    S_est[perm] = (signs[:, None] * 3.0) * S
    aligned, p, s, corr = match_sources(S, S_est)
    assert np.array_equal(p, perm)
    assert np.array_equal(s, signs)
    assert np.allclose(corr, 1)
    assert np.allclose(aligned, (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True))


def test_match_sources_with_extra_estimates():
    rng = np.random.default_rng(3)
    S = rng.laplace(size=(2, 2000))
    S_est = np.vstack([rng.laplace(size=2000), S[1], -S[0]])
    _, p, s, _ = match_sources(S, S_est)
    assert list(p) == [2, 1] and list(s) == [-1, 1]


def test_sir_decreases_with_crosstalk():
    rng = np.random.default_rng(4)
    S = rng.laplace(size=(2, 5000))
    sirs = [sir_db(S, np.array([[1, e], [e, 1]]) @ S).mean() for e in (0.01, 0.1, 0.3)]
    assert sirs[0] > sirs[1] > sirs[2]
    assert sirs[0] == pytest.approx(40, abs=1.0)    # 20 log10(1 / 0.01)


def test_kurtosis_and_negentropy():
    rng = np.random.default_rng(5)
    n = 400_000
    S = np.vstack([rng.standard_normal(n), rng.laplace(size=n), rng.uniform(size=n)])
    k = excess_kurtosis(S)
    assert k == pytest.approx([0, 3, -1.2], abs=0.08)
    J = negentropy(S)
    assert J[0] < 1e-5 and J[1] > 1e-4 and J[2] > 1e-4
