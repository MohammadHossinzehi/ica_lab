import numpy as np
import pytest

from ica_lab.signals import make_sources, random_mixing


@pytest.fixture(scope="session")
def mixture():
    S = make_sources(("sine", "square", "sawtooth", "laplace", "uniform"), n_samples=6000, seed=7)
    A = random_mixing(5, cond_max=15, seed=8)
    return S, A, A @ S


def assert_scaled_permutation(P, tol):
    """P is a scaled permutation: each row and column dominated by one entry."""
    Q = np.abs(P) / np.abs(P).max(axis=1, keepdims=True)
    assert np.all(np.sort(Q, axis=1)[:, -2] < tol), Q
    assert sorted(np.argmax(np.abs(P), axis=1)) == list(range(P.shape[0]))
