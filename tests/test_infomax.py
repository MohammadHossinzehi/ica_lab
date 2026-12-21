import numpy as np
import pytest

from ica_lab import amari_index, infomax
from ica_lab.infomax import source_signs
from ica_lab.signals import make_sources, random_mixing


def test_switching_rule_classifies_densities():
    rng = np.random.default_rng(0)
    n = 200_000
    U = np.vstack([
        rng.laplace(size=n) / np.sqrt(2),                     # super Gaussian
        rng.uniform(-np.sqrt(3), np.sqrt(3), n),              # sub Gaussian
        np.sign(rng.standard_normal(n)),                      # binary, sub Gaussian
        rng.standard_t(6, n) / np.sqrt(1.5),                  # super Gaussian
    ])
    assert list(source_signs(U)) == [1, -1, -1, 1]


def test_extended_separates_mixed_sub_and_super(mixture):
    S, A, X = mixture
    res = infomax(X, seed=0)
    assert res.converged
    assert amari_index(res.unmixing, A) < 0.04
    assert list(res.source_signs).count(1) >= 1 and list(res.source_signs).count(-1) >= 1


def test_original_infomax_fails_on_sub_gaussian_sources():
    """The reason the extended version exists."""
    S = make_sources(("uniform", "square", "uniform"), n_samples=6000, seed=1)
    A = random_mixing(3, seed=2)
    X = A @ S
    plain = amari_index(infomax(X, extended=False, seed=0, max_epochs=200).unmixing, A)
    ext = amari_index(infomax(X, extended=True, seed=0).unmixing, A)
    assert ext < 0.03
    assert plain > 5 * ext


def test_super_gaussian_only():
    S = make_sources(("laplace", "spikes", "student"), n_samples=6000, seed=3)
    A = random_mixing(3, seed=4)
    res = infomax(A @ S, extended=False, seed=0)
    assert amari_index(res.unmixing, A) < 0.05


def test_divergence_recovers_with_smaller_step(mixture):
    _, A, X = mixture
    res = infomax(X, lr=5.0, seed=0, max_epochs=800)
    assert np.all(np.isfinite(res.unmixing))
    assert any(np.isinf(h) for h in res.history)
    assert amari_index(res.unmixing, A) < 0.06
