"""Synthetic sources and mixing matrices for experiments and tests."""
from __future__ import annotations

import numpy as np

KINDS = ("sine", "square", "sawtooth", "laplace", "uniform", "chirp", "spikes", "student")


def _standardise(S):
    S = S - S.mean(axis=1, keepdims=True)
    return S / S.std(axis=1, keepdims=True)


def source(kind: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n_samples) / n_samples
    f = rng.uniform(3, 30)
    ph = rng.uniform(0, 2 * np.pi)
    if kind == "sine":
        return np.sin(2 * np.pi * f * t + ph)
    if kind == "square":
        return np.sign(np.sin(2 * np.pi * f * t + ph)) + 1e-12
    if kind == "sawtooth":
        return 2 * ((f * t + ph / (2 * np.pi)) % 1.0) - 1
    if kind == "laplace":
        return rng.laplace(size=n_samples)
    if kind == "uniform":
        return rng.uniform(-1, 1, size=n_samples)
    if kind == "chirp":
        return np.sin(2 * np.pi * (f * t + 40 * t * t) + ph)
    if kind == "spikes":
        x = 0.05 * rng.standard_normal(n_samples)
        idx = rng.choice(n_samples, size=max(1, n_samples // 100), replace=False)
        x[idx] += rng.choice([-1, 1], size=idx.size) * rng.uniform(2, 5, size=idx.size)
        return x
    if kind == "student":
        return rng.standard_t(df=5, size=n_samples)
    raise ValueError(f"unknown source kind {kind!r}")


def make_sources(kinds=("sine", "square", "sawtooth", "laplace", "uniform"),
                 n_samples=5000, seed=None) -> np.ndarray:
    """Independent, standardised, non Gaussian sources, shape (len(kinds), n_samples)."""
    rng = np.random.default_rng(seed)
    return _standardise(np.vstack([source(k, n_samples, rng) for k in kinds]))


def ar_gaussian_sources(coeffs=(0.95, 0.6, -0.5, 0.2), n_samples=5000, seed=None) -> np.ndarray:
    """Gaussian AR(1) sources with distinct autocorrelations.

    Higher order methods cannot separate these (Gaussian sources are only
    identifiable up to rotation) but SOBI and AMUSE can, because each source
    has a different spectrum.
    """
    rng = np.random.default_rng(seed)
    S = np.zeros((len(coeffs), n_samples))
    e = rng.standard_normal(S.shape)
    for i, a in enumerate(coeffs):
        for t in range(1, n_samples):
            S[i, t] = a * S[i, t - 1] + e[i, t]
    return _standardise(S)


def random_mixing(n_obs: int, n_src: int | None = None, cond_max: float = 20.0,
                  seed=None) -> np.ndarray:
    """Random mixing matrix with condition number at most ``cond_max``.

    The singular values are drawn log uniformly in [1, cond_max] so the
    difficulty is controlled rather than left to chance.
    """
    rng = np.random.default_rng(seed)
    n_src = n_obs if n_src is None else n_src
    if n_obs < n_src:
        raise ValueError("underdetermined mixtures (fewer sensors than sources) are not supported")
    U, _ = np.linalg.qr(rng.standard_normal((n_obs, n_src)))
    V, _ = np.linalg.qr(rng.standard_normal((n_src, n_src)))
    s = np.exp(rng.uniform(0, np.log(cond_max), size=n_src))
    s[0], s[-1] = 1.0, cond_max if n_src > 1 else 1.0
    return (U * s) @ V.T
