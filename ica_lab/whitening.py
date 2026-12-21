"""Centring and whitening.

Every ICA algorithm here works on whitened data ``Z = K (X - mean)`` with
``cov(Z) = I``. After whitening the remaining unknown is an orthogonal
rotation, which halves the number of free parameters and makes the
fixed point iterations of FastICA and the Jacobi sweeps of JADE and SOBI
well defined.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._base import as_data


@dataclass
class Whitening:
    K: np.ndarray          # (k, n) whitening matrix
    K_inv: np.ndarray      # (n, k) dewhitening matrix, K @ K_inv = I_k
    mean: np.ndarray       # (n,)
    eigenvalues: np.ndarray  # covariance spectrum, descending
    method: str

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.K @ (np.asarray(X, float) - self.mean[:, None])

    def undo(self, Z: np.ndarray) -> np.ndarray:
        return self.K_inv @ Z + self.mean[:, None]

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        k = self.K.shape[0]
        return self.eigenvalues[:k] / self.eigenvalues.sum()


def covariance(X: np.ndarray) -> np.ndarray:
    """Biased sample covariance of centred data (channels, samples)."""
    return (X @ X.T) / X.shape[1]


def whiten(X, n_components: int | None = None, method: str = "pca",
           rank_tol: float = 1e-10) -> tuple[np.ndarray, Whitening]:
    """Centre and whiten ``X``.

    Parameters
    ----------
    X : (n_channels, n_samples)
    n_components : keep only the leading principal subspace. This is how
        overdetermined problems (more sensors than sources) are reduced.
    method : ``"pca"`` gives ``K = D^{-1/2} E^T``. ``"zca"`` gives the
        symmetric ``K = E D^{-1/2} E^T``, the whitening closest to the
        identity, which keeps each channel near its own sensor. ZCA is only
        defined for the full dimension.
    rank_tol : eigenvalues below ``rank_tol * largest`` count as zero; asking
        for more components than the numerical rank is an error rather than
        a silent division by almost zero.
    """
    X = as_data(X)
    n = X.shape[0]
    mean = X.mean(axis=1)
    Xc = X - mean[:, None]
    evals, evecs = np.linalg.eigh(covariance(Xc))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    evals = np.clip(evals, 0.0, None)

    rank = int(np.sum(evals > rank_tol * max(evals[0], np.finfo(float).tiny)))
    k = n if n_components is None else int(n_components)
    if not 1 <= k <= n:
        raise ValueError(f"n_components must be in [1, {n}], got {k}")
    if k > rank:
        raise ValueError(
            f"requested {k} components but the data covariance has numerical rank {rank}; "
            "pass n_components to reduce the dimension"
        )

    E, d = evecs[:, :k], evals[:k]
    if method == "pca":
        K = (E / np.sqrt(d)).T
        K_inv = E * np.sqrt(d)
    elif method == "zca":
        if k != n:
            raise ValueError("ZCA whitening requires the full dimension")
        K = (E / np.sqrt(d)) @ E.T
        K_inv = (E * np.sqrt(d)) @ E.T
    else:
        raise ValueError(f"unknown whitening method {method!r}")

    wh = Whitening(K=K, K_inv=K_inv, mean=mean, eigenvalues=evals, method=method)
    return K @ Xc, wh


def sym_decorrelation(W: np.ndarray) -> np.ndarray:
    """Return ``(W W^T)^{-1/2} W``, the orthogonal matrix closest to ``W``.

    This is the polar factor of ``W`` and the step that keeps symmetric
    FastICA on the orthogonal group without favouring any one row.
    """
    s, u = np.linalg.eigh(W @ W.T)
    s = np.clip(s, np.finfo(float).tiny, None)
    return (u / np.sqrt(s)) @ u.T @ W
