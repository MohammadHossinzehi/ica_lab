"""Second order blind identification: AMUSE and SOBI.

These methods ignore higher order statistics entirely. They need the
sources to have *different autocorrelation functions* instead of being non
Gaussian, which means they can separate Gaussian sources (impossible for
FastICA, Infomax or JADE) but fail on sources that are white in time.

For whitened data with z = U s, the symmetrised lagged covariance

    R(tau) = 0.5 (E[z_t z_{t-tau}^T] + E[z_{t-tau} z_t^T])

equals ``U diag(rho_i(tau)) U^T``. AMUSE (Tong et al., 1991) diagonalises a
single lag by eigendecomposition and is exact when the autocorrelations at
that lag are distinct. SOBI (Belouchrani et al., 1997) jointly diagonalises
many lags, which is far more robust to unlucky lag choices and to noise.
"""
from __future__ import annotations

import numpy as np

from ._base import ICAResult, as_data, finish
from .jointdiag import joint_diagonalize
from .whitening import whiten


def lagged_covariance(Z: np.ndarray, tau: int) -> np.ndarray:
    n, T = Z.shape
    if not 0 <= tau < T:
        raise ValueError(f"lag {tau} out of range for {T} samples")
    if tau == 0:
        return Z @ Z.T / T
    C = Z[:, tau:] @ Z[:, :-tau].T / (T - tau)
    return 0.5 * (C + C.T)


def amuse(X, n_components=None, lag=1) -> ICAResult:
    X = as_data(X)
    Z, wh = whiten(X, n_components)
    evals, evecs = np.linalg.eigh(lagged_covariance(Z, lag))
    order = np.argsort(evals)[::-1]
    res = finish(evecs[:, order].T, wh, X, "amuse", n_iter=1, converged=True)
    res.autocorrelations = evals[order]
    return res


def sobi(X, n_components=None, lags=None, tol=1e-10, max_sweeps=200) -> ICAResult:
    """Separate ``X`` with SOBI. ``lags`` defaults to 1..min(100, T//10)."""
    X = as_data(X)
    Z, wh = whiten(X, n_components)
    T = Z.shape[1]
    if lags is None:
        lags = range(1, max(2, min(101, T // 10)))
    lags = [int(t) for t in lags]
    if not lags or min(lags) < 1:
        raise ValueError("lags must be positive integers")
    mats = np.array([lagged_covariance(Z, t) for t in lags])
    V, D, sweeps, ok, hist = joint_diagonalize(mats, tol=tol, max_sweeps=max_sweeps)
    res = finish(V.T, wh, X, "sobi", n_iter=sweeps, converged=ok, history=hist)
    res.lags = lags
    return res
