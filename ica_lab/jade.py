"""JADE: Joint Approximate Diagonalisation of Eigenmatrices (Cardoso and Souloumiac, 1993).

For whitened data z the fourth order cumulant tensor
``Q_ijkl = cum(z_i, z_j, z_k, z_l)`` defines, for any matrix M, the
cumulant matrix

    Q(M) = E[(z^T M z) z z^T] - M - M^T - tr(M) I      (since cov(z) = I).

If z = U s with orthogonal U and independent s, every cumulant matrix is
``U diag(kurt_i (u_i^T M u_i)) U^T``, so U jointly diagonalises all of
them. JADE computes Q(M) for a basis of symmetric matrices and hands the
set to the Jacobi joint diagonaliser. It uses no iteration over data
beyond computing the cumulants, has no step size and no initialisation, and
its result is deterministic.

The cost is O(n^4 T) for the cumulants, so JADE is the right tool for
tens of channels, not hundreds.
"""
from __future__ import annotations

import numpy as np

from ._base import ICAResult, as_data, finish
from .jointdiag import joint_diagonalize
from .whitening import whiten


def cumulant_matrix(Z: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Q(M) for whitened Z (n, T) under the assumption cov(Z) = I."""
    n, T = Z.shape
    q = np.einsum("it,ij,jt->t", Z, M, Z)          # z^T M z per sample
    E = (Z * q) @ Z.T / T
    return E - M - M.T - np.trace(M) * np.eye(n)


def cumulant_matrices(Z: np.ndarray) -> np.ndarray:
    """Cumulant matrices for the orthonormal basis of symmetric matrices.

    The basis is ``e_i e_i^T`` and ``(e_i e_j^T + e_j e_i^T) / sqrt(2)`` for
    i < j: n(n+1)/2 matrices that together carry every fourth order cumulant.
    """
    n = Z.shape[0]
    out = []
    for i in range(n):
        M = np.zeros((n, n)); M[i, i] = 1.0
        out.append(cumulant_matrix(Z, M))
        for j in range(i + 1, n):
            M = np.zeros((n, n)); M[i, j] = M[j, i] = 1.0 / np.sqrt(2.0)
            out.append(cumulant_matrix(Z, M))
    return np.array(out)


def jade(X, n_components=None, tol=None, max_sweeps=200) -> ICAResult:
    """Separate ``X`` (channels, samples) with JADE."""
    X = as_data(X)
    Z, wh = whiten(X, n_components)
    T = Z.shape[1]
    tol = 1.0 / np.sqrt(T) / 100.0 if tol is None else tol   # Cardoso's default
    V, D, sweeps, ok, hist = joint_diagonalize(cumulant_matrices(Z), tol=tol, max_sweeps=max_sweeps)
    W = V.T
    # Order by decreasing energy of the joint diagonal (most non Gaussian first)
    # and fix the sign so the largest loading of each mixing column is positive.
    energy = np.sum(np.einsum("kii->ki", D) ** 2, axis=0)
    W = W[np.argsort(energy)[::-1]]
    res = finish(W, wh, X, "jade", n_iter=sweeps, converged=ok, history=hist)
    _fix_signs(res)
    return res


def _fix_signs(res: ICAResult) -> None:
    A = res.mixing
    s = np.sign(A[np.argmax(np.abs(A), axis=0), np.arange(A.shape[1])])
    s[s == 0] = 1.0
    res.mixing = A * s
    res.unmixing = res.unmixing * s[:, None]
    res.sources = res.sources * s[:, None]
