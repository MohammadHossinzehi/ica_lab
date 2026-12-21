"""Approximate joint diagonalisation of real symmetric matrices.

Given matrices M_1..M_K, find an orthogonal V minimising

    sum_k off(V^T M_k V),   off(A) = sum_{i != j} A_ij^2.

Cardoso and Souloumiac (1996) showed that for a single plane rotation in
coordinates (p, q) the optimal angle has a closed form: stack
g_k = [M_k,pp - M_k,qq,  M_k,pq + M_k,qp] for every k, form the 2x2 Gram
matrix G = sum g_k g_k^T, and take the leading eigenvector of G. In terms
of ton = G_00 - G_11 and toff = G_01 + G_10 that is

    theta = 0.5 atan2(toff, ton + sqrt(ton^2 + toff^2)).

Sweeping over all pairs (a Jacobi sweep) until every rotation is tiny gives
a monotone decrease of the off diagonal criterion. JADE feeds this routine
fourth order cumulant matrices, SOBI feeds it lagged covariances.
"""
from __future__ import annotations

import numpy as np


def off(M: np.ndarray) -> float:
    """Sum of squared off diagonal entries, summed over a stack of matrices."""
    M = np.asarray(M)
    if M.ndim == 2:
        M = M[None]
    mask = ~np.eye(M.shape[-1], dtype=bool)
    return float(np.sum(M[:, mask] ** 2))     # direct sum, no cancellation


def joint_diagonalize(mats, tol=1e-12, max_sweeps=200, V0=None):
    """Return (V, diagonalised stack, n_sweeps, converged, history).

    ``mats`` is a sequence or (K, n, n) array of symmetric matrices. The
    returned V is orthogonal and ``V.T @ M_k @ V`` is as diagonal as possible.
    ``tol`` is the threshold on |sin(theta)| below which a rotation is skipped.
    """
    M = np.array(mats, dtype=float, copy=True)
    if M.ndim == 2:
        M = M[None]
    K, n, n2 = M.shape
    if n != n2:
        raise ValueError("matrices must be square")
    M = 0.5 * (M + M.transpose(0, 2, 1))
    V = np.eye(n) if V0 is None else np.array(V0, dtype=float, copy=True)
    if V0 is not None:
        M = np.einsum("ji,kjl,lm->kim", V, M, V)
    history = [off(M)]
    for sweep in range(1, max_sweeps + 1):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                g = np.vstack([M[:, p, p] - M[:, q, q], M[:, p, q] + M[:, q, p]])
                G = g @ g.T
                ton = G[0, 0] - G[1, 1]
                toff = G[0, 1] + G[1, 0]
                theta = 0.5 * np.arctan2(toff, ton + np.hypot(ton, toff))
                c, s = np.cos(theta), np.sin(theta)
                if abs(s) <= tol:
                    continue
                rotated = True
                R = np.array([[c, -s], [s, c]])
                idx = [p, q]
                M[:, :, idx] = M[:, :, idx] @ R
                M[:, idx, :] = np.einsum("ji,kjl->kil", R, M[:, idx, :])
                V[:, idx] = V[:, idx] @ R
        history.append(off(M))
        if not rotated:
            return V, M, sweep, True, history
    return V, M, max_sweeps, False, history
