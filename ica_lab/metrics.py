"""Evaluation of separation quality.

ICA can only recover sources up to permutation, sign and scale, so the
usual error metrics need care:

* ``amari_index`` looks at the global system P = W A. Perfect separation
  means P is a scaled permutation matrix, and the index is 0 exactly then.
  It needs the true mixing matrix but no source alignment.
* ``match_sources`` aligns estimated to true sources by absolute
  correlation with an optimal assignment, then fixes signs.
* ``sir_db`` is the signal to interference ratio after least squares
  rescaling of each aligned estimate.
"""
from __future__ import annotations

import itertools

import numpy as np


def amari_index(W: np.ndarray, A: np.ndarray) -> float:
    """Normalised Amari performance index of the global matrix P = W @ A, in [0, 1]."""
    P = np.abs(np.asarray(W) @ np.asarray(A))
    n, m = P.shape
    if n != m:
        raise ValueError(f"W @ A must be square, got {P.shape}")
    if n == 1:
        return 0.0
    rows = np.sum(P / P.max(axis=1, keepdims=True), axis=1) - 1.0
    cols = np.sum(P / P.max(axis=0, keepdims=True), axis=0) - 1.0
    return float((rows.sum() + cols.sum()) / (2.0 * n * (n - 1)))


def abs_correlation(S_true: np.ndarray, S_est: np.ndarray) -> np.ndarray:
    a = S_true - S_true.mean(axis=1, keepdims=True)
    b = S_est - S_est.mean(axis=1, keepdims=True)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.abs(a @ b.T)


def hungarian(cost: np.ndarray) -> np.ndarray:
    """Minimum cost perfect assignment for a square matrix (O(n^3) potentials method).

    Returns ``col`` with ``col[i]`` the column assigned to row i.
    """
    C = np.asarray(cost, dtype=float)
    n = C.shape[0]
    if C.shape != (n, n):
        raise ValueError("cost matrix must be square")
    INF = float("inf")
    u = np.zeros(n + 1); v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)      # p[j]: row matched to column j (1 based)
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col = np.zeros(n, dtype=int)
    for j in range(1, n + 1):
        col[p[j] - 1] = j - 1
    return col


def brute_force_assignment(cost: np.ndarray) -> np.ndarray:
    """Exhaustive oracle for ``hungarian``; only for small n."""
    n = cost.shape[0]
    best, arg = np.inf, None
    for perm in itertools.permutations(range(n)):
        c = sum(cost[i, perm[i]] for i in range(n))
        if c < best:
            best, arg = c, perm
    return np.array(arg)


def match_sources(S_true: np.ndarray, S_est: np.ndarray):
    """Align estimated sources to true ones.

    Returns ``(aligned, perm, signs, corr)`` where ``aligned[i]`` is the
    estimate matched to true source i, rescaled to unit variance with the
    sign that makes its correlation positive, and ``corr[i]`` is the absolute
    correlation achieved.
    """
    S_true = np.asarray(S_true, float); S_est = np.asarray(S_est, float)
    if S_est.shape[0] < S_true.shape[0]:
        raise ValueError("fewer estimated sources than true sources")
    R = abs_correlation(S_true, S_est)
    n, m = R.shape
    cost = -np.vstack([R, np.zeros((m - n, m))]) if m > n else -R
    perm = hungarian(cost)[:n]
    a = S_true - S_true.mean(axis=1, keepdims=True)
    b = S_est[perm] - S_est[perm].mean(axis=1, keepdims=True)
    signs = np.sign(np.sum(a * b, axis=1)); signs[signs == 0] = 1
    aligned = signs[:, None] * b / b.std(axis=1, keepdims=True)
    return aligned, perm, signs, R[np.arange(n), perm]


def sir_db(S_true: np.ndarray, S_est: np.ndarray) -> np.ndarray:
    """Per source signal to interference ratio in dB after alignment and LS scaling."""
    aligned, *_ = match_sources(S_true, S_est)
    s = S_true - S_true.mean(axis=1, keepdims=True)
    out = []
    for si, ei in zip(s, aligned):
        scale = (ei @ si) / (ei @ ei)
        err = si - scale * ei
        out.append(10 * np.log10((si @ si) / max(err @ err, np.finfo(float).tiny)))
    return np.array(out)


def excess_kurtosis(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, float)
    c = S - S.mean(axis=-1, keepdims=True)
    return (c ** 4).mean(axis=-1) / (c ** 2).mean(axis=-1) ** 2 - 3.0


def negentropy(S: np.ndarray, seed: int = 0) -> np.ndarray:
    """Hyvarinen's log cosh negentropy approximation per row, after standardising."""
    S = np.asarray(S, float)
    z = (S - S.mean(axis=-1, keepdims=True)) / S.std(axis=-1, keepdims=True)
    G = lambda u: np.log(np.cosh(u))
    # E G(nu) for nu ~ N(0, 1), by Gauss Hermite quadrature (exact to ~1e-15).
    x, w = np.polynomial.hermite_e.hermegauss(80)
    EG = float(np.sum(w * G(x)) / np.sqrt(2 * np.pi))
    return (G(z).mean(axis=-1) - EG) ** 2
