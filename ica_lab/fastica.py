"""FastICA (Hyvarinen and Oja, 1997; Hyvarinen, 1999).

On whitened data ``z`` FastICA maximises an approximation of negentropy

    J(w) ~ [E G(w^T z) - E G(nu)]^2,   nu ~ N(0, 1),   ||w|| = 1

with the approximate Newton step

    w+ = E[z g(w^T z)] - E[g'(w^T z)] w,   then renormalise,

where ``g = G'``. The step is a fixed point iteration with cubic (kurtosis)
or quadratic (general contrast) local convergence, which is why the
algorithm usually needs a handful of iterations where gradient methods need
hundreds.

Two ways to extract several components are provided:

* deflation: estimate one row at a time and Gram Schmidt it against the
  rows already found. Errors in early rows propagate to later ones.
* symmetric: update every row in parallel and project back onto the
  orthogonal group with ``(W W^T)^{-1/2} W``. No row is privileged.
"""
from __future__ import annotations

import numpy as np

from ._base import ICAResult, as_data, finish
from .whitening import sym_decorrelation, whiten


# Contrast functions: each returns (g(u), mean over samples of g'(u)) row wise.

def _logcosh(U, alpha=1.0):
    t = np.tanh(alpha * U)
    return t, alpha * (1.0 - t * t).mean(axis=-1)


def _exp(U, alpha=None):
    e = np.exp(-0.5 * U * U)
    return U * e, ((1.0 - U * U) * e).mean(axis=-1)


def _cube(U, alpha=None):
    return U ** 3, 3.0 * (U * U).mean(axis=-1)


CONTRASTS = {"logcosh": _logcosh, "exp": _exp, "cube": _cube}


def _contrast(fun):
    if callable(fun):
        return fun
    try:
        return CONTRASTS[fun]
    except KeyError:
        raise ValueError(f"unknown contrast {fun!r}; choose from {sorted(CONTRASTS)}") from None


def _random_orthogonal(k, rng):
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    return q * np.sign(np.diag(r))


def fastica_whitened(Z, algorithm="symmetric", fun="logcosh", alpha=1.0,
                     max_iter=400, tol=1e-6, w_init=None, seed=None):
    """Run FastICA on data that is already white. Returns (W, n_iter, converged, history)."""
    k, T = Z.shape
    g = _contrast(fun)
    rng = np.random.default_rng(seed)
    W0 = _random_orthogonal(k, rng) if w_init is None else np.asarray(w_init, float)
    if W0.shape != (k, k):
        raise ValueError(f"w_init must have shape {(k, k)}")

    if algorithm == "symmetric":
        W = sym_decorrelation(W0)
        history = []
        for it in range(1, max_iter + 1):
            gu, gpu = g(W @ Z, alpha)
            W1 = sym_decorrelation(gu @ Z.T / T - gpu[:, None] * W)
            # W1 and W are both orthogonal; at a fixed point each row of W1
            # equals the matching row of W up to sign.
            lim = float(np.max(np.abs(np.abs(np.einsum("ij,ij->i", W1, W)) - 1.0)))
            history.append(lim)
            W = W1
            if lim < tol:
                return W, it, True, history
        return W, max_iter, False, history

    if algorithm == "deflation":
        W = np.zeros((k, k))
        history, total, ok = [], 0, True
        for p in range(k):
            w = W0[p].copy()
            w -= W[:p].T @ (W[:p] @ w)
            w /= np.linalg.norm(w)
            for it in range(1, max_iter + 1):
                gu, gpu = g((w @ Z)[None, :], alpha)
                w1 = (gu @ Z.T / T).ravel() - gpu[0] * w
                w1 -= W[:p].T @ (W[:p] @ w1)          # Gram Schmidt
                w1 /= np.linalg.norm(w1)
                lim = abs(abs(float(w1 @ w)) - 1.0)
                w = w1
                if lim < tol:
                    break
            else:
                ok = False
            total += it
            history.append(lim)
            W[p] = w
        return W, total, ok, history

    raise ValueError(f"algorithm must be 'symmetric' or 'deflation', got {algorithm!r}")


def fastica(X, n_components=None, algorithm="symmetric", fun="logcosh", alpha=1.0,
            max_iter=400, tol=1e-6, w_init=None, seed=None, whiten_method="pca") -> ICAResult:
    """Separate ``X`` (channels, samples) with FastICA.

    ``fun`` may be ``"logcosh"`` (good general purpose choice), ``"exp"``
    (robust when sources are very super Gaussian or there are outliers),
    ``"cube"`` (the kurtosis contrast, fastest but least robust), or a
    callable ``f(U, alpha) -> (g(U), mean g'(U) per row)``.
    """
    X = as_data(X)
    Z, wh = whiten(X, n_components, method=whiten_method)
    W, n_iter, ok, hist = fastica_whitened(Z, algorithm, fun, alpha, max_iter, tol, w_init, seed)
    return finish(W, wh, X, f"fastica_{algorithm}_{fun if isinstance(fun, str) else 'custom'}",
                  n_iter=n_iter, converged=ok, history=hist)
