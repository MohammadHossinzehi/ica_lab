"""Extended Infomax (Bell and Sejnowski, 1995; Lee, Girolami and Sejnowski, 1999).

Infomax maximises the output entropy of a nonlinear network, which is the
same as maximum likelihood ICA with a fixed source density. The natural
gradient (Amari, 1998) removes the matrix inverse from the update:

    dW = lr (I - K tanh(U) U^T / b - U U^T / b) W,     U = W Z_batch

``K`` is diagonal with entries +1 for super Gaussian sources and -1 for
sub Gaussian ones. The original Infomax fixes K = I and therefore cannot
separate sub Gaussian sources such as a uniform or a square wave; the
extended version re estimates each sign from the stability condition

    k_i = sign( E[sech^2 u_i] E[u_i^2] - E[tanh(u_i) u_i] )

so one network handles mixtures of both kinds.
"""
from __future__ import annotations

import numpy as np

from ._base import ICAResult, as_data, finish
from .whitening import whiten


def source_signs(U: np.ndarray) -> np.ndarray:
    """Extended Infomax switching rule: +1 super Gaussian, -1 sub Gaussian."""
    t = np.tanh(U)
    crit = (1.0 - t * t).mean(axis=1) * (U * U).mean(axis=1) - (t * U).mean(axis=1)
    return np.where(crit >= 0, 1.0, -1.0)


def infomax_whitened(Z, extended=True, lr=None, block=None, max_epochs=500,
                     tol=1e-7, anneal=0.95, anneal_deg=60.0, seed=None):
    k, T = Z.shape
    rng = np.random.default_rng(seed)
    block = int(block or max(64, int(np.sqrt(T / 3.0))))
    lr = float(lr if lr is not None else 0.01 / np.log(k * k + 1.0) * 4)
    W = np.eye(k)
    I = np.eye(k)
    signs = np.ones(k)
    history = []
    prev_step = None
    for epoch in range(1, max_epochs + 1):
        if extended:
            with np.errstate(all="ignore"):
                signs = source_signs(W @ Z)
        W_old = W.copy()
        perm = rng.permutation(T)
        with np.errstate(all="ignore"):     # divergence is detected and handled below
            for start in range(0, T - block + 1, block):
                Ub = W @ Z[:, perm[start:start + block]]
                grad = I - (signs[:, None] * np.tanh(Ub)) @ Ub.T / block - Ub @ Ub.T / block
                W = W + lr * grad @ W
                if not np.all(np.isfinite(W)):
                    break
        if not np.all(np.isfinite(W)) or np.abs(W).max() > 1e6:
            # Diverged: restart from the last good point with a smaller step.
            W = W_old
            lr *= 0.5
            prev_step = None
            history.append(float("inf"))
            continue
        step = W - W_old
        change = float(np.sum(step * step))
        history.append(change)
        if change < tol:
            return W, epoch, True, history, signs
        # Anneal when successive steps point in very different directions,
        # the same heuristic EEGLAB's runica uses.
        if prev_step is not None:
            denom = np.linalg.norm(step) * np.linalg.norm(prev_step)
            if denom > 0:
                cosang = np.clip(np.sum(step * prev_step) / denom, -1, 1)
                if np.degrees(np.arccos(cosang)) > anneal_deg:
                    lr *= anneal
        prev_step = step
    return W, max_epochs, False, history, signs


def infomax(X, n_components=None, extended=True, lr=None, block=None, max_epochs=500,
            tol=1e-7, seed=None) -> ICAResult:
    """Separate ``X`` (channels, samples) with (extended) Infomax."""
    X = as_data(X)
    Z, wh = whiten(X, n_components)
    W, n_iter, ok, hist, signs = infomax_whitened(Z, extended, lr, block, max_epochs, tol, seed=seed)
    res = finish(W, wh, X, "infomax_extended" if extended else "infomax",
                 n_iter=n_iter, converged=ok, history=hist)
    res.source_signs = signs
    return res
