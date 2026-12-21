"""Shared result type for every separation method in the package."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ICAResult:
    """Outcome of a blind source separation run.

    The model is ``X = A S + mean`` with ``X`` of shape (n_observations, n_samples).

    Attributes
    ----------
    unmixing : (k, n_obs) array
        Matrix that maps *centred* observations to sources: ``S = W (X - mean)``.
    mixing : (n_obs, k) array
        Estimated mixing matrix, the pseudo inverse of ``unmixing``.
    mean : (n_obs,) array
        Per channel mean removed before separation.
    sources : (k, n_samples) array
        Estimated sources for the data the model was fitted on.
    method : str
        Name of the algorithm that produced the result.
    n_iter : int
        Iterations (or sweeps, or epochs) used.
    converged : bool
        Whether the stopping criterion was met before the iteration cap.
    history : list of float
        Per iteration convergence measure, useful for plotting.
    """

    unmixing: np.ndarray
    mixing: np.ndarray
    mean: np.ndarray
    sources: np.ndarray
    method: str
    n_iter: int = 0
    converged: bool = True
    history: list = field(default_factory=list)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project new observations onto the learned sources."""
        X = np.asarray(X, dtype=float)
        return self.unmixing @ (X - self.mean[:, None])

    def inverse_transform(self, S: np.ndarray) -> np.ndarray:
        """Map sources back to observation space."""
        S = np.asarray(S, dtype=float)
        return self.mixing @ S + self.mean[:, None]


def as_data(X) -> np.ndarray:
    """Validate an observation matrix of shape (n_channels, n_samples)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"expected a 2D array (channels, samples), got shape {X.shape}")
    if X.shape[1] < X.shape[0]:
        raise ValueError(
            "fewer samples than channels; data must be laid out as (channels, samples)"
        )
    if not np.all(np.isfinite(X)):
        raise ValueError("data contains NaN or infinity")
    return X


def finish(W_white: np.ndarray, wh, X: np.ndarray, method: str, **kw) -> ICAResult:
    """Combine a rotation found in whitened space with the whitening transform."""
    W = W_white @ wh.K
    A = np.linalg.pinv(W)
    S = W @ (X - wh.mean[:, None])
    return ICAResult(unmixing=W, mixing=A, mean=wh.mean.copy(), sources=S, method=method, **kw)
