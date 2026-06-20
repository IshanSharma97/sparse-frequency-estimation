"""
Four estimators of the k active frequency indices (the support of s) from
the observation  x = A @ s + z.

    1. projection  - classical matched-filter / periodogram peak picking
    2. lmmse       - linear minimum mean-square-error (regularized) estimate
    3. lasso       - L1 sparse recovery (complex handled via real/imag stacking)
    4. music       - MUltiple SIgnal Classification (noise-subspace spectrum)

Each function returns the estimated support as a sorted array of k indices
into the candidate-frequency grid.
"""

import numpy as np
from sklearn.linear_model import Lasso


def _topk(score: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest entries of `score`, sorted ascending."""
    return np.sort(np.argpartition(score, -k)[-k:])


# ---------------------------------------------------------------------------
# 1. Projection / matched filter
# ---------------------------------------------------------------------------
def projection_estimator(x, A, k):
    """Correlate x with every dictionary atom; keep the k strongest."""
    score = np.abs(A.conj().T @ x)          # |a_i^H x|, columns are equal-norm
    return _topk(score, k)


# ---------------------------------------------------------------------------
# 2. LMMSE (regularized linear estimate)
# ---------------------------------------------------------------------------
def lmmse_estimator(x, A, k, sigma2, s_power=2.0):
    """
    MMSE estimate of s under s ~ CN(0, s_power*I), z ~ CN(0, sigma2*I):

        s_hat = s_power * A^H (s_power*A A^H + sigma2*I)^{-1} x

    Rank candidate atoms by |s_hat_i|.  For the square (N = P) DFT dictionary
    this reduces to the projection ranking, matching the original results.
    """
    P = A.shape[0]
    G = s_power * (A @ A.conj().T) + sigma2 * np.eye(P)
    s_hat = s_power * (A.conj().T @ np.linalg.solve(G, x))
    return _topk(np.abs(s_hat), k)


# ---------------------------------------------------------------------------
# 3. LASSO (L1 sparse recovery)
# ---------------------------------------------------------------------------
def lasso_estimator(x, A, k, alpha=0.05):
    """
    Solve a real-valued LASSO on the stacked real/imaginary system and rank
    atoms by the magnitude of the (complex) recovered coefficient.

        [Re(A) -Im(A)] [Re(s)]   [Re(x)]
        [Im(A)  Re(A)] [Im(s)] = [Im(x)]
    """
    Ar, Ai = A.real, A.imag
    A_real = np.block([[Ar, -Ai], [Ai, Ar]])           # (2P, 2N)
    x_real = np.concatenate([x.real, x.imag])          # (2P,)
    model = Lasso(alpha=alpha, fit_intercept=False, max_iter=10000)
    model.fit(A_real, x_real)
    N = A.shape[1]
    coef = model.coef_
    mag = np.hypot(coef[:N], coef[N:])                 # |s_hat_i|
    return _topk(mag, k)


# ---------------------------------------------------------------------------
# 4. MUSIC (noise-subspace spectrum)
# ---------------------------------------------------------------------------
def _covariance(x, M):
    """Forward spatial-smoothing covariance from a single snapshot vector."""
    P = len(x)
    L = P - M + 1
    X = np.empty((M, L), dtype=complex)
    for i in range(M):
        X[i, :] = x[i:i + L]
    return (X @ X.conj().T) / L


def music_spectrum(x, M, f, k):
    """MUSIC pseudo-spectrum over the candidate frequency grid `f`."""
    R = _covariance(x, M)
    eigvals, eigvecs = np.linalg.eigh(R)               # ascending eigenvalues
    Vn = eigvecs[:, :M - k]                            # noise subspace (M-k)
    m = np.arange(M).reshape(M, 1)
    Am = np.exp(1j * 2 * np.pi * m * f.reshape(1, -1))  # (M, len(f)) steering
    proj = Vn.conj().T @ Am                             # (M-k, len(f))
    denom = np.sum(np.abs(proj) ** 2, axis=0)          # a^H Vn Vn^H a
    return 1.0 / denom


def music_estimator(x, M, f, k):
    """Pick the k strongest peaks of the MUSIC pseudo-spectrum."""
    return _topk(music_spectrum(x, M, f, k), k)
