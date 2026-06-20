"""
Signal model for sparse frequency (line-spectrum) estimation.

    x = A @ s + z

where
    A : (P x N) dictionary whose i-th column is the candidate complex
        exponential  a_i = [1, e^{j2*pi*f_i}, ..., e^{j2*pi*(P-1)*f_i}]^T
    s : (N x 1) sparse complex vector with exactly k non-zero entries
        (complex-Gaussian amplitudes, unit variance per real/imag part)
    z : (P x 1) circularly-symmetric complex-Gaussian noise

The N candidate frequencies are an equally spaced grid on [-1/2, 1/2).

This file is a faithful reconstruction of the data-generation code from the
original ECEN 601 final-project specification.
"""

import numpy as np


def make_frequencies(N: int) -> np.ndarray:
    """N equally spaced frequencies on [-0.5, 0.5)."""
    return np.linspace(-0.5, 0.5 - 1.0 / N, N)


def steering_matrix(P: int, N: int, f: np.ndarray) -> np.ndarray:
    """(P x N) dictionary of candidate complex exponentials."""
    p = np.arange(P).reshape(P, 1)          # (P, 1)
    return np.exp(1j * 2 * np.pi * p * f.reshape(1, N))   # (P, N)


def sparse_signal(N: int, k: int, rng: np.random.Generator):
    """k-sparse complex vector s and its (sorted) support indices."""
    s = np.zeros(N, dtype=complex)
    support = np.sort(rng.choice(N, size=k, replace=False))
    s[support] = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    return s, support


def snr_to_sigma(snr_db: float, sig_power: float = 2.0) -> float:
    """
    Map an SNR (in dB) to the noise standard deviation `sig`.

    Each active coefficient has E|s_i|^2 = 2 (unit-variance real & imag parts).
    Total complex noise variance per sample is sig^2, so

        SNR = 10*log10( E|s_i|^2 / sig^2 )  ==>  sig = sqrt( E|s_i|^2 / 10^(SNR/10) )
    """
    return np.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))


def complex_noise(P: int, sig: float, rng: np.random.Generator) -> np.ndarray:
    """Circularly-symmetric complex Gaussian noise, total variance sig^2."""
    return (sig / np.sqrt(2)) * (rng.standard_normal(P) + 1j * rng.standard_normal(P))


def generate(N, P, k, snr_db, rng, f=None):
    """Generate one realization. Returns (x, A, support, f)."""
    if f is None:
        f = make_frequencies(N)
    A = steering_matrix(P, N, f)
    s, support = sparse_signal(N, k, rng)
    z = complex_noise(P, snr_to_sigma(snr_db), rng)
    x = A @ s + z
    return x, A, support, f
