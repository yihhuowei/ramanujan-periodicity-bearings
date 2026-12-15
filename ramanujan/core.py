"""Ramanujan sums, Ramanujan subspaces, nested periodic dictionaries, filter banks.

References
----------
P. P. Vaidyanathan, "Ramanujan sums in the context of signal processing, Parts I & II",
IEEE Trans. Signal Processing 62 (2014).
S. V. Tenneti, P. P. Vaidyanathan, "Nested periodic matrices and dictionaries: new signal
representations for period estimation", IEEE Trans. Signal Processing 63 (2015).
P. P. Vaidyanathan, S. Tenneti, "Srinivasa Ramanujan and signal-processing problems",
Phil. Trans. R. Soc. A 378 (2020).
"""
from math import gcd

import numpy as np


def euler_phi(q: int) -> int:
    return sum(1 for k in range(1, q + 1) if gcd(k, q) == 1)


def ramanujan_sum(q: int, n) -> np.ndarray:
    """c_q(n) = sum over 1 <= k <= q with gcd(k, q) = 1 of cos(2 pi k n / q). Integer valued."""
    n = np.asarray(n)
    ks = [k for k in range(1, q + 1) if gcd(k, q) == 1]
    val = sum(np.cos(2 * np.pi * k * n / q) for k in ks)
    return np.rint(val).astype(float)


def subspace_basis(q: int, length: int) -> np.ndarray:
    """length x phi(q) basis of the Ramanujan subspace S_q: the first phi(q) circular shifts
    of c_q (Vaidyanathan 2014, Part I, Theorem 3), periodically extended to `length`."""
    n = np.arange(length)
    return np.stack([ramanujan_sum(q, n - l) for l in range(euler_phi(q))], axis=1)


class NestedPeriodicDictionary:
    """Dictionary [C_1 | C_2 | ... | C_Pmax] with an l2 penalty that grows with the period.

    x_hat = argmin ||y - A x||^2 + mu ||H x||^2,   H = diag(q^2) on the atoms of period q.
    The penalty favours explaining data with short periods, so a period-P signal is not
    "explained" by a multiple of P. Energy per period E_q = ||C_q x_q||^2.
    """

    def __init__(self, length: int, p_max: int, mu: float = 1e-3, penalty_power: float = 2.0):
        self.L, self.P = length, p_max
        blocks = [subspace_basis(q, length) for q in range(1, p_max + 1)]
        self.A = np.hstack(blocks)
        self.owner = np.concatenate([[q] * b.shape[1] for q, b in zip(range(1, p_max + 1), blocks)])
        h2 = self.owner.astype(float) ** (2 * penalty_power)
        G = self.A.T @ self.A + mu * np.diag(h2)
        self._solve = np.linalg.solve(G, self.A.T)  # (K, L), reused for every signal

    def coefficients(self, y):
        return self._solve @ np.asarray(y, float).T

    def period_energy(self, y) -> np.ndarray:
        """Energy E_q for q = 1..P_max. y can be (L,) or (batch, L)."""
        x = self.coefficients(y)
        y2 = np.atleast_2d(np.asarray(y, float))
        x = x.reshape(len(self.owner), y2.shape[0])
        E = np.zeros((y2.shape[0], self.P))
        for q in range(1, self.P + 1):
            m = self.owner == q
            E[:, q - 1] = np.sum((self.A[:, m] @ x[m]) ** 2, axis=0)
        return E[0] if np.ndim(y) == 1 else E


def fourier_period_energy(y, p_max: int) -> np.ndarray:
    """Baseline: energy of y at the primitive frequencies 2 pi k / q (gcd(k, q) = 1) of each
    period q, computed with the DTFT of the finite record. Same subspaces as above, but the
    projections are not orthogonalised against each other, so energy leaks between periods
    when the record is short."""
    y = np.asarray(y, float)
    n = np.arange(len(y))
    E = np.zeros(p_max)
    for q in range(1, p_max + 1):
        for k in range(1, q + 1):
            if gcd(k, q) == 1:
                E[q - 1] += np.abs(np.dot(y, np.exp(-2j * np.pi * k * n / q))) ** 2 / len(y)
    return E


def ramanujan_filter_bank(x, p_max: int, cycles: int = 4):
    """Ramanujan filter bank (Tenneti & Vaidyanathan 2016): FIR filter q has taps c_q(n),
    n = 0 .. cycles*q - 1, normalised to unit energy. Returns |output|^2 smoothed over one
    filter length, shape (p_max, len(x)): a time-vs-period plane."""
    x = np.asarray(x, float)
    out = np.zeros((p_max, len(x)))
    for q in range(1, p_max + 1):
        h = ramanujan_sum(q, np.arange(cycles * q))
        h /= np.linalg.norm(h)
        yq = np.convolve(x, h, mode="same") ** 2
        win = np.ones(cycles * q) / (cycles * q)
        out[q - 1] = np.convolve(yq, win, mode="same")
    return out


def strongest_periods(E, k=2, exclude_divisors=True):
    """Pick the k periods with the largest energy. With exclude_divisors, a candidate that
    divides an already-chosen period is skipped (its energy is part of that period)."""
    order = np.argsort(E)[::-1] + 1
    chosen = []
    for q in order:
        if q == 1:
            continue
        if exclude_divisors and any(c % q == 0 for c in chosen):
            continue
        chosen.append(int(q))
        if len(chosen) == k:
            break
    return sorted(chosen)
