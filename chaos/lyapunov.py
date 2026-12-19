"""Largest Lyapunov exponent by Benettin's two-trajectory renormalisation method.

A reference trajectory and a companion displaced by d0 are integrated side by side. Every
`renorm` steps the separation d is measured, ln(d / d0) is accumulated and the companion is pulled
back along the same direction to distance d0, so the separation never leaves the linear regime.
The exponent is the accumulated log-stretching divided by the elapsed time:

    lambda = (1 / (k * tau)) * sum_i ln(d_i / d0)

Reference: G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn, Meccanica 15, 9-20 (1980).
"""

import numpy as np

from .config import H, LYAP_D0, LYAP_RENORM
from .physics import rk4_step


def benettin(
    s0: np.ndarray,
    duration: float,
    h: float = H,
    d0: float = LYAP_D0,
    renorm: int = LYAP_RENORM,
    seed: int = 0,
    history: bool = False,
):
    """Finite-time largest Lyapunov exponent (1/s) for each initial state in s0 (..., 4).

    With history=True also returns (times, running estimates) for a convergence plot.
    """
    rng = np.random.default_rng(seed)
    s = np.array(s0, dtype=np.float64)
    u = rng.normal(size=s.shape)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    p = s + d0 * u
    n_blocks = int(round(duration / (h * renorm)))
    log_sum = np.zeros(s.shape[:-1])
    times, running = [], []
    for k in range(1, n_blocks + 1):
        for _ in range(renorm):
            s = rk4_step(s, h)
            p = rk4_step(p, h)
        diff = p - s
        d = np.linalg.norm(diff, axis=-1)
        log_sum += np.log(d / d0)
        p = s + diff * (d0 / d)[..., None]
        if history:
            times.append(k * renorm * h)
            running.append(log_sum / (k * renorm * h))
    lam = log_sum / (n_blocks * renorm * h)
    if history:
        return lam, np.array(times), np.stack(running)
    return lam
