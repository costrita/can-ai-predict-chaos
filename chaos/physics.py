"""Exact dynamics of the double pendulum: two point masses on massless rigid rods.

Angles are measured from the downward vertical. State: s = [theta1, omega1, theta2, omega2].
All functions are vectorised over leading batch dimensions (last axis = 4), in float64.
The equations are the same as costrita.com's src/lib/pendulum.ts.
"""

import numpy as np

from .config import G, H, L1, L2, M1, M2


def deriv(s: np.ndarray) -> np.ndarray:
    """Time derivative ds/dt of the state(s) s (..., 4)."""
    t1, w1, t2, w2 = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    d = t1 - t2
    sd, cd = np.sin(d), np.cos(d)
    den = 2 * M1 + M2 - M2 * np.cos(2 * d)
    a1 = (
        -G * (2 * M1 + M2) * np.sin(t1)
        - M2 * G * np.sin(t1 - 2 * t2)
        - 2 * sd * M2 * (w2 * w2 * L2 + w1 * w1 * L1 * cd)
    ) / (L1 * den)
    a2 = (2 * sd * (w1 * w1 * L1 * (M1 + M2) + G * (M1 + M2) * np.cos(t1) + w2 * w2 * L2 * M2 * cd)) / (
        L2 * den
    )
    return np.stack([w1, a1, w2, a2], axis=-1)


def rk4_step(s: np.ndarray, h: float = H) -> np.ndarray:
    """One classic fourth-order Runge-Kutta step of size h."""
    k1 = deriv(s)
    k2 = deriv(s + 0.5 * h * k1)
    k3 = deriv(s + 0.5 * h * k2)
    k4 = deriv(s + h * k3)
    return s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(s0: np.ndarray, duration: float, h: float = H, every: int = 1) -> np.ndarray:
    """Integrate from s0 for `duration` seconds with step h; keep every `every`-th state.

    Returns an array (n_samples, ..., 4) that starts with s0.
    """
    n = int(round(duration / h))
    out = [np.array(s0, dtype=np.float64)]
    s = out[0].copy()
    for i in range(1, n + 1):
        s = rk4_step(s, h)
        if i % every == 0:
            out.append(s.copy())
    return np.stack(out)


def energy(s: np.ndarray) -> np.ndarray:
    """Total mechanical energy (J) of state(s) s."""
    t1, w1, t2, w2 = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    T = (
        0.5 * (M1 + M2) * L1**2 * w1**2
        + 0.5 * M2 * L2**2 * w2**2
        + M2 * L1 * L2 * w1 * w2 * np.cos(t1 - t2)
    )
    V = -(M1 + M2) * G * L1 * np.cos(t1) - M2 * G * L2 * np.cos(t2)
    return T + V


def bob(s: np.ndarray) -> np.ndarray:
    """Position (x, y) of the end bob in metres, y pointing down, pivot at the origin."""
    t1, t2 = s[..., 0], s[..., 2]
    x = L1 * np.sin(t1) + L2 * np.sin(t2)
    y = L1 * np.cos(t1) + L2 * np.cos(t2)
    return np.stack([x, y], axis=-1)


def wrap(a: np.ndarray) -> np.ndarray:
    """Wrap angles to (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(a)))


def to_canonical(s: np.ndarray) -> np.ndarray:
    """(theta1, omega1, theta2, omega2) -> canonical (q1, q2, p1, p2) with p = dL/d(omega)."""
    t1, w1, t2, w2 = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    c = np.cos(t1 - t2)
    p1 = (M1 + M2) * L1**2 * w1 + M2 * L1 * L2 * w2 * c
    p2 = M2 * L2**2 * w2 + M2 * L1 * L2 * w1 * c
    return np.stack([t1, t2, p1, p2], axis=-1)


def from_canonical(z: np.ndarray) -> np.ndarray:
    """Inverse of to_canonical: solve the 2x2 mass-matrix system for the angular velocities."""
    q1, q2, p1, p2 = z[..., 0], z[..., 1], z[..., 2], z[..., 3]
    c = np.cos(q1 - q2)
    a, b, d = (M1 + M2) * L1**2, M2 * L1 * L2 * c, M2 * L2**2
    det = a * d - b * b
    w1 = (d * p1 - b * p2) / det
    w2 = (a * p2 - b * p1) / det
    return np.stack([q1, w1, q2, w2], axis=-1)
