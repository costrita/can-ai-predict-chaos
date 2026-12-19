import numpy as np
import pytest

from chaos import config as C
from chaos.physics import bob, deriv, energy, from_canonical, integrate, rk4_step, to_canonical

DEMO = np.array([2.2, 0.0, 2.6, 0.0])


def test_equations_conserve_energy_exactly():
    """grad(E) . f(s) = 0 at random states: the vector field is tangent to the energy surface."""
    rng = np.random.default_rng(0)
    s = rng.uniform([-np.pi, -8, -np.pi, -8], [np.pi, 8, np.pi, 8], size=(200, 4))
    eps = 1e-6
    grad = np.stack([(energy(s + eps * e) - energy(s - eps * e)) / (2 * eps) for e in np.eye(4)], -1)
    dEdt = (grad * deriv(s)).sum(-1)
    assert np.max(np.abs(dEdt)) < 1e-6


def test_rk4_energy_drift_is_tiny_at_the_site_step():
    traj = integrate(DEMO, 30.0, h=C.H, every=60)
    drift = np.abs(energy(traj) - energy(DEMO)).max()
    assert drift < 1e-5, drift  # ~1e-6 J of ~20 J after 30 s


def test_rk4_is_fourth_order():
    """Halving the step divides the global error by ~2^4 = 16."""
    t_end = 1.0
    ref = integrate(DEMO, t_end, h=t_end / 16000)[-1]
    errs = []
    for n in (200, 400, 800):  # asymptotic regime
        errs.append(np.linalg.norm(integrate(DEMO, t_end, h=t_end / n)[-1] - ref))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all((orders > 3.7) & (orders < 4.3)), orders


def test_matches_site_reference_values():
    """Same parameters and equations as costrita.com's pendulum.ts (E of the demo start = 19.952 J)."""
    assert (C.M1, C.M2, C.L1, C.L2, C.G, C.H) == (1.0, 1.0, 1.0, 1.0, 9.81, 1 / 600)
    assert energy(DEMO) == pytest.approx(19.95247059, abs=1e-6)
    np.testing.assert_allclose(bob(np.array([0.0, 0, 0, 0])), [0.0, 2.0])


def test_canonical_round_trip():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(100, 4)) * [3, 5, 3, 5]
    np.testing.assert_allclose(from_canonical(to_canonical(s)), s, atol=1e-12)


def test_rk4_step_is_vectorised():
    s = np.stack([DEMO, DEMO * 0.5])
    np.testing.assert_allclose(rk4_step(s)[1], rk4_step(DEMO * 0.5))
