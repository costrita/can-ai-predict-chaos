import numpy as np

from chaos import config as C
from chaos.data import sample_initial_conditions
from chaos.lyapunov import benettin
from chaos.physics import energy


def test_demo_start_is_chaotic():
    lam = benettin(np.array([2.2, 0.0, 2.6, 0.0]), 100.0)
    assert 1.0 < lam < 2.0, lam


def test_small_oscillations_are_regular():
    """Near the bottom the pendulum is almost linear: the finite-time exponent decays towards 0."""
    lam = benettin(np.array([0.1, 0.0, 0.1, 0.0]), 100.0)
    assert lam < 0.1, lam


def test_exponent_does_not_depend_on_d0():
    s = np.array([2.2, 0.0, 2.6, 0.0])
    a, b = benettin(s, 100.0, d0=1e-9), benettin(s, 100.0, d0=1e-7)
    assert abs(a - b) < 0.1, (a, b)


def test_initial_conditions_are_in_the_energy_band_and_at_rest():
    s = sample_initial_conditions(16, seed=123)
    e = energy(s)
    assert s.shape == (16, 4)
    assert np.all((e >= C.E_BAND[0]) & (e <= C.E_BAND[1]))
    assert np.all(s[:, [1, 3]] == 0)
