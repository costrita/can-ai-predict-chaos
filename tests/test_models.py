import numpy as np
import pytest
import torch

from chaos.models import MODELS, HNNStep, from_canonical, n_params, to_canonical
from chaos.physics import from_canonical as np_from_canonical
from chaos.physics import to_canonical as np_to_canonical

STATS = {
    "w_mean": np.zeros(2),
    "w_std": np.ones(2) * 4,
    "ds_mean": np.zeros(4),
    "ds_std": np.array([0.05, 0.5, 0.05, 0.5]),
    "f_std": np.array([3.0, 30.0, 3.0, 30.0]),
    "p_mean": np.zeros(2),
    "p_std": np.ones(2) * 5,
    "e_std": np.array(15.0),
}


@pytest.mark.parametrize("name", list(MODELS))
def test_browser_sized(name):
    assert 20_000 <= n_params(MODELS[name](STATS)) <= 50_000


@pytest.mark.parametrize("name", list(MODELS))
def test_step_is_periodic_in_the_angles(name):
    torch.manual_seed(0)
    m = MODELS[name](STATS).double().eval()
    s = torch.randn(8, 4, dtype=torch.float64) * torch.tensor([2.0, 4, 2, 4], dtype=torch.float64)
    shift = torch.tensor([2 * np.pi, 0, -2 * np.pi, 0], dtype=torch.float64)
    a, b = m.step(s), m.step(s + shift)
    torch.testing.assert_close(b - shift, a, atol=1e-9, rtol=0)


def test_torch_canonical_transform_matches_numpy():
    s = np.random.default_rng(0).normal(size=(10, 4))
    z = to_canonical(torch.tensor(s)).numpy()
    np.testing.assert_allclose(z, np_to_canonical(s), atol=1e-12)
    np.testing.assert_allclose(from_canonical(torch.tensor(z)).numpy(), np_from_canonical(z), atol=1e-12)


def test_hnn_field_is_symplectic_gradient():
    """For the HNN vector field, dH/dt = grad(H) . J grad(H) = 0 identically."""
    torch.manual_seed(0)
    m = HNNStep(STATS).double().eval()
    z = torch.randn(16, 4, dtype=torch.float64, requires_grad=True)
    H = m.hamiltonian(z)
    g = torch.autograd.grad(H.sum(), z)[0]
    f = m.field(z.detach())
    assert torch.abs((g * f).sum(-1)).max() < 1e-10
