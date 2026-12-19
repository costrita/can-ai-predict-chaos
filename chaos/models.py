"""Three learned forecasters of the double pendulum, all about 34k parameters.

Every model exposes the same interface: `step(s)` maps a batch of states s = [theta1, omega1,
theta2, omega2] (B, 4) to the predicted state one sample later (DT = 1/60 s). A forecast is that
step applied autoregressively.

* MLP   - a black-box one-step map. It predicts the increment s(t+DT) - s(t) directly.
* NODE  - a neural ODE. The network is a vector field ds/dt = f(s); one step is one RK4 step of
          size DT on that learned field.
* HNN   - a Hamiltonian neural network (Greydanus et al. 2019). The network is a scalar H(q, p) in
          canonical coordinates; the dynamics is dq/dt = dH/dp, dp/dt = -dH/dq, advanced with one
          RK4 step. The change between (theta, omega) and canonical (q, p) uses the known mass
          matrix of the pendulum; that is the only physics the HNN is given besides the structure.

Angles enter every network through (cos, sin), so the predictions are 2*pi periodic.
"""

import torch
from torch import nn

from .config import DT, L1, L2, M1, M2


def mlp(n_in: int, n_out: int, width: int = 128, depth: int = 3) -> nn.Sequential:
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def rk4(f, z: torch.Tensor, h: float) -> torch.Tensor:
    k1 = f(z)
    k2 = f(z + 0.5 * h * k1)
    k3 = f(z + 0.5 * h * k2)
    k4 = f(z + h * k3)
    return z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


class Normaliser(nn.Module):
    """Fixed statistics of the training set, stored with the weights."""

    def __init__(self, stats: dict[str, torch.Tensor]):
        super().__init__()
        for k, v in stats.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))


def features(s: torch.Tensor, w_mean: torch.Tensor, w_std: torch.Tensor) -> torch.Tensor:
    """[cos t1, sin t1, cos t2, sin t2, (w1 - m) / sd, (w2 - m) / sd]."""
    t1, w1, t2, w2 = s.unbind(-1)
    w = (torch.stack([w1, w2], -1) - w_mean) / w_std
    return torch.cat([torch.stack([t1.cos(), t1.sin(), t2.cos(), t2.sin()], -1), w], -1)


class MLPStep(nn.Module):
    name = "MLP"

    def __init__(self, stats):
        super().__init__()
        self.norm = Normaliser(stats)
        self.net = mlp(6, 4)

    def step(self, s):
        n = self.norm
        out = self.net(features(s, n.w_mean, n.w_std))
        return s + out * n.ds_std + n.ds_mean


class NODEStep(nn.Module):
    name = "NODE"

    def __init__(self, stats):
        super().__init__()
        self.norm = Normaliser(stats)
        self.net = mlp(6, 4)

    def field(self, s):
        n = self.norm
        return self.net(features(s, n.w_mean, n.w_std)) * n.f_std

    def step(self, s):
        return rk4(self.field, s, DT)


def to_canonical(s):
    t1, w1, t2, w2 = s.unbind(-1)
    c = torch.cos(t1 - t2)
    p1 = (M1 + M2) * L1**2 * w1 + M2 * L1 * L2 * w2 * c
    p2 = M2 * L2**2 * w2 + M2 * L1 * L2 * w1 * c
    return torch.stack([t1, t2, p1, p2], -1)


def from_canonical(z):
    q1, q2, p1, p2 = z.unbind(-1)
    c = torch.cos(q1 - q2)
    a, b, d = (M1 + M2) * L1**2, M2 * L1 * L2 * c, M2 * L2**2
    det = a * d - b * b
    return torch.stack([q1, (d * p1 - b * p2) / det, q2, (a * p2 - b * p1) / det], -1)


class HNNStep(nn.Module):
    name = "HNN"

    def __init__(self, stats):
        super().__init__()
        self.norm = Normaliser(stats)
        self.net = mlp(6, 1)

    def hamiltonian(self, z):
        n = self.norm
        q1, q2, p1, p2 = z.unbind(-1)
        x = torch.stack(
            [q1.cos(), q1.sin(), q2.cos(), q2.sin(), (p1 - n.p_mean[0]) / n.p_std[0], (p2 - n.p_mean[1]) / n.p_std[1]],
            -1,
        )
        return self.net(x).squeeze(-1) * n.e_std

    def field(self, z):
        with torch.enable_grad():
            if not z.requires_grad:
                z = z.requires_grad_(True)
            H = self.hamiltonian(z)
            g = torch.autograd.grad(H.sum(), z, create_graph=self.training)[0]
        dq = g[..., 2:]
        dp = -g[..., :2]
        return torch.cat([dq, dp], -1)

    def step(self, s):
        z = to_canonical(s)
        z = rk4(self.field, z, DT)
        out = from_canonical(z)
        return out if self.training else out.detach()


MODELS = {"mlp": MLPStep, "node": NODEStep, "hnn": HNNStep}


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
