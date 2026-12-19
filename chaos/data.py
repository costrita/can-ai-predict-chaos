"""Generate the train / validation / test datasets (python -m chaos.data).

Initial conditions are released from rest with energy in config.E_BAND, then screened with a
short Benettin run so that only chaotic orbits are kept. Trajectories are integrated with RK4 at
H = 1/600 s and stored every SUBSTEPS steps (one model step, DT = 1/60 s).
The test set also holds, for each initial condition, exact trajectories started from theta1 + delta
for every delta in config.PERTURBATIONS: the "butterfly" baseline.
"""

import argparse
import time

import numpy as np

from . import config as C
from .lyapunov import benettin
from .physics import energy, integrate


def sample_initial_conditions(n: int, seed: int) -> np.ndarray:
    """n chaotic initial states [theta1, 0, theta2, 0] with energy in E_BAND."""
    rng = np.random.default_rng(seed)
    kept = []
    while sum(len(k) for k in kept) < n:
        m = 4 * n
        s = np.zeros((m, 4))
        s[:, 0] = rng.uniform(-np.pi, np.pi, m)
        s[:, 2] = rng.uniform(-np.pi, np.pi, m)
        e = energy(s)
        s = s[(e >= C.E_BAND[0]) & (e <= C.E_BAND[1])][: 2 * n]
        lam = benettin(s, C.LYAP_SCREEN_T, seed=seed)
        kept.append(s[lam >= C.LYAP_MIN])
    return np.concatenate(kept)[:n]


def make_split(n: int, duration: float, seed: int, perturb: bool = False) -> dict:
    s0 = sample_initial_conditions(n, seed)
    traj = integrate(s0, duration, every=C.SUBSTEPS)  # (T, n, 4)
    out = {"s0": s0, "traj": np.ascontiguousarray(traj.transpose(1, 0, 2)), "dt": C.DT}
    if perturb:
        deltas = np.array(C.PERTURBATIONS)
        p0 = np.repeat(s0[None], len(deltas), axis=0)
        p0[..., 0] += deltas[:, None]
        ptraj = integrate(p0, duration, every=C.SUBSTEPS)  # (T, k, n, 4)
        out["deltas"] = deltas
        out["perturbed"] = np.ascontiguousarray(ptraj.transpose(1, 2, 0, 3))  # (k, n, T, 4)
        out["lyapunov"] = benettin(s0, C.LYAP_T, seed=seed)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="tiny datasets, for a smoke test")
    args = ap.parse_args()
    q = 16 if args.quick else 1
    C.DATA_DIR.mkdir(exist_ok=True)
    splits = {
        "train": (C.N_TRAIN // q, C.T_TRAIN, C.SEED_TRAIN, False),
        "val": (C.N_VAL // q, C.T_VAL, C.SEED_VAL, False),
        "test": (C.N_TEST // q, C.T_TEST, C.SEED_TEST, True),
    }
    for name, (n, dur, seed, perturb) in splits.items():
        t = time.time()
        d = make_split(n, dur, seed, perturb)
        np.savez_compressed(C.DATA_DIR / f"{name}.npz", **d)
        print(f"{name}: {d['traj'].shape} in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
