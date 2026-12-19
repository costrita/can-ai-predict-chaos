"""Train the forecasters (python -m chaos.train --model mlp|node|hnn|all).

All models minimise the same loss: the mean squared error of the predicted next state, each
component divided by the standard deviation of the true one-step increment. With --rollout K > 1
the model is unrolled K steps from each window start and the loss is averaged over the K steps
(the model is still a one-step map; only the training signal is longer).
"""

import argparse
import json
import math
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from . import config as C
from .models import MODELS, n_params
from .physics import deriv, energy, to_canonical


def compute_stats(traj: np.ndarray) -> dict[str, np.ndarray]:
    s = traj.reshape(-1, 4)
    ds = (traj[:, 1:] - traj[:, :-1]).reshape(-1, 4)
    z = to_canonical(s)
    return {
        "w_mean": s[:, [1, 3]].mean(0),
        "w_std": s[:, [1, 3]].std(0),
        "ds_mean": ds.mean(0),
        "ds_std": ds.std(0),
        "f_std": deriv(s).std(0),
        "p_mean": z[:, 2:].mean(0),
        "p_std": z[:, 2:].std(0),
        "e_std": np.array(np.abs(energy(s)).mean()),
    }


def windows(traj: np.ndarray, k: int) -> np.ndarray:
    """All length-(k+1) windows of every trajectory: (N * (T - k), k + 1, 4)."""
    n, t, _ = traj.shape
    idx = np.arange(t - k)[:, None] + np.arange(k + 1)[None]
    return traj[:, idx].reshape(-1, k + 1, 4)


def rollout_loss(model, w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = w[:, 0]
    loss = 0.0
    for i in range(1, w.shape[1]):
        s = model.step(s)
        loss = loss + (((s - w[:, i]) / scale) ** 2).mean()
    return loss / (w.shape[1] - 1)


def train(name: str, epochs: int, rollout: int, batch: int, lr: float, device: str, quick: bool = False):
    torch.manual_seed(C.SEED_TORCH)
    np.random.seed(C.SEED_TORCH)
    torch.use_deterministic_algorithms(True)
    tr = np.load(C.DATA_DIR / "train.npz")["traj"]
    va = np.load(C.DATA_DIR / "val.npz")["traj"]
    stats = compute_stats(tr)
    model = MODELS[name](stats).to(device)
    scale = model.norm.ds_std
    w_tr = torch.tensor(windows(tr, rollout), dtype=torch.float32, device=device)
    w_va = torch.tensor(windows(va, 1), dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = math.ceil(len(w_tr) / batch)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)
    gen = torch.Generator(device=device).manual_seed(C.SEED_TORCH)
    best, best_state, log = float("inf"), None, []
    t0 = time.time()
    print(f"{model.name}: {n_params(model)} parameters, {len(w_tr)} windows of {rollout} step(s)")
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(w_tr), device=device, generator=gen)
        tot = 0.0
        for i in range(steps_per_epoch):
            wb = w_tr[perm[i * batch : (i + 1) * batch]]
            loss = rollout_loss(model, wb, scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            vl = sum(
                rollout_loss(model, w_va[j : j + 16384], scale).item() * len(w_va[j : j + 16384])
                for j in range(0, len(w_va), 16384)
            ) / len(w_va)
        log.append({"epoch": ep + 1, "train": tot / steps_per_epoch, "val_one_step": vl})
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  epoch {ep + 1:3d}  train {tot / steps_per_epoch:.3e}  val {vl:.3e}  ({time.time() - t0:.0f} s)")
        if quick:
            break
    C.CKPT_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "name": name,
            "state_dict": best_state,
            "stats": {k: np.asarray(v).tolist() for k, v in stats.items()},
            "n_params": n_params(model),
        },
        C.CKPT_DIR / f"{name}.pt",
    )
    meta = {
        "model": model.name,
        "n_params": n_params(model),
        "epochs": epochs,
        "rollout": rollout,
        "batch": batch,
        "lr": lr,
        "best_val_one_step": best,
        "train_seconds": round(time.time() - t0, 1),
        "log": log,
    }
    (C.CKPT_DIR / f"{name}.json").write_text(json.dumps(meta, indent=1))
    del w_tr, w_va, model, opt
    if device == "cuda":
        torch.cuda.empty_cache()


EPOCHS = {"mlp": 200, "node": 150, "hnn": 100}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="all", choices=["all", *MODELS])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--quick", action="store_true", help="one epoch, for a smoke test")
    args = ap.parse_args()
    device = C.pick_device()
    for name in MODELS if args.model == "all" else [args.model]:
        train(name, args.epochs or EPOCHS[name], args.rollout, args.batch, args.lr, device, args.quick)


if __name__ == "__main__":
    main()
