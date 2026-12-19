"""Export the trained models for the browser (python -m chaos.export).

For each model writes export/models/<name>.json: architecture, timestep, physical parameters,
normalisation constants and the weights as base64 little-endian float32. Also writes
export/test_vectors.json with PyTorch outputs that the plain-TypeScript inference must reproduce
(single steps and 2 s rollouts, in float32 as trained and in float64 with the same float32 weights).
"""

import base64
import json

import numpy as np
import torch

from . import config as C
from .evaluate import load_model
from .models import n_params

FEATURES = {
    "mlp": ["cos(theta1)", "sin(theta1)", "cos(theta2)", "sin(theta2)",
            "(omega1 - w_mean[0]) / w_std[0]", "(omega2 - w_mean[1]) / w_std[1]"],
    "hnn": ["cos(q1)", "sin(q1)", "cos(q2)", "sin(q2)", "(p1 - p_mean[0]) / p_std[0]", "(p2 - p_mean[1]) / p_std[1]"],
}
FEATURES["node"] = FEATURES["mlp"]
STEP = {
    "mlp": "s_next = s + net(features(s)) * ds_std + ds_mean",
    "node": "f(s) = net(features(s)) * f_std; s_next = one RK4 step of size dt on f",
    "hnn": "z = canonical(s); H(z) = net(features(z)) * e_std; dz/dt = (dH/dp1, dH/dp2, -dH/dq1, -dH/dq2); "
           "z_next = one RK4 step of size dt; s_next = from_canonical(z_next)",
}


TRAINING = {
    "onestep": "one-step loss",
    "ms": "one-step loss, then multi-step rollout loss with a curriculum over the rollout length",
}
COST = {"mlp": "1 network evaluation per step", "node": "4 network evaluations per step (RK4)",
        "hnn": "4 network evaluations and 4 backward passes per step (RK4 on Hamilton's equations)"}


def f32list(x) -> list[float]:
    return [float(v) for v in np.asarray(x, dtype=np.float32).ravel()]


def spec(name: str, model, checkpoint: str) -> dict:
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    chunks, layers = [], []
    for i, lin in enumerate(linears):
        w = lin.weight.detach().cpu().numpy().astype("<f4")
        b = lin.bias.detach().cpu().numpy().astype("<f4")
        chunks += [w.ravel(), b.ravel()]
        layers.append({"in": w.shape[1], "out": w.shape[0], "activation": "silu" if i < len(linears) - 1 else "linear"})
    blob = np.concatenate(chunks).astype("<f4").tobytes()
    norm = {k: (f32list(v) if v.ndim else float(np.float32(v.item()))) for k, v in model.norm.state_dict().items()}
    return {
        "format": "can-ai-predict-chaos/v1",
        "model": name,
        "checkpoint": f"checkpoints/{checkpoint}.pt",
        "training": TRAINING[checkpoint.split("_")[-1] if "_" in checkpoint else "onestep"],
        "n_params": n_params(model),
        "dt": C.DT,
        "physics": {"m1": C.M1, "m2": C.M2, "l1": C.L1, "l2": C.L2, "g": C.G, "h": C.H, "substeps": C.SUBSTEPS},
        "state": ["theta1", "omega1", "theta2", "omega2"],
        "features": FEATURES[name],
        "layers": layers,
        "silu": "silu(x) = x / (1 + exp(-x))",
        "step": STEP[name],
        "normalisation": norm,
        "weights": {
            "dtype": "float32",
            "encoding": "base64, little-endian",
            "order": "for each layer: weight (out x in, row-major) then bias",
            "count": len(blob) // 4,
            "data": base64.b64encode(blob).decode("ascii"),
        },
    }


def rollout(model, s0, n):
    s, out = s0, [s0]
    for _ in range(n):
        s = model.step(s)
        out.append(s)
    return torch.stack(out, 1)


def main():
    out_dir = C.EXPORT_DIR / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    test = np.load(C.DATA_DIR / "test.npz")["traj"]
    rng = np.random.default_rng(0)
    states = test[rng.integers(0, len(test), 32), rng.integers(0, test.shape[1], 32)]
    starts = test[:4, 0]
    vectors = {"states": states.tolist(), "rollout_starts": starts.tolist(), "rollout_steps": 120, "models": {}}
    manifest = {"default": C.BROWSER_DEFAULT, "dt": C.DT, "models": {}}
    for label, ck in C.HEADLINE.items():
        name = label.lower()
        m = load_model(ck, "cpu")
        sp = spec(name, m, ck)
        (out_dir / f"{name}.json").write_text(json.dumps(sp, separators=(",", ":")))
        m64 = load_model(ck, "cpu").double()
        with torch.no_grad():
            v = {}
            for tag, mod, dt in (("float32", m, torch.float32), ("float64", m64, torch.float64)):
                v[f"step_{tag}"] = mod.step(torch.tensor(states, dtype=dt)).double().numpy().tolist()
                v[f"rollout_{tag}"] = rollout(mod, torch.tensor(starts, dtype=dt), 120).double().numpy().tolist()
        vectors["models"][name] = v
        manifest["models"][name] = {"file": f"models/{name}.json", "checkpoint": sp["checkpoint"],
                                    "training": sp["training"], "n_params": sp["n_params"], "cost": COST[name]}
        print(f"{name} ({ck}): {sp['n_params']} parameters, {(out_dir / f'{name}.json').stat().st_size / 1024:.0f} KB")
    (C.EXPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (C.EXPORT_DIR / "test_vectors.json").write_text(json.dumps(vectors))


if __name__ == "__main__":
    main()
