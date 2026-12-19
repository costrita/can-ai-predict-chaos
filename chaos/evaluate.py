"""Evaluate every forecaster on the test set (python -m chaos.evaluate).

Each test trajectory (256 chaotic initial conditions, 30 s) is forecast from its exact initial
state by every trained model, and by two references:

* exact physics started from theta1 + delta (delta = 1e-4 ... 1e-8 rad): the butterfly baseline.
  It is a perfect model whose only flaw is an imprecise initial condition.
* persistence: the pendulum is predicted to stay where it is. Any useful model must beat it.

Writes results/metrics.json (headline numbers) and results/curves.npz (everything the plots need).
"""

import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from . import config as C
from .lyapunov import benettin
from .models import MODELS
from .physics import bob, energy, integrate, wrap

EXAMPLE = 0  # index of the test trajectory used for the example plots
DEMO_START = np.array([2.2, 0.0, 2.6, 0.0])  # costrita.com figure


# checkpoint -> label. "-MS": multi-step (rollout) fine-tuning; "-CTL": the same extra budget at k = 1.
LEARNED = {"mlp": "MLP", "node": "NODE", "hnn": "HNN",
           "mlp_ms": "MLP-MS", "hnn_ms": "HNN-MS", "mlp_ctl": "MLP-CTL", "hnn_ctl": "HNN-CTL"}
COMPARISONS = [("HNN", "MLP"), ("NODE", "MLP"), ("HNN", "NODE"),
               ("MLP-MS", "MLP"), ("HNN-MS", "HNN"), ("MLP-CTL", "MLP"), ("HNN-CTL", "HNN"),
               ("MLP-MS", "MLP-CTL"), ("HNN-MS", "HNN-CTL"), ("HNN-MS", "MLP-MS"),
               ("HNN-MS", "MLP"), ("HNN-MS", "NODE")]
N_BOOT = 10_000


def load_model(name: str, device: str):
    ck = torch.load(C.CKPT_DIR / f"{name}.pt", map_location=device, weights_only=False)
    model = MODELS[ck.get("arch", name)]({k: np.array(v) for k, v in ck["stats"].items()}).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def paired_bootstrap(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    """Median of a minus median of b, with a 95 % CI from resampling trajectories (paired)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (N_BOOT, len(a)))
    diff = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"median_difference": float(np.median(a) - np.median(b)), "ci95": [float(lo), float(hi)],
            "significant": bool(lo > 0 or hi < 0), "fraction_a_greater": float(np.mean(a > b))}


def rollout(model, s0: np.ndarray, n_steps: int, device: str) -> np.ndarray:
    s = torch.tensor(s0, dtype=torch.float32, device=device)
    out = [s]
    with torch.no_grad():
        for _ in range(n_steps):
            s = model.step(s)
            out.append(s)
    return torch.stack(out, 1).double().cpu().numpy()  # (n, n_steps + 1, 4)


def state_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distance in (theta1, omega1, theta2, omega2), angles wrapped (same metric as Benettin)."""
    d = a - b
    d[..., 0] = wrap(d[..., 0])
    d[..., 2] = wrap(d[..., 2])
    return np.linalg.norm(d, axis=-1)


def horizon(bob_err: np.ndarray, t: np.ndarray) -> np.ndarray:
    """First time the end-bob error exceeds the threshold; the last time if it never does (censored)."""
    over = bob_err > C.HORIZON_THRESHOLD
    first = np.where(over.any(-1), over.argmax(-1), len(t) - 1)
    return t[first]


def quantiles(x: np.ndarray) -> np.ndarray:
    return np.quantile(x, [0.25, 0.5, 0.75], axis=0)


def one_step_error(model, traj: np.ndarray, device: str) -> float:
    """Median state-space error of a single step from exact states (teacher forcing)."""
    x = traj[:, :-1].reshape(-1, 4)
    y = traj[:, 1:].reshape(-1, 4)
    with torch.no_grad():
        p = model.step(torch.tensor(x, dtype=torch.float32, device=device)).double().cpu().numpy()
    return float(np.median(state_distance(p, y)))


def main():
    device = C.pick_device()
    torch.manual_seed(C.SEED_TORCH)
    d = np.load(C.DATA_DIR / "test.npz")
    traj, pert, deltas, lam = d["traj"], d["perturbed"], d["deltas"], d["lyapunov"]
    n, T, _ = traj.shape
    t = np.arange(T) * C.DT
    lam_med = float(np.median(lam))
    t_lyap = 1.0 / lam_med
    true_bob, e0 = bob(traj), energy(traj[:, :1])

    forecasts = {"Persistence": np.repeat(traj[:, :1], T, axis=1)}
    one_step = {}
    learned = [lab for ck, lab in LEARNED.items() if (C.CKPT_DIR / f"{ck}.pt").exists()]
    for ck, lab in LEARNED.items():
        if lab not in learned:
            continue
        m = load_model(ck, device)
        forecasts[lab] = rollout(m, traj[:, 0], T - 1, device)
        one_step[lab] = one_step_error(m, traj, device)
        # long rollout from the example initial condition, for the phase portraits
        forecasts[lab + "_long"] = rollout(m, traj[EXAMPLE : EXAMPLE + 1, 0], int(60 / C.DT), device)[0]
        del m
    for k, dl in enumerate(deltas):
        forecasts[f"Exact, dθ0=1e{int(round(np.log10(dl)))}"] = pert[k]

    curves, summary, per_traj = {"t": t, "deltas": deltas, "lyapunov": lam}, {}, {}
    names = [k for k in forecasts if not k.endswith("_long")]
    for name in names:
        p = forecasts[name]
        be = np.linalg.norm(bob(p) - true_bob, axis=-1)
        sd = state_distance(p, traj)
        de = np.abs(energy(p) - e0)
        h = horizon(be, t)
        curves[f"{name}|bob"] = quantiles(be)
        curves[f"{name}|state"] = quantiles(sd)
        curves[f"{name}|energy"] = quantiles(de)
        curves[f"{name}|horizon"] = h
        curves[f"{name}|example"] = p[EXAMPLE]
        per_traj[name] = {"horizon": h, "energy_5s": de[:, int(5 / C.DT)], "energy_30s": de[:, -1]}
        summary[name] = {
            "horizon_s_median": float(np.median(h)),
            "horizon_s_iqr": [float(np.quantile(h, 0.25)), float(np.quantile(h, 0.75))],
            "horizon_lyapunov_times_median": float(np.median(h) / t_lyap),
            "censored_fraction": float(np.mean(h >= t[-1])),
            "energy_error_J_median_at_5s": float(np.median(de[:, int(5 / C.DT)])),
            "energy_error_J_median_at_30s": float(np.median(de[:, -1])),
        }
        if name in one_step:
            summary[name]["one_step_state_error_median"] = one_step[name]

    # Butterfly law: median horizon is linear in log10(delta); slope should be ln(10) / lambda.
    hb = np.array([summary[f"Exact, dθ0=1e{int(round(np.log10(dl)))}"]["horizon_s_median"] for dl in deltas])
    slope, intercept = np.polyfit(np.log10(deltas), hb, 1)
    for name in learned:
        h = summary[name]["horizon_s_median"]
        summary[name]["equivalent_dtheta0"] = float(10 ** ((h - intercept) / slope))

    # Paired bootstrap over the 256 test trajectories: horizon (s) and energy error (J)
    comparisons = {}
    for a, b in COMPARISONS:
        if a in per_traj and b in per_traj:
            comparisons[f"{a} vs {b}"] = {
                q: paired_bootstrap(per_traj[a][q], per_traj[b][q]) for q in ("horizon", "energy_5s", "energy_30s")
            }

    # Lyapunov convergence for the site's demo start and a few test initial conditions
    starts = np.concatenate([DEMO_START[None], traj[:5, 0]])
    lam_runs, lt, running = benettin(starts, C.LYAP_T, history=True)
    curves["lyap_t"], curves["lyap_running"] = lt, running

    # exact references for the phase portraits and for the integrator's own energy drift
    curves["true_long"] = integrate(traj[EXAMPLE, 0], 60.0, every=C.SUBSTEPS)
    for name in learned:
        curves[f"{name}_long"] = forecasts[name + "_long"]
    # the test trajectories are the exact RK4 solution: their energy error is the integrator's own drift
    exact_drift = np.abs(energy(traj) - e0)
    curves["Truth|energy"] = quantiles(exact_drift)
    drift = exact_drift[:, -1]
    curves["true_bob_example"] = true_bob[EXAMPLE]
    curves["true_example"] = traj[EXAMPLE]

    metrics = {
        "n_test_trajectories": int(n),
        "test_duration_s": C.T_TEST,
        "dt_s": C.DT,
        "horizon_threshold_m": C.HORIZON_THRESHOLD,
        "lyapunov_exponent_per_s": {
            "median": lam_med,
            "iqr": [float(np.quantile(lam, 0.25)), float(np.quantile(lam, 0.75))],
            "demo_start_2.2_2.6": float(lam_runs[0]),
        },
        "lyapunov_time_s": t_lyap,
        "butterfly_fit": {
            "seconds_per_decade_of_precision": float(-slope),
            "lyapunov_prediction_ln10_over_lambda": float(np.log(10) / lam_med),
            "intercept_s": float(intercept),
        },
        "exact_rk4_energy_error_J_median_at_30s": float(np.median(drift)),
        "forecasters": summary,
        "paired_bootstrap_95ci": comparisons,
    }
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    np.savez_compressed(C.RESULTS_DIR / "curves.npz", **{k: np.asarray(v, dtype=np.float64) for k, v in curves.items()})
    if device == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
