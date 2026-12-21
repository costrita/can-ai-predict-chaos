"""Draw every figure into graphs/ as PNG and PDF (python -m chaos.plots).

Monochrome-friendly: forecasters are told apart by line style and grey level, not by colour.

python -m chaos.plots --svg-neutral writes language-neutral SVGs to graphs/svg/ instead, with every
text keyed for translation (see chaos/svg_neutral.py); the PNG and PDF are left alone.
"""

import json
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C
from .physics import bob, wrap

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "0.9",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "figure.dpi": 110,
    }
)

MODELS = list(C.HEADLINE)  # labels in the main figures
CK_LABEL = {"mlp": "MLP", "node": "NODE", "hnn": "HNN", "mlp_ms": "MLP-MS", "hnn_ms": "HNN-MS",
            "mlp_ctl": "MLP-CTL", "hnn_ctl": "HNN-CTL"}
KEY = {lab: CK_LABEL[ck] for lab, ck in C.HEADLINE.items()}  # label -> key in curves / metrics
STYLE = {
    "MLP": dict(color="0.0", ls="-", lw=1.6),
    "NODE": dict(color="0.35", ls="--", lw=1.6),
    "HNN": dict(color="0.55", ls="-.", lw=1.6),
    "Persistence": dict(color="0.7", ls=":", lw=1.4),
}
EXACT_SHADES = {-4: "0.25", -5: "0.4", -6: "0.5", -7: "0.6", -8: "0.7"}


def exact_name(e: int) -> str:
    return f"Exact, dθ0=1e{e}"


SVG = None  # an svg_neutral.Exporter in --svg-neutral mode

# --svg-neutral: the site image each figure replaces, and its size in bytes (the SVG's gzip budget)
SITE = {g: (f"src/assets/docs/chaos/{g.replace('_', '-')}.webp", b) for g, b in (
    ("butterfly", 64582), ("energy_drift", 46026), ("error_growth", 88060), ("horizons", 47770),
    ("lyapunov", 72914), ("multistep", 51734), ("phase_portraits", 161036), ("trajectories", 111084))}


def save(fig, name):
    if SVG is not None:
        SVG.save(fig, name)
        return
    C.GRAPHS_DIR.mkdir(exist_ok=True)
    fig.savefig(C.GRAPHS_DIR / f"{name}.png", dpi=200)
    fig.savefig(C.GRAPHS_DIR / f"{name}.pdf", metadata={"CreationDate": None})  # reproducible bytes
    plt.close(fig)


def broken(a: np.ndarray) -> np.ndarray:
    """Wrapped angle with NaN at the +-pi jumps, so lines are not drawn across the plot."""
    w = wrap(a).astype(float)
    jump = np.abs(np.diff(w)) > np.pi
    w[1:][jump] = np.nan
    return w


def label(name: str) -> str:
    if name.startswith("Exact"):
        e = int(name.split("1e")[1])
        return f"exact physics, Δθ₀ = 10$^{{{e}}}$ rad"
    base = {"MLP": "MLP (one-step map)", "NODE": "neural ODE", "HNN": "Hamiltonian NN"}.get(name, name.lower())
    if name in KEY and KEY[name].endswith("-MS"):
        base += ", multi-step trained"
    return base


def multistep_figure(c, m, x, tl):
    """Error growth, horizon gains and energy changes of the multi-step models, with paired 95 % CIs."""
    boot = m["paired_bootstrap_95ci"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.2, 1, 0.8]}, layout="constrained")
    a = axes[0]
    st = {"MLP": dict(color="0", ls="-", lw=1.3), "MLP-MS": dict(color="0", ls=(0, (1, 1)), lw=1.6),
          "HNN": dict(color="0.55", ls="-", lw=1.3), "HNN-MS": dict(color="0.55", ls=(0, (1, 1)), lw=1.6)}
    names = {"MLP": "MLP, one-step", "MLP-MS": "MLP, multi-step", "HNN": "HNN, one-step", "HNN-MS": "HNN, multi-step"}
    for k, sty in st.items():
        a.plot(x, c[f"{k}|bob"][1], label=names[k], **sty)
    a.axhline(C.HORIZON_THRESHOLD, color="0", lw=0.6)
    a.set_yscale("log")
    a.set_xlim(0, 10)
    a.set_ylim(1e-5, 5)
    a.set_xlabel("time (Lyapunov times)")
    a.set_ylabel("median end-bob error (m)")
    a.set_title("Error growth")
    a.legend(fontsize=8, loc="upper left")
    rows = [("MLP-MS vs MLP", "MLP: multi-step − one-step"), ("MLP-CTL vs MLP", "MLP: control − one-step"),
            ("MLP-MS vs MLP-CTL", "MLP: multi-step − control"), ("HNN-MS vs HNN", "HNN: multi-step − one-step"),
            ("HNN-CTL vs HNN", "HNN: control − one-step"), ("HNN-MS vs HNN-CTL", "HNN: multi-step − control")]
    rows = [r for r in rows if r[0] in boot]
    for ax, q, xl, title in ((axes[1], "horizon", "difference of median horizon (s)", "Horizon gain"),
                             (axes[2], "energy_30s", "difference of median |ΔE| at 30 s (J)", "Energy error change")):
        for i, (key, lab) in enumerate(rows):
            b = boot[key][q]
            lo, hi = b["ci95"]
            ax.errorbar([b["median_difference"]], [i], xerr=[[b["median_difference"] - lo], [hi - b["median_difference"]]],
                        fmt="o", color="0", mfc="0" if b["significant"] else "white", ms=5, capsize=3)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows] if ax is axes[1] else [""] * len(rows))
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.set_title(title + "\n(95 % CI; filled = significant)", fontsize=9.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    fig.suptitle("Does multi-step training lengthen the horizon? Paired bootstrap over 256 test pendulums")
    save(fig, "multistep")


def main():
    c = dict(np.load(C.RESULTS_DIR / "curves.npz", allow_pickle=False))
    m = json.loads((C.RESULTS_DIR / "metrics.json").read_text())
    t = c["t"]
    lam = m["lyapunov_exponent_per_s"]["median"]
    tl = m["lyapunov_time_s"]
    exps = [int(round(np.log10(d))) for d in c["deltas"]]
    shown = [-4, -6, -8]

    # 1. Lyapunov exponent: convergence and distribution -------------------------------------
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    run = c["lyap_running"]
    for i in range(run.shape[1]):
        a.plot(c["lyap_t"], run[:, i], color="0.0" if i == 0 else "0.65", lw=1.4 if i == 0 else 0.8,
               label="site demo start (2.2, 2.6)" if i == 0 else ("test initial conditions" if i == 1 else None))
    a.set_xscale("log")
    a.set_xlabel("integration time (s)")
    a.set_ylabel("running estimate of λ (1/s)")
    a.set_title("Benettin estimate converges")
    a.set_ylim(0, 4)
    a.set_xlim(1, 250)
    a.legend(loc="upper right")
    b.hist(c["lyapunov"], bins=30, color="0.6", edgecolor="0.2", lw=0.5)
    b.axvline(lam, color="0", ls="--", lw=1.2, label=f"median λ = {lam:.2f} s⁻¹\nLyapunov time = {tl:.2f} s")
    b.set_xlabel("largest Lyapunov exponent λ (1/s), 200 s runs")
    b.set_ylabel("initial conditions")
    b.set_title(f"{len(c['lyapunov'])} test initial conditions")
    b.legend(loc="upper left", fontsize=8.5)
    save(fig, "lyapunov")

    # 2. Error growth -------------------------------------------------------------------------
    x = t / tl
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kind, ylab in ((a, "state", "phase-space distance to the truth"), (b, "bob", "end-bob position error (m)")):
        for e in shown:
            q = c[f"{exact_name(e)}|{kind}"]
            ax.plot(x, q[1], color=EXACT_SHADES[e], lw=1.0, ls=(0, (5, 2)), label=label(exact_name(e)))
        for name in MODELS:
            q = c[f"{KEY[name]}|{kind}"]
            ax.plot(x, q[1], label=label(name), **STYLE[name])
            if name == "MLP":
                ax.fill_between(x, q[0], q[2], color="0.85", lw=0, zorder=0)
        q = c[f"Persistence|{kind}"]
        ax.plot(x, q[1], label=label("Persistence"), **STYLE["Persistence"])
        ax.set_yscale("log")
        ax.set_xlabel("time (Lyapunov times, 1 = %.2f s)" % tl)
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 25)
    # e^(lambda t) reference through the 1e-8 curve at one Lyapunov time
    q8 = c[f"{exact_name(-8)}|state"][1]
    i0 = np.searchsorted(x, 1.0)
    ref = q8[i0] * np.exp(x - x[i0])
    keep = (ref < 3) & (x < 25)
    a.plot(x[keep], ref[keep], color="0", lw=0.8, ls=":", label=r"$\propto e^{\lambda t}$")
    a.set_ylim(1e-9, 30)
    a.set_title("Median error growth (256 trajectories)")
    a.legend(fontsize=8, loc="lower right")
    b.axhline(C.HORIZON_THRESHOLD, color="0", lw=0.8)
    b.text(24.5, C.HORIZON_THRESHOLD * 1.25, f"horizon threshold {C.HORIZON_THRESHOLD} m", ha="right", fontsize=8)
    b.set_ylim(1e-9, 10)
    b.set_title("Where the forecast stops being useful")
    save(fig, "error_growth")

    # 3. Horizon distribution -----------------------------------------------------------------
    names = ["Persistence", *MODELS, *[exact_name(e) for e in exps]]
    data = [c[f"{KEY.get(n, n)}|horizon"] / tl for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=3, markerfacecolor="0.4", markeredgecolor="none"),
                    medianprops=dict(color="0", lw=1.6))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("0.95" if names[i].startswith("Exact") else "0.75")
        patch.set_edgecolor("0.2")
    ax.set_yticks(range(1, len(names) + 1), [label(n) for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("prediction horizon (Lyapunov times)")
    sec = ax.secondary_xaxis("top", functions=(lambda v: v * tl, lambda v: v / tl))
    sec.set_xlabel("seconds")
    ax.set_title(f"Time until the end bob is {C.HORIZON_THRESHOLD} m off", pad=30)
    save(fig, "horizons")

    # 4. The butterfly law --------------------------------------------------------------------
    fit = m["butterfly_fit"]
    f = m["forecasters"]
    dl = np.logspace(-9.5, -1.5, 50)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    hb = np.array([f[exact_name(e)]["horizon_s_median"] for e in exps]) / tl
    iqr = np.array([f[exact_name(e)]["horizon_s_iqr"] for e in exps]) / tl
    ax.errorbar(c["deltas"], hb, yerr=[hb - iqr[:, 0], iqr[:, 1] - hb], fmt="o", color="0", ms=5, capsize=3,
                label="exact physics, perturbed start (median, IQR)")
    ax.plot(dl, (fit["intercept_s"] - fit["seconds_per_decade_of_precision"] * np.log10(dl)) / tl, color="0.5", lw=1,
            label=f"fit: {fit['seconds_per_decade_of_precision']:.2f} s per decade "
                  f"(ln10/λ = {fit['lyapunov_prediction_ln10_over_lambda']:.2f} s)")
    marks = {"MLP": "s", "NODE": "D", "HNN": "^"}
    for name in MODELS:
        h = f[KEY[name]]["horizon_s_median"] / tl
        eq = f[KEY[name]]["equivalent_dtheta0"]
        ax.axhline(h, **{**STYLE[name], "lw": 0.9})
        ax.plot([eq], [h], marker=marks[name], color="0", mfc="white", ms=7, ls="none",
                label=f"{label(name)}: {h:.1f} T$_λ$ ≈ knowing θ₀ to {eq:.1e} rad")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("initial-angle uncertainty Δθ₀ (rad)")
    ax.set_ylabel("median horizon (Lyapunov times)")
    ax.set_title("Each extra digit of precision buys the same, small, extra time")
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "butterfly")

    # 5. Example trajectories -----------------------------------------------------------------
    T_show = 8.0
    k = int(T_show / C.DT) + 1
    tt = t[:k]
    true = c["true_example"][:k]
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    for ax, i, yl in ((axes[0], 0, "θ₁ (rad, wrapped)"), (axes[1], 2, "θ₂ (rad, wrapped)")):
        ax.plot(tt, broken(true[:, i]), color="0", lw=2.6, alpha=0.25, label="truth")
        for name in MODELS:
            ax.plot(tt, broken(c[f"{KEY[name]}|example"][:k, i]), label=label(name), **{**STYLE[name], "lw": 1.0})
        ax.set_ylabel(yl)
        ax.set_ylim(-np.pi * 1.05, np.pi * 1.05)
    axes[0].legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    tb = bob(true)
    for name in MODELS:
        err = np.linalg.norm(bob(c[f"{KEY[name]}|example"][:k]) - tb, axis=-1)
        axes[2].plot(tt, err, label=label(name), **{**STYLE[name], "lw": 1.0})
    for e in shown:
        p = c[f"{exact_name(e)}|example"][:k]
        axes[2].plot(tt, np.linalg.norm(bob(p) - tb, axis=-1), color=EXACT_SHADES[e], lw=0.8, ls=(0, (5, 2)),
                     label=label(exact_name(e)))
    axes[2].set_yscale("log")
    axes[2].set_ylim(1e-8, 5)
    axes[2].axhline(C.HORIZON_THRESHOLD, color="0", lw=0.6)
    axes[2].set_ylabel("end-bob error (m)")
    axes[2].set_xlabel("time (s)")
    axes[2].legend(fontsize=7, ncol=2, loc="lower right")
    for ax in axes:
        for name in MODELS:
            ax.axvline(c[f"{KEY[name]}|horizon"][0], color=STYLE[name]["color"], lw=0.5, ls=":")
    fig.suptitle("One test trajectory: forecasts follow the truth, then lose it", y=1.02)
    save(fig, "trajectories")

    # 6. Phase portraits (60 s, wrapped angle of the outer rod) -------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharex=True, sharey=True)
    series = [("truth", c["true_long"])] + [(label(n), c[f"{KEY[n]}_long"]) for n in MODELS]
    for ax, (title, s) in zip(axes, series):
        ax.plot(broken(s[:, 2]), s[:, 3], color="0.1", lw=0.25, rasterized=True)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("θ₂ (rad)")
        ax.set_xlim(-np.pi, np.pi)
    axes[0].set_ylabel("ω₂ (rad/s)")
    lim = np.abs(c["true_long"][:, 3]).max() * 1.15
    axes[0].set_ylim(-lim, lim)
    fig.suptitle("Phase portraits over 60 s from the same start (outer rod)", y=1.04)
    save(fig, "phase_portraits")

    # 7. Energy drift -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name in MODELS:
        q = c[f"{KEY[name]}|energy"]
        ax.plot(t, q[1], label=label(name), **STYLE[name])
        ax.fill_between(t, q[0], q[2], color=STYLE[name]["color"], alpha=0.12, lw=0)
    q = c["Truth|energy"]
    ax.plot(t, np.maximum(q[1], 1e-12), color="0.75", lw=1, label="exact RK4, h = 1/600 s")
    ax.set_yscale("log")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("|E(t) − E(0)| (J), median and IQR")
    ax.set_title("Energy drift of the forecasts (E(0) between 10 and 25 J)")
    ax.legend(fontsize=8)
    save(fig, "energy_drift")
    # 8. Multi-step (rollout) training against one-step training ---------------------------
    if "MLP-MS|horizon" in c and "HNN-MS|horizon" in c:
        multistep_figure(c, m, x, tl)
    if SVG is None:
        print(f"wrote {len(list(C.GRAPHS_DIR.glob('*.png')))} figures to {C.GRAPHS_DIR}")


def main_svg():
    global SVG
    from .svg_neutral import Exporter

    SVG = Exporter("chaos", C.GRAPHS_DIR / "svg", SITE)
    main()
    SVG.finish("can-ai-predict-chaos")


if __name__ == "__main__":
    main_svg() if "--svg-neutral" in sys.argv[1:] else main()
