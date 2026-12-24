# Can AI predict chaos?

A double pendulum is two rods hinged end to end. It is about the simplest machine there is, and
its motion is fully determined by Newton's laws, yet above a modest energy it is **chaotic**: two
starts that differ by a hair end up doing completely different things after a few seconds. The
difference grows exponentially, at a rate set by the system's largest **Lyapunov exponent** λ.
This is the butterfly effect, and it puts a hard limit on how far ahead anyone, or anything, can
forecast.

![double compound pendulum](https://upload.wikimedia.org/wikipedia/commons/4/45/Double-compound-pendulum.gif)
Image credits: Catslash, *Double-compound-pendulum.gif*, Wikimedia Commons, public domain
(a compound pendulum with rods of distributed mass; this project uses point masses).

This project asks whether a neural network that has watched thousands of double pendulums can
forecast a new one, and how its forecast compares with the best possible forecast: the exact
physics itself, started from an initial state that is known only to finite precision. It continues
a 2019 bibliographic study by the author and five fellow students, *Chaotic physical systems and the
butterfly effect*, which explored the Lorenz model and the double pendulum through Python simulations.

The science behind it: [Double pendulum](https://en.wikipedia.org/wiki/Double_pendulum),
[Lyapunov exponent](https://en.wikipedia.org/wiki/Lyapunov_exponent),
[Butterfly effect](https://en.wikipedia.org/wiki/Butterfly_effect),
[Hamiltonian neural networks](https://arxiv.org/abs/1906.01563),
[Neural ODEs](https://arxiv.org/abs/1806.07366).
The problem: [below](#the-problem).
The solution: [`chaos/`](chaos/) (simulation, Lyapunov exponent, models, evaluation).
The graphs associated with the solution: [`graphs/`](graphs/).
Language-neutral SVGs of the same figures, for translation: `make plots-svg` writes [`graphs/svg/`](graphs/svg/), text kept as `<text>` keyed in `data-i18n`, keys and English text in [`graphs/svg/texts.json`](graphs/svg/texts.json).
The report: [`docs/report.pdf`](docs/report.pdf).

## The problem

1. Simulate the double pendulum exactly (RK4, h = 1/600 s; m₁ = m₂ = 1 kg, l₁ = l₂ = 1 m,
   g = 9.81 m/s², the same as the live figure on costrita.com) for thousands of starts in the
   chaotic regime (released from rest, energy 10–25 J).
2. Measure how chaotic it is: the largest Lyapunov exponent λ and the Lyapunov time 1/λ.
3. Train small neural networks (about 34 000 parameters, small enough to run in a browser) to
   forecast the motion one frame (1/60 s) at a time, and roll them out.
4. Measure how long each forecast stays within 0.1 m of the true position of the end bob (the
   **prediction horizon**), in seconds and in Lyapunov times.
5. Compare with the **butterfly floor**: the exact equations started from θ₁ + Δθ₀ with
   Δθ₀ = 10⁻⁴ … 10⁻⁸ rad. Even a perfect model is limited by how well the start is known.

## The solution

| Step | Code |
|---|---|
| Equations of motion, RK4, energy, canonical coordinates | [`chaos/physics.py`](chaos/physics.py) |
| Largest Lyapunov exponent, Benettin's two-trajectory method | [`chaos/lyapunov.py`](chaos/lyapunov.py) |
| Datasets: 4096 train / 256 val / 256 test chaotic starts, plus perturbed twins | [`chaos/data.py`](chaos/data.py) |
| Three forecasters (PyTorch) | [`chaos/models.py`](chaos/models.py) |
| Training: one-step loss, then multi-step rollout fine-tuning with an equal-budget control | [`chaos/train.py`](chaos/train.py) |
| Rollouts, horizons, energy drift, butterfly fit, paired bootstrap CIs | [`chaos/evaluate.py`](chaos/evaluate.py) |
| Figures | [`chaos/plots.py`](chaos/plots.py) |
| Browser export and plain-TypeScript inference | [`chaos/export.py`](chaos/export.py), [`export/`](export/) |
| Report (Typst source, compiled to PDF) | [`docs/report.typ`](docs/report.typ), [`chaos/report.py`](chaos/report.py) |
| Tests: energy conservation, RK4 order, Lyapunov, model symmetries | [`tests/`](tests/) |

The three forecasters all map the state [θ₁, ω₁, θ₂, ω₂] to the state 1/60 s later and are
rolled out autoregressively:

* **MLP**: a plain network that predicts the increment of the state (3 hidden layers of 128, SiLU).
* **Neural ODE**: the same network, but as a vector field ds/dt = f(s), advanced with one RK4 step.
* **Hamiltonian NN**: the network is a scalar energy H(q, p); the motion follows Hamilton's
  equations, so the model has the structure of a conservative system built in.

All three are first trained on a one-step loss. The MLP and the HNN were then fine-tuned on a
**multi-step loss**: unroll k steps and backpropagate through the whole rollout, with a curriculum
k = 1 → 8 → 32. A control run got the same extra budget with k = 1. The multi-step version was
adopted only if its horizon gain was significant and its energy drift was not worse. That held for
the HNN, but not for the MLP (see [Results](#results-and-conclusion)).

## Graphs

| | |
|---|---|
| ![error growth](graphs/error_growth.png) | ![butterfly](graphs/butterfly.png) |
| **Error growth.** Median distance to the truth over 256 test pendulums. Every forecast, learned or exact, grows at the same rate e^{λt}; they differ only in where they start. | **The butterfly law.** Horizon of the exact physics against the initial uncertainty: a straight line, 1.67 s per decade. The networks sit where Δθ₀ ≈ 10⁻³ rad would put them. |
| ![horizons](graphs/horizons.png) | ![trajectories](graphs/trajectories.png) |
| **Horizon distribution** per forecaster, in Lyapunov times. | **One test pendulum**: forecasts follow the truth, then lose it. |
| ![phase portraits](graphs/phase_portraits.png) | ![energy drift](graphs/energy_drift.png) |
| **Phase portraits over 60 s.** Long after losing the trajectory, the networks still move like a double pendulum. | **Energy drift.** The Hamiltonian NN drifts 3–7 times less than the other two. |
| ![lyapunov](graphs/lyapunov.png) | ![multistep](graphs/multistep.png) |
| **Lyapunov exponent.** Benettin estimates converge to λ ≈ 1.4 s⁻¹. | **Multi-step training.** Horizon and energy changes with paired 95 % CIs: a small gain for the HNN, none for the MLP, and neither beats the equal-budget control. |

## Results and conclusion

Measured on 256 unseen chaotic starts (full numbers in [`results/metrics.json`](results/metrics.json)):

| | value |
|---|---|
| Largest Lyapunov exponent λ (median, IQR) | **1.39 s⁻¹** (1.32–1.45); demo start (2.2, 2.6): 1.47 s⁻¹ |
| Lyapunov time 1/λ | **0.72 s** |

| Forecaster | Median horizon | In Lyapunov times | Energy error after 30 s |
|---|---|---|---|
| Persistence (the pendulum stays put) | 0.15 s | 0.2 | – |
| MLP | 3.28 s | 4.5 | 0.31 J |
| Neural ODE | 3.25 s | 4.5 | 0.35 J |
| Hamiltonian NN, multi-step (**adopted**, browser default) | 3.57 s | 4.9 | 0.09 J |
| *Hamiltonian NN, one-step* | *3.45 s* | *4.8* | *0.09 J* |
| *MLP, multi-step (not adopted)* | *3.33 s* | *4.6* | *0.31 J* |
| Exact physics, Δθ₀ = 10⁻⁴ rad | 5.41 s | 7.5 | 0.001 J |
| Exact physics, Δθ₀ = 10⁻⁶ rad | 8.80 s | 12.2 | 10⁻⁵ J |
| Exact physics, Δθ₀ = 10⁻⁸ rad | 12.03 s | 16.7 | 10⁻⁶ J |

* **The networks do learn the physics.** All three forecast a pendulum they have never seen for
  3.3–3.6 s (4.5–4.9 Lyapunov times), more than twenty times longer than the trivial forecast, and
  keep moving like a double pendulum long after that.
* **They are limited by the same law as the exact equations.** Their error is about 6·10⁻⁴ per
  step, which is worth an initial-angle uncertainty of about 10⁻³ rad (1.2–1.8·10⁻³). From there the error
  grows at the same rate e^{λt} as in the true system.
* **The butterfly law is brutal.** Each extra decimal digit of initial precision buys only
  ln(10)/λ = 1.66 s (measured: 1.67 s). Knowing the angles to 10⁻⁸ rad (10 nanometres at the end of a
  1 m rod) gives 12 s. By the same law, a network ten times more accurate than
  ours would gain about 1.7 s, and one a million times more accurate about 10 s.
* **Physics-aware structure mainly helps energy.** The Hamiltonian NN conserves energy 3–7 times
  better. Its horizon edge is small. Trained one-step, it beats the MLP by +0.18 s (95 % CI −0.05
  to +0.32 s, not significant). After multi-step training it beats the MLP by +0.29 s (CI +0.08 to
  +0.44 s) and the neural ODE by +0.32 s (CI +0.08 to +0.49 s).
* **Multi-step training barely moves the horizon.** It gives the HNN +0.12 s (95 % CI +0.01 to
  +0.26 s, energy drift unchanged), so it was adopted under the rule set beforehand. It gives the
  MLP +0.06 s (CI −0.07 to +0.20 s), so it was not adopted. Neither gain is distinguishable from
  spending the same extra budget on one-step training (HNN +0.04 s, MLP +0.06 s). Read honestly,
  rollout training helps marginally at best. That is what the butterfly law predicts: shaving a
  fraction off the model error moves the horizon by a fraction of 1.7 s.

So: yes, AI can predict chaos, for a few Lyapunov times, and then no one can. Beyond the horizon
the question stops being about the model and becomes about how precisely the present is known.
The full method, results and limitations are in the report:
[**docs/report.pdf**](docs/report.pdf) (source: [docs/report.typ](docs/report.typ)).

## How to run

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12, pinned dependencies in `uv.lock`) and,
for the TypeScript test, Node ≥ 23.6. The PDF report is compiled by the Typst compiler from the
pinned `typst` Python package, so no system install is needed.

```sh
uv sync              # create the environment
make all             # data -> train -> evaluate -> plots -> export -> report -> tests
```

or step by step: `make data`, `make train-onestep`, `make train-multistep`, `make evaluate`,
`make plots`, `make export`, `make report`, `make test`. Seeds are fixed. On a 32-thread desktop
CPU the full run takes about 1.5 hours:
- data: 3 min
- one-step training: 30 min (MLP 3, neural ODE 10, HNN 17)
- multi-step fine-tuning and controls: 45 min (the HNN curriculum alone takes 33)

Training and evaluation always run on the CPU unless you opt in, whatever GPU is present, and
the CPU runs are reproducible bit for bit. Every committed weight file was trained on the CPU, and
a rerun from a clean clone reproduces them exactly. To use a GPU, run `make all DEVICE=cuda`
(`CHAOS_DEVICE=cuda`), or `DEVICE=auto` to use the GPU only when it has at least 2 GB free.
GPU runs are **not** reproducible across devices: the weights, and therefore the numbers, differ
from the committed CPU ones in the last digits, and that difference grows over a chaotic rollout.
The datasets (about 120 MB) are not committed. The trained weights
(`checkpoints/`, 1.1 MB) and the results are, so `make evaluate plots export report` works right
after `make data`.

## Project structure

```
chaos/          simulation, Lyapunov exponent, models, training, evaluation, plots, export
tests/          pytest: energy conservation, RK4 order, Lyapunov exponent, model symmetries
checkpoints/    trained weights and logs: one-step (mlp, node, hnn), multi-step (*_ms), controls (*_ctl)
results/        metrics.json (headline numbers) and curves.npz (data behind the figures)
graphs/         figures, PNG and PDF
export/         browser models (JSON, default: HNN), manifest, plain-TypeScript inference, Node test
docs/           report.typ (Typst source), report.pdf, refs.bib
data/           generated datasets (git-ignored)
```

## License

MIT, see [LICENSE](LICENSE). The Inter subset in `fonts/` is under the SIL
Open Font License 1.1 ([`fonts/OFL.txt`](fonts/OFL.txt)).
