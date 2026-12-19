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
a 2019 bibliographic study by the author, *Chaotic physical systems and the butterfly effect*,
which explored the Lorenz model and the double pendulum through Python simulations.

The science behind it: [Double pendulum](https://en.wikipedia.org/wiki/Double_pendulum),
[Lyapunov exponent](https://en.wikipedia.org/wiki/Lyapunov_exponent),
[Butterfly effect](https://en.wikipedia.org/wiki/Butterfly_effect),
[Hamiltonian neural networks](https://arxiv.org/abs/1906.01563),
[Neural ODEs](https://arxiv.org/abs/1806.07366).
The problem: [below](#the-problem).
The solution: [`chaos/`](chaos/) (simulation, Lyapunov exponent, models, evaluation).
The graphs associated with the solution: [`graphs/`](graphs/).
The report: [`docs/report.md`](docs/report.md).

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
| Training (same loss for all) | [`chaos/train.py`](chaos/train.py) |
| Rollouts, horizons, energy drift, butterfly fit | [`chaos/evaluate.py`](chaos/evaluate.py) |
| Figures | [`chaos/plots.py`](chaos/plots.py) |
| Browser export and plain-TypeScript inference | [`chaos/export.py`](chaos/export.py), [`export/`](export/) |
| Tests: energy conservation, RK4 order, Lyapunov, model symmetries | [`tests/`](tests/) |

The three forecasters all map the state [θ₁, ω₁, θ₂, ω₂] to the state 1/60 s later and are
rolled out autoregressively:

* **MLP**: a plain network that predicts the increment of the state (3 hidden layers of 128, SiLU).
* **Neural ODE**: the same network, but as a vector field ds/dt = f(s), advanced with one RK4 step.
* **Hamiltonian NN**: the network is a scalar energy H(q, p); the motion follows Hamilton's
  equations, so the model has the structure of a conservative system built in.

## Graphs

| | |
|---|---|
| ![error growth](graphs/error_growth.png) | ![butterfly](graphs/butterfly.png) |
| **Error growth.** Median distance to the truth over 256 test pendulums. Every forecast, learned or exact, grows at the same rate e^{λt}; they differ only in where they start. | **The butterfly law.** Horizon of the exact physics against the initial uncertainty: a straight line, 1.67 s per decade. The networks sit where Δθ₀ ≈ 1.5·10⁻³ rad would put them. |
| ![horizons](graphs/horizons.png) | ![trajectories](graphs/trajectories.png) |
| **Horizon distribution** per forecaster, in Lyapunov times. | **One test pendulum**: forecasts follow the truth, then lose it. |
| ![phase portraits](graphs/phase_portraits.png) | ![energy drift](graphs/energy_drift.png) |
| **Phase portraits over 60 s.** Long after losing the trajectory, the networks still move like a double pendulum. | **Energy drift.** The Hamiltonian NN drifts 3–6 times less than the other two. |

![lyapunov](graphs/lyapunov.png)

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
| Hamiltonian NN | 3.45 s | 4.8 | 0.09 J |
| Exact physics, Δθ₀ = 10⁻⁴ rad | 5.41 s | 7.5 | 0.001 J |
| Exact physics, Δθ₀ = 10⁻⁶ rad | 8.80 s | 12.2 | 10⁻⁵ J |
| Exact physics, Δθ₀ = 10⁻⁸ rad | 12.03 s | 16.7 | 10⁻⁶ J |

* **The networks do learn the physics.** All three forecast a pendulum they have never seen for
  about 3.3 s (4.5 Lyapunov times), twenty times longer than the trivial forecast, and keep moving
  like a double pendulum long after that.
* **They are limited by the same law as the exact equations.** Their error is about 6·10⁻⁴ per
  step, which is worth an initial-angle uncertainty of about 1.5·10⁻³ rad. From there the error
  grows at the same rate e^{λt} as in the true system.
* **The butterfly law is brutal.** Each extra decimal digit of initial precision buys only
  ln(10)/λ = 1.66 s (measured: 1.67 s). Knowing the angles to 10⁻⁸ rad (10 nanometres at the end of a
  1 m rod) gives 12 s. By the same law, a network ten times more accurate than
  ours would gain about 1.7 s, and one a million times more accurate about 10 s.
* **Physics-aware structure helps energy, not horizon.** The Hamiltonian NN conserves energy 3–6
  times better, but its horizon gain over the MLP (+0.03 s median) is within noise; it beats the
  neural ODE by 0.12 s (95 % CI 0.03–0.22 s).

So: yes, AI can predict chaos, for a few Lyapunov times, and then no one can. Beyond the horizon
the question stops being about the model and becomes about how precisely the present is known.
The details, method and limitations are in the [report](docs/report.md).

## How to run

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12, pinned dependencies in `uv.lock`) and,
for the TypeScript test, Node ≥ 23.6. A CUDA GPU is used if it has at least 0.6 GB free;
otherwise everything runs on the CPU (GPU results can differ in the last digits).

```sh
uv sync              # create the environment
make all             # data -> train -> evaluate -> plots -> export -> tests
```

or step by step: `make data`, `make train`, `make evaluate`, `make plots`, `make export`,
`make test`. Seeds are fixed. Generating the data takes about 3 minutes on a desktop CPU;
training takes about 30 minutes on a 32-thread desktop CPU (MLP 3 min, neural ODE 10 min, HNN 17 min).
The committed weights were trained on the CPU, and a rerun from a clean clone reproduced them bit for bit.
The datasets (about 120 MB) are not committed; the trained weights (`checkpoints/`, 430 KB)
and results are, so `make evaluate plots export` works straight after `make data`.

## Project structure

```
chaos/          simulation, Lyapunov exponent, models, training, evaluation, plots, export
tests/          pytest: energy conservation, RK4 order, Lyapunov exponent, model symmetries
checkpoints/    trained weights (*.pt) and training logs (*.json)
results/        metrics.json (headline numbers) and curves.npz (data behind the figures)
graphs/         figures, PNG and PDF
export/         browser models (JSON), plain-TypeScript inference, Node test
docs/           report.md
data/           generated datasets (git-ignored)
```

## License

MIT, see [LICENSE](LICENSE).
