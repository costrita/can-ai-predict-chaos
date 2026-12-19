---
title: "Can AI predict chaos? Neural forecasts of a double pendulum against the Lyapunov limit"
author: Alex Costrita
date: December 2026
---

# Abstract

Three small neural networks (about 34 000 parameters each) were trained to forecast a chaotic
double pendulum one frame (1/60 s) at a time: a black-box multilayer perceptron (MLP), a neural
ordinary differential equation (neural ODE) and a Hamiltonian neural network (HNN). On 256 unseen
chaotic initial conditions, their forecasts stay within 0.1 m of the true end-bob position for a
median of 3.25–3.45 s, or 4.5–4.8 Lyapunov times (λ = 1.39 s⁻¹, 1/λ = 0.72 s). Their error then
grows at the same exponential rate as the error of the exact equations started from a slightly
wrong initial condition. Measured that way, each network is worth an initial-angle uncertainty of
about 1.5 × 10⁻³ rad. The exact equations follow the butterfly law closely: every decade of
initial precision adds 1.67 s to the horizon, against ln(10)/λ = 1.66 s predicted. The HNN
conserves energy 3–6 times better than the other two, but its horizon is not significantly
longer than the MLP's.

# 1. Background

The double pendulum is a two-degree-of-freedom Hamiltonian system. Its motion is regular at low
energy and largely chaotic at high energy (Shinbrot et al. 1992). In a chaotic region, two
trajectories that start a small distance δ₀ apart separate on average as

$$ \delta(t) \approx \delta_0 \, e^{\lambda t}, $$

where λ > 0 is the largest Lyapunov exponent (Strogatz 2015, ch. 9). If a forecast is useful while
δ stays below a tolerance Δ, the prediction horizon is

$$ T(\delta_0) \approx \frac{1}{\lambda} \ln\frac{\Delta}{\delta_0}, $$

so the horizon grows only logarithmically with the initial precision: each factor of 10 buys a
fixed ln(10)/λ. This is the practical meaning of the butterfly effect (Lorenz 1963). A learned
model adds its own error at every step. Once that error is in the linear regime it is amplified
like any other perturbation. Learned forecasters of chaotic systems are therefore usually scored
by their valid prediction time in Lyapunov times (e.g. Pathak et al. 2018), and a model can be compared with the exact equations through the
initial uncertainty that would give the same horizon.

This project continues a 2019 bibliographic study by the author, *Chaotic physical systems and the
butterfly effect*, which explored the Lorenz model and the double pendulum through Python
simulations.

# 2. Method

## 2.1 System and reference integrator

Two point masses m₁ = m₂ = 1 kg on massless rods l₁ = l₂ = 1 m, g = 9.81 m/s², angles from the
downward vertical, state s = (θ₁, ω₁, θ₂, ω₂). The standard equations of motion are integrated with
classic fourth-order Runge–Kutta at h = 1/600 s. These are the same parameters, equations and step
as the live figure on costrita.com. Tests check that the vector field is tangent to the energy
surface (∇E · f = 0 to 10⁻⁶), that the global error falls by 2⁴ when h is halved (observed
order 3.93–3.95), and that the energy drifts by only about 10⁻⁶ J in 30 s. That drift is the
error floor of the "exact" reference.

## 2.2 Initial conditions and datasets

Initial conditions are released from rest, with (θ₁, θ₂) drawn uniformly and accepted if the
energy lies in 10–25 J (the site's demo start, θ = (2.2, 2.6) rad, has 19.95 J; the range for a
pendulum at rest is ±29.43 J). Each candidate is screened with a 40 s Benettin run and kept if its
finite-time exponent exceeds 0.5 s⁻¹. In practice every candidate in this energy band passed.

| Split | Starts | Duration | Seed |
|---|---|---|---|
| train | 4096 | 5 s (1.23 M one-step pairs) | 1 |
| validation | 256 | 5 s | 2 |
| test | 256 | 30 s, plus 5 perturbed twins each | 3 |

States are stored every 10 integration steps, Δt = 1/60 s, which is one model step and one frame of
a 60 fps animation. For each test start, the exact trajectory from θ₁ + Δθ₀ is also stored, for
Δθ₀ ∈ {10⁻⁴, …, 10⁻⁸} rad.

## 2.3 Lyapunov exponent

The largest exponent is estimated with the two-trajectory renormalisation method of Benettin et
al. (1980). A companion trajectory starts at distance d₀ = 10⁻⁸ (Euclidean norm in state space)
in a random direction. Every 10 steps (1/60 s) its separation dᵢ is measured, ln(dᵢ/d₀) is
accumulated, and the companion is rescaled back to d₀ along the same direction. The estimate after
200 s is λ = Σ ln(dᵢ/d₀) / 200 s. Tests check that the result does not depend on d₀ (10⁻⁹ against
10⁻⁷) and that near-linear small oscillations give λ → 0.

## 2.4 Models

All three models take the state, encode each angle as (cos θ, sin θ) so that every prediction is
2π-periodic, normalise the angular velocities with training-set statistics, and use the same
network: 6 → 128 → 128 → 128 → output, with SiLU activations.

* **MLP** (34 436 parameters): it outputs the normalised increment, and s(t+Δt) = s(t) + Δs.
* **Neural ODE** (Chen et al. 2018; 34 436 parameters): it outputs a vector field f(s) ≈ ds/dt,
  and one step is one RK4 step of size Δt on f.
* **HNN** (Greydanus et al. 2019; 34 049 parameters): it outputs a scalar H(q, p) in canonical
  coordinates q = (θ₁, θ₂), p = ∂L/∂ω. The dynamics q̇ = ∂H/∂p, ṗ = −∂H/∂q is obtained by automatic
  differentiation and advanced with one RK4 step. The conversion between (θ, ω) and (q, p) uses
  the known mass matrix of the pendulum. This is the only physics the HNN receives besides its
  structure.

All three are trained on the same one-step loss: the mean squared error of the predicted next
state, each component divided by the standard deviation of the true one-step increment. The
optimiser is Adam with a one-cycle learning rate (peak 2 × 10⁻³) and batches of 4096, for
200 / 150 / 100 epochs (MLP / neural ODE / HNN). The checkpoint with the lowest validation loss is
kept. Training took 3, 10 and 17 minutes on a 32-thread desktop CPU; a rerun from a clean checkout
reproduced the weights bit for bit. Final validation losses are
1.4 × 10⁻⁶, 2.4 × 10⁻⁶ and 1.8 × 10⁻⁶.

## 2.5 Evaluation

Every model is rolled out for 30 s (1800 steps, float32) from the exact initial state of each test
trajectory. The **prediction horizon** is the first time the forecast end bob is more than 0.1 m
from the true one; that is 2.5 % of the 4 m the bob can sweep. A forecast that never crosses the
threshold is counted at 30 s (censored). The same definition is applied to the perturbed exact
trajectories and to a persistence baseline, which predicts that the state never changes. Error
growth is shown as the median Euclidean phase-space distance, with angles wrapped. Energy drift is
|E(t) − E(0)|, evaluated with the true energy function.

# 3. Results

## 3.1 How chaotic

Over the 256 test starts, λ has median **1.39 s⁻¹** (IQR 1.32–1.45, range 1.05–1.61). The
**Lyapunov time** is 1/λ = **0.72 s**. The site's demo start gives 1.47 s⁻¹. Running estimates
settle after about 100 s (figure `graphs/lyapunov.png`).

## 3.2 Horizons

| Forecaster | Median horizon (s) | IQR (s) | Lyapunov times | One-step error | Equivalent Δθ₀ (rad) |
|---|---|---|---|---|---|
| Persistence | 0.15 | 0.15–0.17 | 0.21 | – | – |
| MLP | 3.28 | 2.71–4.14 | 4.54 | 5.7 × 10⁻⁴ | 1.8 × 10⁻³ |
| Neural ODE | 3.25 | 2.53–4.03 | 4.51 | 7.3 × 10⁻⁴ | 1.8 × 10⁻³ |
| HNN | 3.45 | 2.69–4.19 | 4.79 | 5.8 × 10⁻⁴ | 1.4 × 10⁻³ |
| Exact, Δθ₀ = 10⁻⁴ | 5.41 | 4.35–6.63 | 7.50 | | |
| Exact, Δθ₀ = 10⁻⁵ | 6.93 | 5.90–8.55 | 9.62 | | |
| Exact, Δθ₀ = 10⁻⁶ | 8.80 | 7.44–10.17 | 12.21 | | |
| Exact, Δθ₀ = 10⁻⁷ | 10.43 | 9.10–11.98 | 14.47 | | |
| Exact, Δθ₀ = 10⁻⁸ | 12.03 | 10.69–14.11 | 16.69 | | |

The one-step error is the median phase-space distance after a single step from an exact state.
The equivalent Δθ₀ is read off the butterfly fit below. Censoring affects only the two smallest
perturbations, in 0.4 % and 0.8 % of the trajectories.

**Butterfly law.** A straight-line fit of the median exact horizon against log₁₀ Δθ₀ gives
**1.675 s per decade**, against ln(10)/λ = 1.660 s predicted from the independently measured
exponent. That is 1 % agreement (figure `graphs/butterfly.png`).

**Model against model.** With paired bootstrap confidence intervals on the per-trajectory horizon
differences, the HNN's median gain over the MLP is +0.03 s (95 % CI −0.03 to +0.08 s; the HNN is
better on 52 % of the trajectories), which is not significant. The neural ODE is 0.05 s behind the
MLP (CI −0.10 to 0.00 s). The HNN beats the neural ODE by 0.12 s (CI 0.03 to 0.22 s).

## 3.3 Error growth

All forecasts, learned and exact, show the same picture on a log scale (figure
`graphs/error_growth.png`). There is a short transient, then a straight line of slope λ, then
saturation at the size of the attractor (about 2 m for the bob, after about 10 Lyapunov times for
the networks). The learned models do not degrade faster than chaos does. They start higher: within
the first few frames their error reaches about 10⁻³, the level where a Δθ₀ ≈ 10⁻³ rad
perturbation would be.

## 3.4 Energy and long-term behaviour

| | |E − E₀| after 5 s (median) | after 30 s |
|---|---|---|
| MLP | 0.093 J | 0.31 J |
| Neural ODE | 0.105 J | 0.35 J |
| HNN | 0.015 J | 0.095 J |
| Exact RK4 | | 9.4 × 10⁻⁷ J |

Initial energies are 10–25 J. None of the networks blows up over 30 s or 60 s. Their phase
portraits over 60 s (figure `graphs/phase_portraits.png`) fill the same region, with the same
structures, as the true one: the models have learned the "climate" of the pendulum even after
they have lost the "weather". The HNN's built-in Hamiltonian structure gives it 3–6 times less
energy drift. It still drifts, because RK4 is not symplectic and its learned H is not exactly the
true energy.

# 4. Discussion

**What the networks achieve.** With no equations given (MLP, neural ODE), or only the structure of
Hamiltonian mechanics (HNN), 34 000 parameters learn the dynamics well enough to forecast a pendulum
they have never seen for 4.5 Lyapunov times. That is 22 times the persistence horizon.

**What limits them.** The networks' one-step error, about 6 × 10⁻⁴ in phase space, is many orders of
magnitude above float32 rounding. Chaos amplifies it exactly as it amplifies an error in the
initial condition. The butterfly fit shows the cost of improving it: each tenfold reduction of the
model error buys only 1.66 s. Even the exact equations with the angle known to 10⁻⁸ rad, 10 nm at
the tip of a 1 m rod, see only 12 s ahead. A real pendulum measured with a camera, at perhaps
10⁻³ rad, would be predictable for about 3–4 s: about as far as the networks already see. In that
sense, for a measured pendulum, the networks are already close to the limit imposed by the
measurement, not by the model.

**Limitations.**

* Training used a one-step loss only. Multi-step (unrolled) training usually lengthens the
  horizon of learned forecasters and was not tried here.
* All starts are released from rest, in one energy band (10–25 J). Behaviour at other energies,
  including the mixed regular-chaotic regime, was not tested.
* The horizon depends on the 0.1 m threshold. Because the error grows exponentially, a different
  threshold shifts all horizons by about the same amount and leaves the comparisons unchanged.
* The data are noise-free simulations. Real measurements would add noise and unmodelled friction.
* The HNN is given the canonical transform, through the known mass matrix.
* Results come from one training seed per model. The differences between models are smaller than
  the spread across trajectories, and seed-to-seed variation was not measured.

# 5. Conclusion

Neural networks can forecast a chaotic double pendulum, and for about 4.5 Lyapunov times they do it
well. Beyond that point no forecaster can do much better, learned or exact. The horizon of even a
perfect model grows only by ln(10)/λ ≈ 1.7 s per decimal digit of initial precision. The
butterfly effect is not a weakness of the models. It is a property of the system, and it sets the
limit of prediction.

# References

* G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn, "Lyapunov characteristic exponents for
  smooth dynamical systems and for Hamiltonian systems; a method for computing all of them.
  Part 1: Theory", *Meccanica* 15, 9–20 (1980).
* R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, "Neural ordinary differential
  equations", *NeurIPS* (2018), arXiv:1806.07366.
* S. Greydanus, M. Dzamba, J. Yosinski, "Hamiltonian neural networks", *NeurIPS* (2019),
  arXiv:1906.01563.
* E. N. Lorenz, "Deterministic nonperiodic flow", *J. Atmos. Sci.* 20, 130–141 (1963).
* J. Pathak, B. Hunt, M. Girvan, Z. Lu, E. Ott, "Model-free prediction of large spatiotemporally
  chaotic systems from data: a reservoir computing approach", *Phys. Rev. Lett.* 120, 024102 (2018).
* T. Shinbrot, C. Grebogi, J. Wisdom, J. A. Yorke, "Chaos in a double pendulum", *Am. J. Phys.* 60,
  491–499 (1992).
* S. H. Strogatz, *Nonlinear Dynamics and Chaos*, 2nd ed., Westview Press (2015).
