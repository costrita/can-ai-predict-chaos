// Technical report. Build: make report  (Typst compiler from PyPI, root = repository).
// Tables read their numbers from results/metrics.json; figures are graphs/*.pdf.

#let m = json("/results/metrics.json")
#let f = m.forecasters
#let boot = m.paired_bootstrap_95ci
#let tl = m.lyapunov_time_s
#let lam = m.lyapunov_exponent_per_s

// fixed-decimal formatting
#let fx(x, d) = {
  let s = str(calc.round(x, digits: d))
  if d == 0 { return s }
  if not s.contains(".") { s += "." }
  s + "0" * (d - s.split(".").at(1).len())
}
// a x 10^b
#let sci(x, d: 1) = {
  let e = int(calc.floor(calc.log(calc.abs(x), base: 10)))
  let a = x / calc.pow(10.0, e)
  $#fx(a, d) times 10^(#e)$
}
#let ci(b, d: 2) = [#fx(b.median_difference, d) s (95 % CI #fx(b.ci95.at(0), d) to #fx(b.ci95.at(1), d) s)]
#let exact(e) = f.at("Exact, dθ0=1e" + e)  // e as a string: str(-7) would give a Unicode minus

#set document(title: "Can AI predict chaos?", author: "Alex Costrita", date: none)
#set page(
  paper: "a4",
  margin: (x: 2.3cm, top: 2.5cm, bottom: 2.4cm),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 {
      set text(size: 8.5pt, fill: luma(90))
      [_Can AI predict chaos?_ #h(1fr) A. Costrita]
    }
  },
)
#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 1.1em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.9em, text(size: 12.5pt, it))
#show heading.where(level: 2): it => block(above: 1.3em, below: 0.7em, text(size: 11pt, it))
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9pt)
#set figure(gap: 0.8em)
#show figure: set block(above: 1.4em, below: 1.4em)
#set table(stroke: none, inset: (x: 6pt, y: 3.5pt))
#show table: set par(justify: false)
#show table: set text(size: 9.5pt)
#show figure.caption: it => align(left, it)
#show table.cell.where(y: 0): set text(weight: "bold")
#let rule = table.hline(stroke: 0.6pt)
#let thin = table.hline(stroke: 0.3pt)

// ---------------------------------------------------------------- title
#align(center)[
  #v(1.2em)
  #text(size: 19pt, weight: "bold")[Can AI predict chaos?]
  #v(0.2em)
  #text(size: 12.5pt)[Neural forecasts of a double pendulum against the Lyapunov limit]
  #v(1em)
  #text(size: 11.5pt)[Alex Costrita]
  #v(0.1em)
  #text(size: 9.5pt, fill: luma(70))[December 2026 · code and data: `can-ai-predict-chaos`]
  #v(1.4em)
]

#pad(x: 1.6cm)[
  #set text(size: 9.5pt)
  #set par(justify: true)
  *Abstract.* Small neural networks (about 34 000 parameters) were trained to forecast a chaotic
  double pendulum one frame (1/60 s) at a time: a multilayer perceptron (MLP), a neural ordinary
  differential equation (neural ODE) and a Hamiltonian neural network (HNN). On 256 unseen chaotic
  starts, they keep the end bob within 0.1 m of the truth for a median of
  #fx(f.NODE.horizon_s_median, 2)–#fx(f.at("HNN-MS").horizon_s_median, 2) s, or
  #fx(f.NODE.horizon_lyapunov_times_median, 1)–#fx(f.at("HNN-MS").horizon_lyapunov_times_median, 1)
  Lyapunov times ($lambda = #fx(lam.median, 2)$ s#super[−1]). Their errors then grow at the same
  exponential rate as those of the exact equations started from a slightly wrong state: each
  network is worth an initial-angle uncertainty of about $10^(-3)$ rad. The exact equations follow
  the butterfly law closely, gaining #fx(m.butterfly_fit.seconds_per_decade_of_precision, 2) s of
  horizon per decade of initial precision against $ln 10 slash lambda =
  #fx(m.butterfly_fit.lyapunov_prediction_ln10_over_lambda, 2)$ s predicted. The HNN conserves
  energy 3–7 times better than the other models. Multi-step (rollout) fine-tuning lengthened the
  HNN's horizon by a small but significant #fx(boot.at("HNN-MS vs HNN").horizon.median_difference, 2) s
  and did not significantly change the MLP's. Neither gain can be told apart from an equal-budget
  one-step control.
]

#v(0.6em)

= Background

The double pendulum is a two-degree-of-freedom Hamiltonian system. Its motion is regular at low
energy and largely chaotic at high energy @shinbrot1992. In a chaotic region, two trajectories
that start a small distance $delta_0$ apart separate on average as

$ delta(t) approx delta_0 thin e^(lambda t), $ <eq:growth>

where $lambda > 0$ is the largest Lyapunov exponent @strogatz2015. If a forecast is useful while
$delta$ stays below a tolerance $Delta$, the prediction horizon is

$ T(delta_0) approx 1/lambda ln Delta/delta_0 , $ <eq:horizon>

which grows only logarithmically with the initial precision: each factor of 10 adds a fixed
$ln 10 slash lambda$. This is the practical meaning of the butterfly effect @lorenz1963. A learned
model adds its own error at every step. Once that error is in the linear regime, it is amplified
like any other perturbation. Learned forecasters of chaotic systems are therefore usually scored
by their valid prediction time in Lyapunov times @pathak2018. A model can also be compared with
the exact equations through the initial uncertainty that would give the same horizon.

This project continues a 2019 bibliographic study by the author and five fellow students, _Chaotic
physical systems and the butterfly effect_, which explored the Lorenz model and the double pendulum through Python
simulations.

= Method

== System and reference integrator

Two point masses $m_1 = m_2 = 1$ kg hang on massless rods $l_1 = l_2 = 1$ m, with $g = 9.81$ m/s²
and angles measured from the downward vertical. The state is $s = (theta_1, omega_1, theta_2,
omega_2)$. The standard equations of motion are integrated with classic fourth-order Runge–Kutta
(RK4) at $h = 1 slash 600$ s, the same parameters, equations and step as the live figure on
costrita.com. Unit tests check three things: the vector field is tangent to the energy surface
($nabla E dot f = 0$ to $10^(-6)$); the global error falls by $2^4$ when $h$ is halved (observed
order 3.93–3.95); and the energy drifts by about $10^(-6)$ J in 30 s. That drift is the error
floor of the "exact" reference.

== Initial conditions and datasets

Starts are released from rest, with $(theta_1, theta_2)$ drawn uniformly and accepted if the
energy lies in 10–25 J. The site's demo start $(2.2, 2.6)$ rad has 19.95 J, and the range at rest
is ±29.43 J. Each candidate is screened with a 40 s Benettin run and kept if its finite-time
exponent exceeds 0.5 s#super[−1]; every candidate in this band passed. The training set holds 4096
trajectories of 5 s (1.23 million one-step pairs), and the validation set 256 of 5 s. The test set
holds 256 trajectories of 30 s, each with exact twins started from $theta_1 + Delta theta_0$ for
$Delta theta_0 in {10^(-4), ..., 10^(-8)}$ rad. States are stored every 10 integration steps,
$Delta t = 1 slash 60$ s: one model step, or one frame at 60 fps. Seeds are fixed throughout.

== Lyapunov exponent

The largest exponent is estimated with the two-trajectory renormalisation method of Benettin et
al. @benettin1980. A companion trajectory starts at a Euclidean phase-space distance
$d_0 = 10^(-8)$ in a random direction. Every 10 steps its separation $d_i$ is measured,
$ln(d_i slash d_0)$ is accumulated, and the companion is pulled back to $d_0$ along the same
direction. After $K$ renormalisations of interval $tau$,

$ lambda approx 1/(K tau) sum_(i=1)^K ln d_i/d_0 , $ <eq:benettin>

with $K tau = 200$ s. Tests check that the estimate does not depend on $d_0$ and that near-linear
small oscillations give $lambda -> 0$.

== Models

All models encode each angle as $(cos theta, sin theta)$, so every prediction is $2 pi$-periodic.
They normalise the angular velocities with training statistics and share one network,
$6 -> 128 -> 128 -> 128 -> "out"$, with SiLU activations.

- *MLP* (34 436 parameters) predicts the normalised increment: $s_(n+1) = s_n + Delta s$.
- *Neural ODE* @chen2018 (34 436 parameters) predicts a vector field $f(s) approx dot(s)$; one step
  is one RK4 step of size $Delta t$ on $f$.
- *HNN* @greydanus2019 (34 049 parameters) predicts a scalar $H(q, p)$ in canonical coordinates
  $q = (theta_1, theta_2)$, $p = partial L slash partial omega$. The motion follows
  $dot(q) = partial H slash partial p$, $dot(p) = -partial H slash partial q$, obtained by automatic
  differentiation and advanced with one RK4 step. The change of coordinates uses the known mass
  matrix; that is the only physics the HNN receives besides its structure.

*One-step training.* All three models minimise the same loss: the mean squared error of the next
state, each component divided by the standard deviation of the true one-step increment. The
optimiser is Adam with a one-cycle schedule (peak $2 times 10^(-3)$) and batches of 4096, for
200, 150 and 100 epochs (MLP, neural ODE, HNN); the best validation checkpoint is kept.

*Multi-step training.* Starting from the one-step checkpoints, the MLP and the HNN were fine-tuned
on a rollout loss. Each model is unrolled $k$ steps from random window starts, the loss is averaged
over the $k$ steps, and the gradient is backpropagated through the whole rollout. The rollout
length follows a curriculum $k = 1 -> 8 -> 32$ (30 + 30 epochs for the MLP, 20 + 20 for the HNN).
One epoch is a fixed budget of $1.23 times 10^6$ model steps, as in one-step training. The peak
learning rate is $3 times 10^(-4) slash sqrt(k)$, gradients are clipped to norm 1, and the best
validation state of each stage is kept, counting the state that entered the stage. A *control*
run spends exactly the same extra budget at $k = 1$. Without it, a gain could come from the extra
training rather than from the rollout loss.

*Adoption rule* (fixed before evaluation). A multi-step model replaces its one-step version only
if the median-horizon gain on the test set is significant (paired bootstrap 95 % CI excluding 0)
and its energy drift is not worse.

== Evaluation

Every model is rolled out for 30 s (1800 steps, float32) from the exact initial state of each test
trajectory. The *prediction horizon* is the first time the forecast end bob is more than 0.1 m
from the true one, 2.5 % of the 4 m the bob can sweep. A forecast that never crosses is counted at
30 s (censored). The same definition applies to the perturbed exact trajectories and to a
persistence baseline that predicts no motion at all. Differences between forecasters are
differences of median horizon, or of median energy error. Their 95 % confidence intervals come
from 10 000 paired bootstrap resamples of the 256 test trajectories.

= Results

== How chaotic

Over the 256 test starts, $lambda$ has median *#fx(lam.median, 2) s#super[−1]* (IQR
#fx(lam.iqr.at(0), 2)–#fx(lam.iqr.at(1), 2)). The *Lyapunov time* is $1 slash lambda =$
*#fx(tl, 2) s*. The site's demo start gives #fx(lam.at("demo_start_2.2_2.6"), 2) s#super[−1].
Running estimates settle after about 100 s (@fig:lyap).

#figure(image("/graphs/lyapunov.pdf", width: 92%), caption: [
  Largest Lyapunov exponent. Left: running Benettin estimates for the site's demo start and five
  test starts. Right: distribution over the 256 test starts (200 s runs).
]) <fig:lyap>

== Horizons and the butterfly law

#let row(lab, key, extra: true) = {
  let v = f.at(key)
  (
    lab,
    fx(v.horizon_s_median, 2),
    [#fx(v.horizon_s_iqr.at(0), 2)–#fx(v.horizon_s_iqr.at(1), 2)],
    fx(v.horizon_lyapunov_times_median, 2),
    if extra and "one_step_state_error_median" in v { sci(v.one_step_state_error_median) } else { [] },
    if extra and "equivalent_dtheta0" in v { sci(v.equivalent_dtheta0) } else { [] },
  )
}

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, center, right, right, right),
    rule,
    [Forecaster], [Median (s)], [IQR (s)], [$T_lambda$], [One-step error], [Equiv. $Delta theta_0$ (rad)],
    thin,
    ..row([Persistence], "Persistence"),
    ..row([MLP], "MLP"),
    ..row([Neural ODE], "NODE"),
    ..row([HNN (one-step)], "HNN"),
    ..row([HNN, multi-step (adopted)], "HNN-MS"),
    ..row([MLP, multi-step (not adopted)], "MLP-MS"),
    thin,
    ..row([Exact, $Delta theta_0 = 10^(-4)$], "Exact, dθ0=1e-4", extra: false),
    ..row([Exact, $Delta theta_0 = 10^(-5)$], "Exact, dθ0=1e-5", extra: false),
    ..row([Exact, $Delta theta_0 = 10^(-6)$], "Exact, dθ0=1e-6", extra: false),
    ..row([Exact, $Delta theta_0 = 10^(-7)$], "Exact, dθ0=1e-7", extra: false),
    ..row([Exact, $Delta theta_0 = 10^(-8)$], "Exact, dθ0=1e-8", extra: false),
    rule,
  ),
  caption: [
    Prediction horizons over 256 test trajectories. $T_lambda$: median horizon in Lyapunov times.
    One-step error: median phase-space distance after one step from an exact state. Equivalent
    $Delta theta_0$: the initial uncertainty that gives the exact equations the same median
    horizon (from the butterfly fit). Censoring affects only $Delta theta_0 = 10^(-7)$ and
    $10^(-8)$, in #fx(100 * exact("-7").censored_fraction, 1) % and
    #fx(100 * exact("-8").censored_fraction, 1) % of the trajectories.
  ],
) <tab:horizons>

A straight-line fit of the median exact horizon against $log_10 Delta theta_0$ gives
*#fx(m.butterfly_fit.seconds_per_decade_of_precision, 3) s per decade*, against
$ln 10 slash lambda = #fx(m.butterfly_fit.lyapunov_prediction_ln10_over_lambda, 3)$ s predicted by
@eq:horizon from the independently measured exponent: the two agree to 1 % (@fig:butterfly).
All forecasts, learned or exact, show the same error growth (@fig:growth): a short transient, a
straight line of slope $lambda$ on a log scale, then saturation at the size of the attractor. The
learned models do not lose the trajectory faster than chaos does; they simply start higher. Within
a few frames their error reaches about $10^(-3)$, where a $Delta theta_0 approx 10^(-3)$ rad
perturbation would be.

#figure(image("/graphs/error_growth.pdf", width: 100%), caption: [
  Median error growth over the 256 test trajectories, in Lyapunov times. Left: phase-space distance
  with an $e^(lambda t)$ reference. Right: end-bob error and the 0.1 m horizon threshold. The
  shaded band is the MLP's interquartile range.
]) <fig:growth>

#figure(image("/graphs/butterfly.pdf", width: 78%), caption: [
  The butterfly law. Median horizon of the exact equations against the initial-angle uncertainty
  (error bars: IQR), with a straight-line fit. The networks' horizons are placed on the same line,
  which gives their equivalent initial uncertainty.
]) <fig:butterfly>

#figure(image("/graphs/horizons.pdf", width: 88%), caption: [
  Distribution of horizons per forecaster (in Lyapunov times; seconds on the top axis).
]) <fig:horizons>

*Model against model.* The adopted HNN (multi-step) has a longer median horizon than the MLP, by
#ci(boot.at("HNN-MS vs MLP").horizon), and than the neural ODE, by
#ci(boot.at("HNN-MS vs NODE").horizon). Between the one-step models, the HNN–MLP difference,
#ci(boot.at("HNN vs MLP").horizon), and the neural ODE–MLP difference,
#ci(boot.at("NODE vs MLP").horizon), are not significant. All of these are small next to the
spread across trajectories (@fig:horizons).

== Multi-step training

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    rule,
    [Comparison], [Horizon gain (s)], [95 % CI (s)], [Energy-error change at 30 s (J)],
    thin,
    ..for (key, lab) in (
      ("MLP-MS vs MLP", [MLP: multi-step − one-step]),
      ("MLP-CTL vs MLP", [MLP: control − one-step]),
      ("MLP-MS vs MLP-CTL", [MLP: multi-step − control]),
      ("HNN-MS vs HNN", [HNN: multi-step − one-step]),
      ("HNN-CTL vs HNN", [HNN: control − one-step]),
      ("HNN-MS vs HNN-CTL", [HNN: multi-step − control]),
    ) {
      let b = boot.at(key)
      let h = b.horizon
      let e = b.energy_30s
      (
        lab,
        if h.significant { strong(fx(h.median_difference, 3)) } else { fx(h.median_difference, 3) },
        [#fx(h.ci95.at(0), 3) to #fx(h.ci95.at(1), 3)],
        [#fx(e.median_difference, 4) (#fx(e.ci95.at(0), 4) to #fx(e.ci95.at(1), 4))],
      )
    },
    rule,
  ),
  caption: [
    Effect of multi-step training. Differences of medians over the 256 test trajectories, with
    paired bootstrap 95 % CIs; bold marks a CI that excludes 0.
  ],
) <tab:multistep>

@tab:multistep and @fig:multistep give the outcome. For the *HNN*, multi-step training lengthened
the median horizon by #ci(boot.at("HNN-MS vs HNN").horizon, d: 3), with no significant change in
energy drift. Under the adoption rule the multi-step HNN replaces the one-step one, and it is the
model exported for the browser. For the *MLP*, the gain of #ci(boot.at("MLP-MS vs MLP").horizon, d: 3)
is not significant, so the one-step MLP is kept.

The effect is small in either case: about 0.1 s, or a sixth of a Lyapunov time, against the 1.7 s
that one decade of precision buys. It is also not attributable to the rollout loss itself. The
equal-budget control gains #fx(boot.at("HNN-CTL vs HNN").horizon.median_difference, 3) s (HNN) and
#fx(boot.at("MLP-CTL vs MLP").horizon.median_difference, 3) s (MLP), and the multi-step models are
not significantly better than their controls. With a dozen comparisons, the HNN result's CI lower
bound of #fx(boot.at("HNN-MS vs HNN").horizon.ci95.at(0), 3) s is close to what chance alone
could produce. The honest reading is that rollout training with this curriculum and budget gives
at most a marginal improvement. That is consistent with @eq:horizon: shaving a fraction off a
one-step error of $6 times 10^(-4)$ moves the horizon by a fraction of $ln 10 slash lambda$.

#figure(image("/graphs/multistep.pdf", width: 100%), caption: [
  Multi-step against one-step training. Left: median end-bob error. Middle and right: differences
  in median horizon and in median energy error at 30 s, with paired bootstrap 95 % CIs (filled
  markers: CI excludes 0).
]) <fig:multistep>

== Energy and long-term behaviour

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    rule,
    [Forecaster], [Median $|E - E_0|$ after 5 s (J)], [after 30 s (J)],
    thin,
    ..for (lab, key) in (
      ([MLP], "MLP"), ([Neural ODE], "NODE"), ([HNN (one-step)], "HNN"), ([HNN (multi-step)], "HNN-MS"),
    ) {
      let v = f.at(key)
      (lab, fx(v.energy_error_J_median_at_5s, 3), fx(v.energy_error_J_median_at_30s, 3))
    },
    [Exact RK4], [], sci(m.exact_rk4_energy_error_J_median_at_30s),
    rule,
  ),
  caption: [Energy drift of the forecasts. Initial energies are 10–25 J.],
) <tab:energy>

No network blows up over 30 s or 60 s. Their phase portraits over 60 s (@fig:phase) fill the same
region, with the same structures, as the true one. The models have learned the "climate" of the
pendulum even after losing the "weather". The HNN's Hamiltonian structure gives it 3–7 times less
energy drift (@tab:energy, @fig:energy). It still drifts, because RK4 is not symplectic and the
learned $H$ is not exactly the true energy.

#figure(image("/graphs/phase_portraits.pdf", width: 100%), caption: [
  Phase portraits of the outer rod over 60 s from the same start: truth and the three headline
  models.
]) <fig:phase>

#figure(image("/graphs/energy_drift.pdf", width: 72%), caption: [
  Energy error of the forecasts (median and IQR), against the exact integrator's own drift.
]) <fig:energy>

#figure(image("/graphs/trajectories.pdf", width: 92%), caption: [
  One test trajectory. Top: both angles, true and forecast. Bottom: end-bob error of each
  forecaster and of the perturbed exact solutions; dotted vertical lines mark the models' horizons.
]) <fig:traj>

= Discussion

*What the networks achieve.* With no equations given (MLP, neural ODE), or only the structure of
Hamiltonian mechanics (HNN), 34 000 parameters learn the dynamics well enough to forecast an unseen
pendulum for about 4.5–5 Lyapunov times. That is more than 20 times the persistence horizon.

*What limits them.* The networks' one-step error, about $6 times 10^(-4)$ in phase space, is far
above float32 rounding. Chaos amplifies it exactly as it amplifies an error in the initial
condition. Each tenfold reduction of the model error buys only $ln 10 slash lambda approx 1.7$ s.
Even the exact equations with the angle known to $10^(-8)$ rad, 10 nm at the tip of a 1 m rod,
see only #fx(exact("-8").horizon_s_median, 0) s ahead. A real pendulum filmed with a camera, at
perhaps $10^(-3)$ rad, would be predictable for about 3–4 s, roughly as far as the networks already
see. For a measured pendulum, the limit comes from the measurement, not from the model.

*Limitations.*
- All starts are released from rest, in one energy band (10–25 J). The mixed regular-chaotic
  regime at lower energy was not tested.
- The horizon depends on the 0.1 m threshold. Because the error grows exponentially, another
  threshold shifts all horizons by about the same amount and leaves the comparisons unchanged.
- The data are noise-free simulations without friction.
- The HNN is given the canonical transform through the known mass matrix.
- Each model has one training seed, and seed-to-seed variation was not measured. The differences
  between models are smaller than the spread across trajectories.
- Only one curriculum and budget was tried for multi-step training, and the neural ODE was not
  fine-tuned.

= Conclusion

Neural networks can forecast a chaotic double pendulum, and for about 4.5–5 Lyapunov times they do
it well. Beyond that point no forecaster can do much better, learned or exact. The horizon of even
a perfect model grows only by $ln 10 slash lambda approx 1.7$ s per decimal digit of initial
precision. Training on longer rollouts barely moves this limit, because the limit is not in the
model. The butterfly effect is a property of the system, and it sets the limit of prediction.

#v(0.8em)
#bibliography("refs.bib", title: "References", style: "american-physics-society")
