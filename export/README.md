# Browser export

Everything needed to run the trained forecasters in a web page, with no ML library.

| File | What it is |
|---|---|
| `models/mlp.json`, `models/node.json`, `models/hnn.json` | One self-contained spec per model: architecture, timestep, physical parameters, normalisation constants, and the weights as base64 little-endian float32 |
| `chaos-model.ts` | Plain TypeScript inference (~200 lines): `loadModel(spec).step(state)` |
| `chaos-model.test.ts` | Node test: the TypeScript output matches PyTorch |
| `test_vectors.json` | PyTorch reference outputs (single steps and 2 s rollouts), written by `python -m chaos.export` |

## Use

```ts
import { loadModel } from './chaos-model.ts';

const spec = await (await fetch('/models/mlp.json')).json();
const model = loadModel(spec);
let s = [2.2, 0, 2.6, 0]; // [theta1, omega1, theta2, omega2], released from rest
function frame() {
  s = model.step(s); // dt = spec.dt = 1/60 s, one step per 60 fps frame
  // draw the bobs at (l1 sin t1, l1 cos t1) and (+ l2 sin t2, + l2 cos t2), y down
  requestAnimationFrame(frame);
}
```

The physical parameters (`m1 = m2 = 1 kg`, `l1 = l2 = 1 m`, `g = 9.81 m/s²`) and the reference
integrator (RK4, `h = 1/600 s`, 10 steps per frame) are the same as the live double-pendulum
figure on costrita.com, so the exact solution and the network can run side by side.

## Spec format

* `layers`: dense layers in order; `silu(x) = x / (1 + exp(-x))` on every hidden layer, the last one is linear.
* `weights.data`: for each layer, the weight matrix (out × in, row-major) then the bias.
* `features`: how the 6 network inputs are built from the state; angles enter as (cos, sin).
* `step`: one line describing the update. In short:
  * **mlp**: `s' = s + net(x) * ds_std + ds_mean` — one network evaluation per frame.
  * **node**: the network is a vector field `ds/dt = net(x) * f_std`, advanced by one RK4 step of `dt` — four evaluations per frame.
  * **hnn**: the network is a Hamiltonian `H(q, p) = net(x) * e_std` in canonical coordinates; Hamilton's equations are advanced by one RK4 step — four evaluations plus four backward passes per frame.

## Test

```sh
node --test export/chaos-model.test.ts   # Node >= 23.6 runs TypeScript directly
```

The test compares against PyTorch in float64 (same float32 weights; agreement to ~1e-12) and in
float32 as trained (agreement to float32 rounding on single steps).
