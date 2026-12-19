/**
 * Plain TypeScript inference for the models of "Can AI predict chaos?". No ML library.
 *
 * Load a spec from export/models/<name>.json and call step(state) once per frame (dt = 1/60 s).
 * State: [theta1, omega1, theta2, omega2] (rad, rad/s), angles from the downward vertical.
 * Arithmetic is float64 on the float32 weights. Works in the browser and in Node (needs atob).
 */

export interface Layer {
  in: number;
  out: number;
  activation: 'silu' | 'linear';
}

export interface ModelSpec {
  model: 'mlp' | 'node' | 'hnn';
  n_params: number;
  dt: number;
  physics: { m1: number; m2: number; l1: number; l2: number; g: number; h: number; substeps: number };
  layers: Layer[];
  normalisation: Record<string, number[] | number>;
  weights: { count: number; data: string };
}

export type State = ArrayLike<number>;

interface Dense {
  W: Float32Array; // out x in, row-major
  b: Float32Array;
  nIn: number;
  nOut: number;
  silu: boolean;
}

function decode(data: string, count: number): Float32Array {
  const bin = atob(data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = view.getFloat32(4 * i, true);
  return out;
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** A small MLP with SiLU hidden layers. forward() keeps pre-activations so grad() can backpropagate. */
class Net {
  layers: Dense[] = [];
  pre: Float64Array[] = [];
  act: Float64Array[] = [];

  constructor(spec: ModelSpec) {
    const w = decode(spec.weights.data, spec.weights.count);
    let o = 0;
    for (const l of spec.layers) {
      const W = w.subarray(o, o + l.in * l.out);
      o += l.in * l.out;
      const b = w.subarray(o, o + l.out);
      o += l.out;
      this.layers.push({ W, b, nIn: l.in, nOut: l.out, silu: l.activation === 'silu' });
      this.pre.push(new Float64Array(l.out));
      this.act.push(new Float64Array(l.out));
    }
    if (o !== w.length) throw new Error(`weight count mismatch: used ${o} of ${w.length}`);
  }

  forward(x: ArrayLike<number>): Float64Array {
    let a: ArrayLike<number> = x;
    for (let k = 0; k < this.layers.length; k++) {
      const { W, b, nIn, nOut, silu } = this.layers[k];
      const z = this.pre[k];
      const y = this.act[k];
      for (let i = 0; i < nOut; i++) {
        let sum = b[i];
        const row = i * nIn;
        for (let j = 0; j < nIn; j++) sum += W[row + j] * a[j];
        z[i] = sum;
        y[i] = silu ? sum * sigmoid(sum) : sum;
      }
      a = y;
    }
    return this.act[this.layers.length - 1];
  }

  /** Gradient of the scalar output with respect to the input, for the last forward() call. */
  grad(): Float64Array {
    let g = new Float64Array([1]);
    for (let k = this.layers.length - 1; k >= 0; k--) {
      const { W, nIn, nOut, silu } = this.layers[k];
      const z = this.pre[k];
      if (silu) {
        for (let i = 0; i < nOut; i++) {
          const s = sigmoid(z[i]);
          g[i] *= s * (1 + z[i] * (1 - s));
        }
      }
      const prev = new Float64Array(nIn);
      for (let i = 0; i < nOut; i++) {
        const gi = g[i];
        const row = i * nIn;
        for (let j = 0; j < nIn; j++) prev[j] += W[row + j] * gi;
      }
      g = prev;
    }
    return g;
  }
}

type Field = (s: Float64Array) => Float64Array;

function rk4(f: Field, s: Float64Array, h: number): Float64Array {
  const k1 = f(s);
  const k2 = f(s.map((v, i) => v + 0.5 * h * k1[i]));
  const k3 = f(s.map((v, i) => v + 0.5 * h * k2[i]));
  const k4 = f(s.map((v, i) => v + h * k3[i]));
  return s.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}

export interface Forecaster {
  spec: ModelSpec;
  /** The predicted state dt = 1/60 s later. Does not modify its argument. */
  step(s: State): Float64Array;
}

export function loadModel(spec: ModelSpec): Forecaster {
  const net = new Net(spec);
  const n = spec.normalisation as Record<string, number[]>;
  const eStd = spec.normalisation.e_std as number;
  const { m1, m2, l1, l2 } = spec.physics;
  const dt = spec.dt;
  const x = new Float64Array(6);

  const featuresW = (t1: number, w1: number, t2: number, w2: number) => {
    x[0] = Math.cos(t1);
    x[1] = Math.sin(t1);
    x[2] = Math.cos(t2);
    x[3] = Math.sin(t2);
    x[4] = (w1 - n.w_mean[0]) / n.w_std[0];
    x[5] = (w2 - n.w_mean[1]) / n.w_std[1];
    return x;
  };

  if (spec.model === 'mlp') {
    return {
      spec,
      step(s) {
        const y = net.forward(featuresW(s[0], s[1], s[2], s[3]));
        const out = new Float64Array(4);
        for (let i = 0; i < 4; i++) out[i] = s[i] + y[i] * n.ds_std[i] + n.ds_mean[i];
        return out;
      },
    };
  }

  if (spec.model === 'node') {
    const field: Field = (s) => {
      const y = net.forward(featuresW(s[0], s[1], s[2], s[3]));
      return Float64Array.from({ length: 4 }, (_, i) => y[i] * n.f_std[i]);
    };
    return { spec, step: (s) => rk4(field, Float64Array.from(s), dt) };
  }

  // HNN: canonical coordinates z = [q1, q2, p1, p2], learned Hamiltonian, Hamilton's equations.
  const field: Field = (z) => {
    const [q1, q2, p1, p2] = z;
    x[0] = Math.cos(q1);
    x[1] = Math.sin(q1);
    x[2] = Math.cos(q2);
    x[3] = Math.sin(q2);
    x[4] = (p1 - n.p_mean[0]) / n.p_std[0];
    x[5] = (p2 - n.p_mean[1]) / n.p_std[1];
    net.forward(x);
    const g = net.grad();
    const dHdq1 = eStd * (-g[0] * x[1] + g[1] * x[0]);
    const dHdq2 = eStd * (-g[2] * x[3] + g[3] * x[2]);
    const dHdp1 = (eStd * g[4]) / n.p_std[0];
    const dHdp2 = (eStd * g[5]) / n.p_std[1];
    return new Float64Array([dHdp1, dHdp2, -dHdq1, -dHdq2]);
  };
  const toCanonical = (s: State) => {
    const c = Math.cos(s[0] - s[2]);
    return new Float64Array([
      s[0],
      s[2],
      (m1 + m2) * l1 * l1 * s[1] + m2 * l1 * l2 * s[3] * c,
      m2 * l2 * l2 * s[3] + m2 * l1 * l2 * s[1] * c,
    ]);
  };
  const fromCanonical = (z: Float64Array) => {
    const c = Math.cos(z[0] - z[1]);
    const a = (m1 + m2) * l1 * l1;
    const b = m2 * l1 * l2 * c;
    const d = m2 * l2 * l2;
    const det = a * d - b * b;
    return new Float64Array([z[0], (d * z[2] - b * z[3]) / det, z[1], (a * z[3] - b * z[2]) / det]);
  };
  return { spec, step: (s) => fromCanonical(rk4(field, toCanonical(s), dt)) };
}
