/**
 * Proves the plain TypeScript inference reproduces PyTorch.
 * Run: node --test export/chaos-model.test.ts   (Node >= 23.6 runs TypeScript directly)
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { loadModel, type ModelSpec } from './chaos-model.ts';

const here = new URL('.', import.meta.url);
const vectors = JSON.parse(readFileSync(new URL('test_vectors.json', here), 'utf8'));

// float64 PyTorch with the same float32 weights: only summation order differs.
const TOL64_STEP = 1e-10;
const TOL64_ROLLOUT = 1e-7;
// float32 PyTorch, as trained: single steps agree to float32 rounding; over 120 chaotic steps
// the rounding differences grow, so the rollout bound is looser.
const TOL32_STEP = 2e-5;
const TOL32_ROLLOUT = 2e-2;

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

for (const name of Object.keys(vectors.models)) {
  const spec: ModelSpec = JSON.parse(readFileSync(new URL(`models/${name}.json`, here), 'utf8'));
  const model = loadModel(spec);
  const ref = vectors.models[name];

  test(`${name}: single steps match PyTorch`, () => {
    let e64 = 0;
    let e32 = 0;
    vectors.states.forEach((s: number[], i: number) => {
      const y = model.step(s);
      e64 = Math.max(e64, maxAbsDiff(y, ref.step_float64[i]));
      e32 = Math.max(e32, maxAbsDiff(y, ref.step_float32[i]));
    });
    assert.ok(e64 < TOL64_STEP, `float64 max diff ${e64}`);
    assert.ok(e32 < TOL32_STEP, `float32 max diff ${e32}`);
  });

  test(`${name}: 2 s rollouts match PyTorch`, () => {
    let e64 = 0;
    let e32 = 0;
    vectors.rollout_starts.forEach((s0: number[], k: number) => {
      let s: ArrayLike<number> = s0;
      for (let t = 1; t <= vectors.rollout_steps; t++) {
        s = model.step(s);
        e64 = Math.max(e64, maxAbsDiff(s, ref.rollout_float64[k][t]));
        e32 = Math.max(e32, maxAbsDiff(s, ref.rollout_float32[k][t]));
      }
    });
    assert.ok(e64 < TOL64_ROLLOUT, `float64 max diff ${e64}`);
    assert.ok(e32 < TOL32_ROLLOUT, `float32 max diff ${e32}`);
  });

  test(`${name}: parameter count is browser sized`, () => {
    assert.equal(spec.weights.count, spec.n_params);
    assert.ok(spec.n_params >= 20000 && spec.n_params <= 50000);
  });
}

test('manifest: the default model is listed, loads and steps', () => {
  const manifest = JSON.parse(readFileSync(new URL('manifest.json', here), 'utf8'));
  assert.ok(manifest.default in manifest.models, `default ${manifest.default} not in manifest`);
  assert.deepEqual(Object.keys(manifest.models).sort(), Object.keys(vectors.models).sort());
  const entry = manifest.models[manifest.default];
  const spec: ModelSpec = JSON.parse(readFileSync(new URL(entry.file, here), 'utf8'));
  assert.equal(spec.model, manifest.default);
  assert.equal(spec.n_params, entry.n_params);
  const s = loadModel(spec).step([2.2, 0, 2.6, 0]);
  assert.ok(s.every(Number.isFinite));
});
