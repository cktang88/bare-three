// Renders the bench scenes with the CPU backends and compares them with Dawn references (three's real
// WebGPURenderer, regenerate with `node bench/gallery.mjs`). Thresholds are mean absolute error per channel
// (0-255) and the share of pixels off by more than 32 levels.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three/webgpu';
import { createHQRenderer } from '../src/hq.mjs';
import { createSoftRenderer } from '../src/softrender.mjs';
import { createWasmRenderer } from '../src/softwasm.mjs';
import { decodePNG, encodePNG } from '../src/png.mjs';

const REF = new URL('./ref/', import.meta.url);
async function scene(name) { return (await import(`../bench/scenes/${name}.mjs`)).default(THREE, null); }
function diff(a, ref) {
  let sum = 0, bad = 0;
  for (let i = 0; i < a.length; i += 4) {
    let m = 0;
    for (let c = 0; c < 3; c++) { const d = Math.abs(a[i + c] - ref[i + c]); sum += d; if (d > m) m = d; }
    if (m > 32) bad++;
  }
  return { mae: sum / (a.length / 4 * 3), bad: bad / (a.length / 4) };
}
async function check(name, backend, W, H, maxMae, maxBad, { revision, ref: refDir = '' } = {}) {
  const { scene: sc, camera, frames } = await scene(name);
  camera.aspect = W / H; camera.updateProjectionMatrix();
  frames?.[0]?.before?.(frames[0].t);
  const opts = { width: W, height: H, toneMapping: 'none', points: 'webgpu', revision: revision ?? THREE.REVISION };
  const r = backend === 'hq' ? createHQRenderer(opts) : backend === 'js' ? createSoftRenderer(opts) : await createWasmRenderer(opts);
  const px = await r.render(sc, camera);
  const ref = decodePNG(fs.readFileSync(new URL(`${refDir}${name}-dawn.png`, REF)));
  // references are frame strips; compare against the first tile
  const tile = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) tile.set(ref.data.subarray(y * ref.width * 4, y * ref.width * 4 + W * 4), y * W * 4);
  const d = diff(px, tile);
  if (process.env.SAVE_DIFF) fs.writeFileSync(`/tmp/${name}-${backend}.png`, encodePNG(px, W, H));
  console.log(`# ${name}/${backend}${refDir ? ` (${refDir})` : ''}: mae ${d.mae.toFixed(2)}, ${(d.bad * 100).toFixed(2)}% pixels >32 off`);
  assert.ok(d.mae <= maxMae && d.bad <= maxBad, `${name}/${backend}: mae ${d.mae.toFixed(2)} (max ${maxMae}), ${(d.bad * 100).toFixed(2)}% pixels >32 off (max ${maxBad * 100}%)`);
  return d;
}

// knots: lit opaque geometry only; every backend should be close
test('knots100k hq vs dawn', () => check('knots100k', 'hq', 384, 216, 3, 0.01));
test('knots100k js vs dawn', () => check('knots100k', 'js', 384, 216, 3, 0.01));
test('knots100k wasm vs dawn', () => check('knots100k', 'wasm', 384, 216, 3, 0.01));
// features: hq models it all; the Gouraud backends miss lines/points/shadows/cutouts by design
test('features hq vs dawn', () => check('features', 'hq', 384, 216, 4, 0.04));
test('features wasm vs dawn (coarse)', () => check('features', 'wasm', 384, 216, 12, 0.2));
// hard: IBL, transmission, mipmapped textures, shadows; the TSL raymarch box cannot match on the CPU
test('hard hq vs dawn', () => check('hard', 'hq', 384, 288, 8, 0.08));
// hq follows the lighting model of the scene's three version: r186/r187 (test/ref/r186, rendered by three r186 on
// Dawn) differ from r188 (ambient/hemisphere specular, multi-bounce AO, LightProbe deprecated)
for (const [name, H, mae, bad] of [['knots100k', 216, 3, 0.01], ['features', 216, 4, 0.04], ['hard', 288, 8, 0.08]])
  test(`${name} hq (r186 model) vs dawn r186`, () => check(name, 'hq', 384, H, mae, bad, { revision: '186', ref: 'r186/' }));

test('png round trip', () => {
  const d = new Uint8Array(13 * 7 * 4).map((_, i) => (i * 31) & 255);
  assert.deepEqual(decodePNG(encodePNG(d, 13, 7)).data, d);
});
