// dawn backend checks that need the real WebGPURenderer (skipped when the `webgpu` package is missing).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { decodePNG } from '../src/png.mjs';

const root = new URL('..', import.meta.url).pathname;
const hasDawn = fs.existsSync(path.join(root, 'node_modules/webgpu'));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bt-dawn-'));
function shot(scene, name, env = {}, extra = []) {
  const out = path.join(tmp, name + '.png');
  const res = execFileSync(process.execPath, ['bin/shot.mjs', scene, out, '256', '144', '--backend=dawn', ...extra], { cwd: root, env: { ...process.env, ...env }, encoding: 'utf8' });
  return { res: JSON.parse(res.trim().split('\n').pop()), px: decodePNG(fs.readFileSync(out)).data };
}

// THREE_R186_ROOT=<project with three 0.186.x and webgpu installed> also runs it on r186, whose DynamicLightsNode
// drops the environment and light map (fixed upstream in r187, patched in src/dynlights.mjs)
const roots = [['own three', null], ['r186', process.env.THREE_R186_ROOT]];
for (const [label, troot] of roots) {
  const skip = !hasDawn || (troot !== null && !(troot && fs.existsSync(path.join(troot, 'node_modules/three'))));
  test(`dawn (${label}): DynamicLighting (many lights) matches default lighting, environment and light map included`, { skip }, () => {
    const x = troot ? [`--root=${troot}`] : [], tag = label.replace(/\W/g, '');
    const a = shot('test/scenes/many-lights.mjs', `default-${tag}`, { BARE_THREE_DYN_LIGHTS: '0' }, x);
    const b = shot('test/scenes/many-lights.mjs', `dynamic-${tag}`, {}, x);
    assert.equal(b.res.lighting, 'dynamic', 'auto mode switches to DynamicLighting above 16 lights');
    assert.equal(a.res.lighting, 'default');
    let sum = 0; for (let i = 0; i < a.px.length; i++) sum += a.px[i];
    assert.ok(sum / a.px.length > 40, 'scene is lit');
    // the light loop sums in a different float order than unrolled code: rounding only (max 6 levels in one
    // channel, mean 0.02 here). The unpatched r186 addon drops the environment light: far off.
    let max = 0, tot = 0; for (let i = 0; i < a.px.length; i++) { const d = Math.abs(a.px[i] - b.px[i]); tot += d; if (d > max) max = d; }
    assert.ok(max <= 8 && tot / a.px.length < 0.1, `max ${max}, mean ${tot / a.px.length}`);
  });
}
