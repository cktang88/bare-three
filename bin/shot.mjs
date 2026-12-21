#!/usr/bin/env node
// One-shot render (no daemon):
//   node bin/shot.mjs <scene-module> <out.png> [W] [H] [--backend=auto|hq|js|wasm|dawn] [--ss=2] [--tm=aces] [--orbit=4] [--three=webgpu|core]
// Runs in Node, Bun (bun bin/shot.mjs ...) and Deno (deno run -A bin/shot.mjs ...).
// three is resolved from the scene's own project (nearest node_modules above the scene file, or --root=<dir>),
// else from bare-three,
// so the scene and its imports share one copy of three. --three=core hands the scene plain `three` (about 15 MB
// lighter than three/webgpu, but no TSL and no dawn backend).
import path from 'node:path';
import { runJob } from '../src/job.mjs';
import { resolveFrom } from '../src/resolve.mjs';

const pos = [], flags = {};
for (const a of process.argv.slice(2)) {
  const m = /^--([\w-]+)(?:=(.*))?$/.exec(a);
  if (m) flags[m[1]] = m[2] ?? 'true'; else pos.push(a);
}
const [scene, out = 'out.png', w = '512', h = '384'] = pos;
if (!scene) { console.error('usage: shot.mjs <scene-module> <out.png> [W] [H] [--backend=auto|hq|js|wasm|dawn] [--ss=N] [--tm=none|aces] [--orbit=N] [--three=webgpu|core]'); process.exit(2); }
const flavor = flags.three === 'core' ? 'core' : 'webgpu';
const from = flags.root ? path.resolve(flags.root) : path.dirname(path.resolve(scene)); // --root=<project> to use another project's three
const spec = flavor === 'webgpu' ? 'three/webgpu' : 'three';
const THREE = await import(resolveFrom(from, spec) ?? spec);
const TSL = flavor === 'webgpu' ? await import(resolveFrom(from, 'three/tsl') ?? 'three/tsl') : null;
let code = 0;
try {
  const res = await runJob({ scene, out, w, h, ...flags }, THREE, TSL);
  console.log(JSON.stringify({ ...res, rssMB: Math.round(process.memoryUsage().rss / 1048576) }));
} catch (e) { console.error(String(e?.stack || e)); code = 1; }
process.exit(code); // the dawn backend keeps native handles alive
