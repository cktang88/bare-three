#!/usr/bin/env node
// One-shot render (no daemon): node bin/shot.mjs <scene-module> <out.png> [W] [H] [--ss=2] [--tm=aces] [--backend=js|wasm] [--orbit=4] [--three=webgpu]
// Runs in Node, Bun (bun bin/shot.mjs ...) and Deno (deno run -A bin/shot.mjs ...).
import { runJob } from '../src/job.mjs';

const pos = [], flags = {};
for (const a of process.argv.slice(2)) { const m = /^--([\w-]+)=(.*)$/.exec(a); if (m) flags[m[1]] = m[2]; else pos.push(a); }
const [scene, out = 'out.png', w = '512', h = '384'] = pos;
if (!scene) { console.error('usage: shot.mjs <scene-module> <out.png> [W] [H] [--ss=N] [--tm=none|aces] [--backend=auto|js|wasm] [--orbit=N] [--three=core|webgpu]'); process.exit(2); }
const THREE = await import(flags.three === 'webgpu' ? 'three/webgpu' : 'three');
const TSL = flags.three === 'webgpu' ? await import('three/tsl') : null;
const res = await runJob({ scene, out, w, h, ...flags }, THREE, TSL);
const mem = process.memoryUsage();
console.log(JSON.stringify({ ...res, rssMB: Math.round(mem.rss / 1048576) }));
process.exit(0); // the dawn backend keeps native handles alive
