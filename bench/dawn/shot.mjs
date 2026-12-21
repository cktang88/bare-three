#!/usr/bin/env node
// Reference renderer: three's real WebGPURenderer on Dawn (npm `webgpu`) in plain Node, with SwiftShader (or any
// Vulkan ICD in VK_ICD_FILENAMES, e.g. Mesa lavapipe) as the "GPU". Same scene-module contract as bin/shot.mjs.
//   node bench/dawn/shot.mjs <scene-module> <out.png> [W] [H] [--tm=none|aces]
// Scene modules may return `options: { shadows: true }`. Renders into a RenderTarget, so like any RT in three
// there is no output transform; we encode linear -> sRGB on readback (and apply ACES on the CPU if --tm=aces).
import { create, globals } from 'webgpu';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { encodePNG } from '../../src/png.mjs';

const T0 = performance.now();
function pickIcd() {
  if (process.env.VK_ICD_FILENAMES && fs.existsSync(process.env.VK_ICD_FILENAMES)) return;
  const roots = ['/opt/pw-browsers', `${process.env.HOME}/.cache/ms-playwright`];
  for (const r of roots) {
    if (!fs.existsSync(r)) continue;
    const f = fs.readdirSync(r, { recursive: true }).map(String).find((p) => p.endsWith('vk_swiftshader_icd.json'));
    if (f) { process.env.VK_ICD_FILENAMES = path.join(r, f); return; }
  }
}
pickIcd();
const fakeCanvas = (w = 1, h = 1) => ({ width: w, height: h, style: {}, addEventListener() {}, removeEventListener() {}, getContext: () => null, getRootNode() { return this; } });
Object.assign(globalThis, globals);
const g = globalThis;
Object.defineProperty(g, 'navigator', { value: { gpu: create([]), userAgent: 'node', hardwareConcurrency: 4 }, configurable: true });
g.self = g; g.window = g; g.requestAnimationFrame = (f) => setTimeout(() => f(performance.now()), 16); g.cancelAnimationFrame = clearTimeout;
g.document = { createElementNS: () => fakeCanvas(), createElement: () => fakeCanvas(), body: { appendChild() {} } };
g.innerWidth = 1280; g.innerHeight = 720; g.devicePixelRatio = 1; g.addEventListener = () => {}; g.removeEventListener = () => {};

const pos = [], flags = {};
for (const a of process.argv.slice(2)) { const m = /^--([\w-]+)=(.*)$/.exec(a); if (m) flags[m[1]] = m[2]; else pos.push(a); }
const [modPath, out = 'dawn.png', ws = '512', hs = '384'] = pos;
const W = +ws, H = +hs;
const THREE = await import('three/webgpu');
const TSL = await import('three/tsl');
const mod = await import(pathToFileURL(path.resolve(modPath)).href);
const { scene, camera, frames, options = {} } = await mod.default(THREE, TSL);
if (camera.aspect !== undefined) { camera.aspect = W / H; camera.updateProjectionMatrix(); }
const tLoad = performance.now();
const renderer = new THREE.WebGPURenderer({ canvas: fakeCanvas(W, H), antialias: false });
await renderer.init();
if (options.shadows) { renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap; }
const rt = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType }); // HDR target: tone map on readback
const list = frames ?? [{ t: 0 }];
const sheet = new Uint8Array(W * list.length * H * 4);
const aces = (r, g, b) => {
  const k = 1 / 0.6; r *= k; g *= k; b *= k;
  const f = (v) => (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
  const x = f(0.59719 * r + 0.35458 * g + 0.04823 * b), y = f(0.07600 * r + 0.90834 * g + 0.01566 * b), z = f(0.02840 * r + 0.13383 * g + 0.83777 * b);
  return [1.60475 * x - 0.53108 * y - 0.07367 * z, -0.10208 * x + 1.10813 * y - 0.00605 * z, -0.00327 * x - 0.07276 * y + 1.07602 * z];
};
const enc = (v) => Math.round(255 * Math.min(1, Math.max(0, v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)));
const times = [];
for (let f = 0; f < list.length; f++) {
  const t = performance.now();
  list[f].before?.(list[f].t);
  renderer.setRenderTarget(rt);
  renderer.render(scene, camera);
  const px = await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H); // Uint16 half floats, rows padded to 256 B
  const rowBytes = W * 8, stride = px.byteLength === W * H * 8 ? rowBytes : Math.ceil(rowBytes / 256) * 256;
  const half = new Uint16Array(px.buffer, px.byteOffset, px.byteLength / 2);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * stride) / 2 + x * 4;
    let c = [THREE.DataUtils.fromHalfFloat(half[i]), THREE.DataUtils.fromHalfFloat(half[i + 1]), THREE.DataUtils.fromHalfFloat(half[i + 2])];
    if (flags.tm === 'aces') c = aces(c[0], c[1], c[2]);
    const o = (y * W * list.length + f * W + x) * 4;
    sheet[o] = enc(c[0]); sheet[o + 1] = enc(c[1]); sheet[o + 2] = enc(c[2]); sheet[o + 3] = 255;
  }
  times.push(Math.round(performance.now() - t));
}
fs.writeFileSync(out, encodePNG(sheet, W * list.length, H));
console.log(JSON.stringify({ out: path.resolve(out), backend: 'dawn+' + path.basename(path.dirname(process.env.VK_ICD_FILENAMES ?? 'native')), ms: { load: Math.round(tLoad - T0), frames: times, total: Math.round(performance.now() - T0) }, rssMB: Math.round(process.memoryUsage().rss / 1048576) }));
process.exit(0);
