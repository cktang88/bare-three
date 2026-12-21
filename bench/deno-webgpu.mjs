// Experiment: three's WebGPURenderer on Deno's built-in WebGPU (wgpu) instead of Dawn.
//   deno run -A --unstable-webgpu bench/deno-webgpu.mjs <scene> <out.png> [W] [H]
import * as THREE from 'three/webgpu';
import * as TSL from 'three/tsl';
import { encodePNG } from '../src/png.mjs';
const [scenePath, out = 'deno.png', ws = '512', hs = '384'] = Deno.args;
const W = +ws, H = +hs, t0 = performance.now();
const fake = { width: W, height: H, style: {}, addEventListener() {}, removeEventListener() {}, getContext: () => null, getRootNode() { return this; } };
globalThis.document ??= { createElementNS: () => fake, createElement: () => fake, body: { appendChild() {} } };
globalThis.self ??= globalThis; globalThis.window ??= globalThis;
globalThis.requestAnimationFrame ??= (f) => setTimeout(() => f(performance.now()), 16); globalThis.cancelAnimationFrame ??= clearTimeout;
const { scene, camera, frames } = await (await import(new URL(scenePath, `file://${Deno.cwd()}/`).href)).default(THREE, TSL);
camera.aspect = W / H; camera.updateProjectionMatrix();
const renderer = new THREE.WebGPURenderer({ canvas: fake, antialias: false });
await renderer.init();
renderer.shadowMap.enabled = true;
const rt = new THREE.RenderTarget(W, H, { type: THREE.UnsignedByteType });
// a UnsignedByte render target holds LINEAR values (no output transform on RTs): sRGB-encode on readback
const ENC = new Uint8Array(256).map((_, i) => { const v = i / 255; return Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)); });
const times = [], list = frames ?? [{ t: 0 }], sheet = new Uint8Array(W * list.length * H * 4);
for (let f = 0; f < list.length; f++) {
  const t = performance.now(); list[f].before?.(list[f].t);
  renderer.setRenderTarget(rt); renderer.render(scene, camera);
  const px = await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H);
  const stride = px.length === W * H * 4 ? W * 4 : Math.ceil(W * 4 / 256) * 256;
  for (let y = 0; y < H; y++) for (let x = 0; x < W * 4; x++) sheet[(y * W * list.length + f * W) * 4 + x] = x % 4 === 3 ? 255 : ENC[px[y * stride + x]];
  times.push(Math.round(performance.now() - t));
}
Deno.writeFileSync(out, encodePNG(sheet, W * list.length, H));
console.log(JSON.stringify({ backend: 'deno-wgpu ' + renderer.backend.constructor.name, frames: times, total: Math.round(performance.now() - t0) }));
Deno.exit(0);
