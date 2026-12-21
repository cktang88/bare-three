// dawn backend: three's real WebGPURenderer running on Dawn (npm `webgpu`) inside Node, with a CPU Vulkan
// driver (SwiftShader from a Playwright/Chromium install, or Mesa lavapipe via VK_ICD_FILENAMES) when no GPU
// exists. Exact three.js output, TSL included; the price is ~200-350 MB and shader-compile time on first frame.
// Optional peer dependency: `npm i webgpu`.
import fs from 'node:fs';
import path from 'node:path';

let installed = false;
/** Point the Vulkan loader at a CPU driver when none is configured. Must run on the MAIN thread: a worker's
 * process.env is a private copy that native code (the Vulkan loader) never sees. */
export function pickIcd() {
  if (process.env.VK_ICD_FILENAMES && fs.existsSync(process.env.VK_ICD_FILENAMES)) return;
  if (process.env.BARE_THREE_VK === 'native') return; // let the Vulkan loader find a real GPU driver
  // Prefer Mesa lavapipe (apt install mesa-vulkan-drivers): ~1.8x faster wall and ~2.6x less CPU than SwiftShader
  // on our benches. Fall back to the SwiftShader ICD that ships with Chromium/Playwright.
  for (const d of ['/usr/share/vulkan/icd.d', '/etc/vulkan/icd.d']) {
    const f = fs.existsSync(d) && fs.readdirSync(d).find((x) => /^lvp_icd\..*json$/.test(x));
    if (f) { process.env.VK_ICD_FILENAMES = path.join(d, f); process.env.LP_NUM_THREADS ??= '2'; return; }
  }
  for (const r of ['/opt/pw-browsers', `${process.env.HOME}/.cache/ms-playwright`]) {
    if (!fs.existsSync(r)) continue;
    const f = fs.readdirSync(r, { recursive: true }).map(String).find((p) => p.endsWith('vk_swiftshader_icd.json'));
    if (f) { process.env.VK_ICD_FILENAMES = path.join(r, f); return; }
  }
}
const fakeCanvas = (w = 1, h = 1) => ({ width: w, height: h, style: {}, addEventListener() {}, removeEventListener() {}, getContext: () => null, getRootNode() { return this; } });

/** Install navigator.gpu and the few DOM-ish globals three/webgpu touches. Safe to call more than once. */
export async function installDawn() {
  if (installed) return; installed = true;
  pickIcd();
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  const g = globalThis;
  Object.defineProperty(g, 'navigator', { value: { gpu: create([]), userAgent: 'node', hardwareConcurrency: 4 }, configurable: true });
  g.self ??= g; g.window ??= g;
  g.requestAnimationFrame ??= (f) => setTimeout(() => f(performance.now()), 16); g.cancelAnimationFrame ??= clearTimeout;
  g.document ??= { createElementNS: () => fakeCanvas(), createElement: () => fakeCanvas(), body: { appendChild() {} } };
  g.innerWidth ??= 1280; g.innerHeight ??= 720; g.devicePixelRatio ??= 1; g.addEventListener ??= () => {}; g.removeEventListener ??= () => {};
}

const ENC = new Uint8Array(4097);
for (let i = 0; i <= 4096; i++) { const v = i / 4096; ENC[i] = Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)); }
const enc = (v) => ENC[v <= 0 ? 0 : v >= 1 ? 4096 : (v * 4096 + 0.5) | 0];
function aces(r, g, b, out) {
  const k = 1 / 0.6; r *= k; g *= k; b *= k;
  let x = 0.59719 * r + 0.35458 * g + 0.04823 * b, y = 0.07600 * r + 0.90834 * g + 0.01566 * b, z = 0.02840 * r + 0.13383 * g + 0.83777 * b;
  x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081);
  y = (y * (y + 0.0245786) - 0.000090537) / (y * (0.983729 * y + 0.4329510) + 0.238081);
  z = (z * (z + 0.0245786) - 0.000090537) / (z * (0.983729 * z + 0.4329510) + 0.238081);
  out[0] = 1.60475 * x - 0.53108 * y - 0.07367 * z; out[1] = -0.10208 * x + 1.10813 * y - 0.00605 * z; out[2] = -0.00327 * x - 0.07276 * y + 1.07602 * z;
}

/**
 * @param {object} THREE  three/webgpu namespace
 * @param {{width:number,height:number,toneMapping?:string,exposure?:number,shadows?:boolean}} opts
 */
export async function createDawnRenderer(THREE, opts) {
  await installDawn();
  if (!THREE.WebGPURenderer) THREE = await import('three/webgpu');
  const W = opts.width | 0, H = opts.height | 0;
  const renderer = new THREE.WebGPURenderer({ canvas: fakeCanvas(W, H), antialias: false });
  await renderer.init();
  if (opts.shadows !== false) { renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap; }
  const rt = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType });
  const out8 = new Uint8ClampedArray(W * H * 4), c = new Float64Array(3);
  const stats = { ms: 0, triangles: 0, backend: renderer.backend.constructor.name };
  const half = THREE.DataUtils.fromHalfFloat;
  const state = { toneMapping: opts.toneMapping ?? 'none', exposure: opts.exposure ?? 1 };
  return {
    stats, state, renderer, width: W, height: H,
    async render(scene, camera) {
      const t0 = performance.now();
      renderer.setRenderTarget(rt);
      renderer.render(scene, camera);
      const px = await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H);
      const h16 = new Uint16Array(px.buffer, px.byteOffset, px.byteLength / 2);
      const stride = px.byteLength === W * H * 8 ? W * 4 : Math.ceil((W * 8) / 256) * 128; // rows padded to 256 bytes
      const ex = state.exposure, tm = state.toneMapping === 'aces';
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * stride + x * 4, o = (y * W + x) * 4;
        let r = half(h16[i]) * ex, g = half(h16[i + 1]) * ex, b = half(h16[i + 2]) * ex;
        if (tm) { aces(r, g, b, c); r = c[0]; g = c[1]; b = c[2]; }
        out8[o] = enc(r); out8[o + 1] = enc(g); out8[o + 2] = enc(b); out8[o + 3] = 255;
      }
      stats.ms = performance.now() - t0;
      stats.triangles = renderer.info.render.triangles;
      return out8;
    },
    dispose() { rt.dispose(); renderer.dispose(); },
  };
}

/** Does any material in the scene carry TSL node overrides the CPU backends cannot evaluate? */
export function usesTSL(scene) {
  const keys = ['colorNode', 'positionNode', 'normalNode', 'outputNode', 'fragmentNode', 'vertexNode', 'emissiveNode', 'opacityNode', 'roughnessNode', 'metalnessNode', 'lightsNode', 'envNode', 'aoNode', 'backdropNode', 'mrtNode', 'castShadowNode', 'receivedShadowNode', 'maskNode', 'depthNode'];
  let found = null;
  scene.traverse((o) => {
    for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) if (!found) for (const k of keys) if (m[k]) { found = `${m.type}.${k}`; break; }
  });
  return found;
}
