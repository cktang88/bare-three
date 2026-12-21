// dawn backend: three's real WebGPURenderer running on Dawn (npm `webgpu`) inside Node, with a CPU Vulkan
// driver (SwiftShader from a Playwright/Chromium install, or Mesa lavapipe via VK_ICD_FILENAMES) when no GPU
// exists. Exact three.js output, TSL included; the price is ~200-350 MB and shader-compile time on first frame.
// Optional peer dependency: `npm i webgpu`.
import fs from 'node:fs';
import path from 'node:path';
import { threeURLs } from './resolve.mjs';
import { loadDynamicLighting, countBatchable, fitCapacity } from './dynlights.mjs';

let installed = false;
/** Point the Vulkan loader at a CPU driver when none is configured. Must run on the MAIN thread: a worker's
 * process.env is a private copy that native code (the Vulkan loader) never sees. */
export function pickIcd() {
  if (process.env.VK_ICD_FILENAMES && fs.existsSync(process.env.VK_ICD_FILENAMES)) return;
  if (process.env.BARE_THREE_VK === 'native') return; // let the Vulkan loader find a real GPU driver
  // Prefer Mesa lavapipe (apt install mesa-vulkan-drivers): ~1.8x faster wall and ~2.6x less CPU than SwiftShader
  // on our benches. Fall back to the SwiftShader ICD that ships with Chromium/Playwright.
  // a newer lavapipe fetched by bin/get-mesa into the user cache wins over the system one
  const cache = path.join(process.env.XDG_CACHE_HOME || path.join(process.env.HOME || '/tmp', '.cache'), 'bare-three');
  const mine = fs.existsSync(cache) ? fs.readdirSync(cache).filter((d) => /^mesa-[\d.]+$/.test(d) && fs.existsSync(path.join(cache, d, 'icd.json'))) : [];
  if (mine.length) {
    mine.sort((a, b) => a.slice(5).localeCompare(b.slice(5), undefined, { numeric: true }));
    process.env.VK_ICD_FILENAMES = path.join(cache, mine.at(-1), 'icd.json'); process.env.LP_NUM_THREADS ??= '2'; return;
  }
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
  Object.defineProperty(g, 'navigator', { value: { gpu: create((process.env.BARE_THREE_DAWN_FLAGS ?? '').split(' ').filter(Boolean)), userAgent: 'node', hardwareConcurrency: 4 }, configurable: true });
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
let shared = null; // { THREE, renderer } kept across jobs by a warm process (opts.keep)
export const keptRenderer = () => shared?.renderer ?? null;

export async function createDawnRenderer(THREE, opts) {
  await installDawn();
  if (!THREE.WebGPURenderer) { THREE = await import('three/webgpu'); threeURLs.set(THREE, import.meta.resolve('three/webgpu')); }
  const W = opts.width | 0, H = opts.height | 0;
  // A kept renderer keeps three's program and pipeline caches (keyed by shader code and render state) and Dawn's
  // own per-device caches, so a later job with the same materials skips WGSL -> SPIR-V -> LLVM compilation.
  let renderer = opts.keep && shared?.THREE === THREE ? shared.renderer : null;
  if (!renderer) {
    if (shared) { const s = shared; shared = null; destroy(s.renderer); }
    renderer = new THREE.WebGPURenderer({ canvas: fakeCanvas(W, H), antialias: false });
    await renderer.init();
    // r187+ starts its internal frame loop on the first render() and r188 lets us drive it (frameAutoUpdate);
    // r186 starts it in init(), where (through the rAF polyfill) it resets renderer.info every tick: stop it.
    if ('frameAutoUpdate' in renderer) renderer.frameAutoUpdate = false; else renderer._animation?.stop?.();
    if (opts.keep) shared = { THREE, renderer };
  }
  renderer.shadowMap.enabled = opts.shadows !== false; renderer.shadowMap.type = THREE.PCFShadowMap;
  const rt = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType });
  const seen = new Set(); // scenes rendered by this job, whose textures a kept renderer releases at dispose
  const out8 = new Uint8ClampedArray(W * H * 4), c = new Float64Array(3);
  const stats = { ms: 0, triangles: 0, backend: renderer.backend.constructor.name };
  const state = { toneMapping: opts.toneMapping ?? 'none', exposure: opts.exposure ?? 1 };
  return {
    stats, state, renderer, width: W, height: H,
    async render(scene, camera) {
      const t0 = performance.now();
      renderer.updateFrame?.();
      prepareForWebGPU(scene, THREE);
      if (opts.keep) seen.add(scene);
      // three's WebGPU backend compiles every visible light into every lit material's shader: a level with ~100
      // point lights makes each pipeline ~4x bigger and slower to compile. A point/spot light whose range sphere
      // misses the view frustum lights no visible pixel, so hide it for this render (same image). Only when the
      // scene has more than BARE_THREE_CULL_LIGHTS (16) ranged point/spot lights.
      // Above the same count, switch to three's DynamicLighting (lights in uniform arrays, one shader for any light
      // set; see dynlights.mjs), with our fix for its dropped environment light. BARE_THREE_DYN_LIGHTS=0|1 forces it.
      const counts = countBatchable(scene);
      const dyn = DYN_MODE === '1' || (DYN_MODE !== '0' && counts.total > CULL_MIN_LIGHTS) ? await dynLighting(renderer, THREE) : null;
      if (dyn) fitCapacity(dyn, scene, counts);
      renderer.lighting = dyn ?? classicLighting(renderer);
      stats.lighting = dyn ? 'dynamic' : 'default';
      const hidden = opts.cullLights === false ? [] : cullLights(scene, camera, THREE);
      stats.lightsCulled = hidden.length;
      renderer.setRenderTarget(rt);
      try { renderer.render(scene, camera); } finally { for (const o of hidden) o.visible = true; }
      stats.triangles = renderer.info.render.triangles;
      freeUploaded(renderer);
      const px = await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H);
      const h16 = new Uint16Array(px.buffer, px.byteOffset, px.byteLength / 2);
      const stride = px.byteLength === W * H * 8 ? W * 4 : Math.ceil((W * 8) / 256) * 128; // r186 keeps the 256-byte row padding; r188 returns tight rows
      const ex = state.exposure, tm = state.toneMapping === 'aces';
      if (!tm && ex === 1) {
        // the common case: half float -> sRGB byte in one table lookup per channel
        const L = halfToSRGB8();
        for (let y = 0; y < H; y++) for (let x = 0, i = y * stride, o = y * W * 4; x < W; x++, i += 4, o += 4) {
          out8[o] = L[h16[i]]; out8[o + 1] = L[h16[i + 1]]; out8[o + 2] = L[h16[i + 2]]; out8[o + 3] = 255;
        }
      } else {
        const F = halfToFloat();
        for (let y = 0; y < H; y++) for (let x = 0, i = y * stride, o = y * W * 4; x < W; x++, i += 4, o += 4) {
          let r = F[h16[i]] * ex, g = F[h16[i + 1]] * ex, b = F[h16[i + 2]] * ex;
          if (tm) { aces(r, g, b, c); r = c[0]; g = c[1]; b = c[2]; }
          out8[o] = enc(r); out8[o + 1] = enc(g); out8[o + 2] = enc(b); out8[o + 3] = 255;
        }
      }
      stats.ms = performance.now() - t0;
      return out8;
    },
    dispose() {
      rt.dispose(); renderer.setRenderTarget(null);
      if (shared?.renderer !== renderer) return destroy(renderer);
      // kept: free this job's GPU textures now (geometry buffers go with GC; pipelines stay cached on purpose)
      for (const sc of seen) {
        const done = new Set(), tex = (t) => { if (t?.isTexture && !done.has(t)) { done.add(t); t.dispose(); } };
        tex(sc.background); tex(sc.environment);
        sc.traverse((o) => { for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) for (const v of Object.values(m)) tex(v); });
      }
      seen.clear(); cpuDecoded.clear();
    },
  };
}

function destroy(renderer) { const dev = renderer.backend?.device; renderer.dispose(); dev?.destroy?.(); }

const DYN_MODE = process.env.BARE_THREE_DYN_LIGHTS ?? 'auto';
const lightings = new WeakMap(); // renderer -> { classic, dyn }
const classicLighting = (r) => { const l = lightings.get(r) ?? lightings.set(r, {}).get(r); return (l.classic ??= r.lighting); };
async function dynLighting(r, THREE) {
  classicLighting(r);
  const l = lightings.get(r);
  if (l.dyn === undefined) { const C = await loadDynamicLighting(THREE, threeURLs.get(THREE)); l.dyn = C ? new C() : null; }
  return l.dyn;
}

let CL = null;
const CULL_MIN_LIGHTS = +(process.env.BARE_THREE_CULL_LIGHTS ?? 16);
/** Point/spot lights with a finite range (distance > 0) whose range sphere is outside the camera frustum. */
function cullLights(scene, camera, THREE) {
  CL ??= { f: new THREE.Frustum(), m: new THREE.Matrix4(), s: new THREE.Sphere(), v: new THREE.Vector3() };
  scene.updateMatrixWorld(); if (!camera.parent) camera.updateMatrixWorld();
  CL.m.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  CL.f.setFromProjectionMatrix(CL.m, camera.coordinateSystem, camera.reversedDepth);
  const lights = [];
  scene.traverseVisible((o) => { if ((o.isPointLight || o.isSpotLight) && o.distance > 0) lights.push(o); });
  // only worth it with many lights: culling changes the light set (and so the shaders) from view to view, which
  // would defeat scenes that keep a small fixed set of lights on purpose (light pools, as games do)
  if (lights.length <= CULL_MIN_LIGHTS) return [];
  const out = lights.filter((o) => !CL.f.intersectsSphere(CL.s.set(o.getWorldPosition(CL.v), o.distance)));
  for (const o of out) o.visible = false;
  return out;
}

const prepared = new WeakSet();
const widened = new WeakSet();
/**
 * Float16BufferAttribute (half-float vertex data, e.g. compacted glTF colours/positions) -> Float32BufferAttribute.
 * three <= r186 stores the raw half bits in a Uint16Array: its WebGPU backend asks for the invalid vertex format
 * "float16x3", and the CPU backends would read the bits as numbers. r187+ stores the values in a Float16Array
 * (or, where the runtime lacks one, e.g. Node 22, a Float32Array), which the CPU backends' Float32 fast paths
 * cannot take either. Once per geometry; call before every render (new geometry may appear between frames).
 */
export function widenHalfFloats(scene, THREE) {
  const widen = (a) => {
    let f = a.array;
    if (f instanceof Uint16Array) { const fromHalf = halfToFloat(); f = new Float32Array(f.length); for (let i = 0; i < f.length; i++) f[i] = fromHalf[a.array[i]]; }
    else if (!(f instanceof Float32Array)) f = Float32Array.from(f);
    return new THREE.BufferAttribute(f, a.itemSize, a.normalized);
  };
  scene.traverse((o) => {
    const g = o.geometry;
    if (!g?.attributes || widened.has(g)) return;
    widened.add(g);
    for (const [name, a] of Object.entries(g.attributes)) if (a.isFloat16BufferAttribute) g.setAttribute(name, widen(a));
    for (const list of Object.values(g.morphAttributes ?? {})) list.forEach((a, i) => { if (a.isFloat16BufferAttribute) list[i] = widen(a); });
  });
}
const cpuDecoded = new Set(); // data textures we created from CPU-decoded images, freed once uploaded
/**
 * Make WebGL-era scenes digestible for WebGPURenderer on Dawn, once per geometry/texture:
 *  - Float16BufferAttribute (half-float vertices, e.g. compacted positions): three r186's WebGPU backend widens
 *    every non-normalized Uint16Array to Uint32Array, half floats included, and then asks for the invalid vertex
 *    format "float16x3". Decode them to Float32BufferAttribute instead.
 *  - CPU-decoded images ({ data, width, height }, see node-images.mjs) on plain Textures: upload as data textures.
 */
function prepareForWebGPU(scene, THREE) {
  const texture = (t) => {
    if (!t?.isTexture || prepared.has(t)) return; prepared.add(t);
    const img = t.image;
    if (img?.data && !t.isDataTexture && !t.isCubeTexture && !t.isCompressedTexture) {
      t.isDataTexture = true; t.needsUpdate = true; cpuDecoded.add(t);
      // three r186 flips data textures on the GPU, two render passes per mip level: flip the rows here instead
      if (t.flipY) {
        const done = flipped.get(img);
        if (done === undefined) { flipRows(img); flipped.set(img, true); }
        else if (!done) t.image = { ...img, data: flipRows({ ...img, data: img.data.slice() }).data };
        t.flipY = false;
      } else if (flipped.get(img)) t.image = { ...img, data: flipRows({ ...img, data: img.data.slice() }).data };
      else flipped.set(img, false);
      // three would build the mip chain on the GPU: one render pass per level, ~10 per texture, which costs
      // seconds on lavapipe for a textured game level. A CPU box filter is ~1 ms per 512^2 texture.
      const mipFilter = t.minFilter === THREE.LinearMipmapLinearFilter || t.minFilter === THREE.LinearMipmapNearestFilter || t.minFilter === THREE.NearestMipmapLinearFilter || t.minFilter === THREE.NearestMipmapNearestFilter;
      if (!mipFilter) t.generateMipmaps = false;
      else if (t.generateMipmaps && !t.mipmaps?.length && t.image.data.length === img.width * img.height * 4 && img.data.BYTES_PER_ELEMENT === 1) {
        t.mipmaps = mipChain(t.image, t.colorSpace === THREE.SRGBColorSpace); t.generateMipmaps = false;
      }
    }
  };
  widenHalfFloats(scene, THREE);
  scene.traverse((o) => {
    for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) for (const v of Object.values(m)) texture(v);
  });
  texture(scene.background); texture(scene.environment);
}

/** Drop the CPU copy of decoded images once three has uploaded them (lavapipe keeps its own copy in host memory). */
function freeUploaded(renderer) {
  const textures = renderer._textures;
  if (!textures?.has) return;
  for (const t of cpuDecoded) {
    if (!textures.has(t)) continue;
    const d = textures.get(t);
    if (d?.initialized && d.version === t.version && t.image?.data) { t.image.data = null; for (const m of t.mipmaps ?? []) m.data = null; cpuDecoded.delete(t); }
  }
}

const flipped = new WeakMap(); // decoded image -> rows already flipped for a flipY texture?
function flipRows(img) {
  const { data, width: w, height: h } = img, row = (data.length / h) | 0, tmp = new data.constructor(row);
  for (let y = 0, z = h - 1; y < z; y++, z--) {
    const a = y * row, b = z * row;
    tmp.set(data.subarray(a, a + row)); data.copyWithin(a, b, b + row); data.set(tmp, b);
  }
  return img;
}

/** Full mip chain of an RGBA8 image (level 0 is the image itself), 2x2 box filter, in linear light for sRGB. */
function mipChain(img, srgb) {
  const dec = srgb ? srgbToLinear() : null;
  const levels = [img];
  let { width: w, height: h, data: src } = img;
  while (w > 1 || h > 1) {
    const nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1), out = new Uint8Array(nw * nh * 4);
    for (let y = 0; y < nh; y++) {
      const y0 = Math.min(h - 1, y * 2) * w, y1 = Math.min(h - 1, y * 2 + 1) * w;
      for (let x = 0; x < nw; x++) {
        const x0 = Math.min(w - 1, x * 2), x1 = Math.min(w - 1, x * 2 + 1);
        const a = (y0 + x0) * 4, b = (y0 + x1) * 4, c = (y1 + x0) * 4, d = (y1 + x1) * 4, o = (y * nw + x) * 4;
        if (dec) for (let k = 0; k < 3; k++) out[o + k] = enc((dec[src[a + k]] + dec[src[b + k]] + dec[src[c + k]] + dec[src[d + k]]) * 0.25);
        else for (let k = 0; k < 3; k++) out[o + k] = (src[a + k] + src[b + k] + src[c + k] + src[d + k] + 2) >> 2;
        out[o + 3] = (src[a + 3] + src[b + 3] + src[c + 3] + src[d + 3] + 2) >> 2;
      }
    }
    levels.push({ data: out, width: nw, height: nh });
    src = out; w = nw; h = nh;
  }
  return levels;
}
let SL = null;
function srgbToLinear() {
  if (SL) return SL;
  SL = new Float32Array(256);
  for (let i = 0; i < 256; i++) { const v = i / 255; SL[i] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }
  return SL;
}

let HF = null, HS = null;
/** IEEE half -> float for all 65536 bit patterns (256 KB, built once). */
function halfToFloat() {
  if (HF) return HF;
  HF = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    HF[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return HF;
}
/** half -> clamped sRGB byte (64 KB, built once). */
function halfToSRGB8() {
  if (HS) return HS;
  const F = halfToFloat(); HS = new Uint8Array(65536);
  for (let h = 0; h < 65536; h++) HS[h] = enc(F[h] || 0);
  return HS;
}

/** Does the scene use TSL nodes the CPU backends cannot evaluate (material node slots, or scene-level nodes)? */
export function usesTSL(scene) {
  const keys = ['colorNode', 'positionNode', 'normalNode', 'outputNode', 'fragmentNode', 'vertexNode', 'emissiveNode', 'opacityNode', 'roughnessNode', 'metalnessNode', 'lightsNode', 'envNode', 'aoNode', 'backdropNode', 'mrtNode', 'castShadowNode', 'receivedShadowNode', 'maskNode', 'depthNode'];
  for (const k of ['backgroundNode', 'environmentNode', 'fogNode']) if (scene[k]) return `Scene.${k}`;
  let found = null;
  scene.traverse((o) => {
    for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) if (!found) for (const k of keys) if (m[k]) { found = `${m.type}.${k}`; break; }
  });
  return found;
}
