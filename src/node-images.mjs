// Image decoding for three.js in Node (no DOM, no <img>, no real ImageBitmap).
//
// installNodeImages(THREE, { sharp?, loadSharp?, blank?, base? }) makes these work headless:
//   - THREE.TextureLoader / ImageLoader .load(url)     (file paths, file: URLs, blob: URLs, http(s) via fetch)
//   - THREE.FileLoader for local paths and blob: URLs   -> GLTFLoader, OBJLoader, HDRLoader, ... on local files
//     (relative paths resolve against `base`: a directory or a list tried in order, default process.cwd())
//   - document.createElement('canvas') / OffscreenCanvas with a real 2D context when @napi-rs/canvas is installed
//     (`loadCanvas` returns the module; Skia, ~35 MB on disk): CanvasTexture labels, signs, procedural textures.
//     Without it, a stub context that draws nothing, so scenes that paint canvases still load.
//   - THREE.ImageBitmapLoader and globalThis.createImageBitmap(blob | ArrayBuffer | {data,width,height})
//     -> GLTFLoader's embedded and external textures
//   - globalThis.__bareThreeLoadTexture(path)          (a helper for scene modules that read files themselves)
// Images are plain { data: Uint8ClampedArray RGBA, width, height } objects. bare-three's CPU backends sample them
// directly; the dawn backend uploads them as data textures (prepareForWebGPU in dawn.mjs).
//
// Decoding is lazy: loaders return a placeholder with the real width/height (read from the file header) and
// data === null. Right before rendering, prepareImages(scene) decodes only the images that visible materials use,
// downscaled to fit `maxSize` (a 640x360 shot never needs a 4k texture): a game map with 127 2k WebP textures
// went from ~1.1 GB of decoded pixels to ~100 MB. Backends that ignore textures (wasm) decode nothing.
// PNG is decoded by bare-three itself; JPEG, WebP and AVIF need `sharp` (pass the module, or `loadSharp`, a function
// that returns it on first need: sizes of PNG/JPEG/WebP come from the header, so sharp only loads to decode).
// Without sharp such images become a 4x4 grey placeholder, with one warning. `blank: true` skips decoding and returns a 4x4 grey image (fast layout/geometry checks).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { decodePNG } from './png.mjs';

const isPNG = (b) => b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47;

const grey = () => ({ data: new Uint8ClampedArray(64).fill(160), width: 4, height: 4 });
let warned = false;

export async function decodeImage(bytes, { sharp = null, loadSharp = null, blank = false, maxSize = 0 } = {}) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (blank) return grey();
  if (isPNG(b) && !(sharp && maxSize)) {
    try { const p = decodePNG(b); return halveToFit({ data: new Uint8ClampedArray(p.data.buffer, p.data.byteOffset, p.data.length), width: p.width, height: p.height }, maxSize); }
    catch { /* 16-bit or interlaced: fall through to sharp */ }
  }
  sharp ??= loadSharp?.() ?? null;
  if (!sharp) {
    if (!warned) { warned = true; console.error('[bare-three] JPEG/WebP/AVIF textures need sharp (npm i sharp); drawing them grey'); }
    return grey();
  }
  let img = sharp(b).ensureAlpha();
  if (maxSize) img = img.resize({ width: maxSize, height: maxSize, fit: 'inside', withoutEnlargement: true });
  const { data, info } = await img.raw().toBuffer({ resolveWithObject: true });
  return { data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length), width: info.width, height: info.height };
}

/** 2x2 box-halve an RGBA8 image until it fits maxSize (0 = no limit). */
function halveToFit(img, maxSize) {
  while (maxSize && Math.max(img.width, img.height) > maxSize && img.width > 1 && img.height > 1) {
    const { data: d, width: w } = img, nw = img.width >> 1, nh = img.height >> 1, out = new Uint8ClampedArray(nw * nh * 4);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      const a = ((2 * y) * w + 2 * x) * 4, c = a + w * 4, o = (y * nw + x) * 4;
      for (let k = 0; k < 4; k++) out[o + k] = (d[a + k] + d[a + 4 + k] + d[c + k] + d[c + 4 + k] + 2) >> 2;
    }
    img = { data: out, width: nw, height: nh };
  }
  return img;
}

/** Width/height from the file header, without decoding (PNG, JPEG, WebP; else sharp's metadata). */
export async function imageSize(b, sharp = null) {
  if (isPNG(b)) return { width: (b[16] << 24 | b[17] << 16 | b[18] << 8 | b[19]) >>> 0, height: (b[20] << 24 | b[21] << 16 | b[22] << 8 | b[23]) >>> 0 };
  if (b[0] === 0xff && b[1] === 0xd8) { // JPEG: the first SOFn marker
    for (let i = 2; i + 9 < b.length;) {
      if (b[i] !== 0xff) { i++; continue; }
      const m = b[i + 1];
      if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7) || m === 0xff) { i += m === 0xff ? 1 : 2; continue; }
      if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return { width: b[i + 7] << 8 | b[i + 8], height: b[i + 5] << 8 | b[i + 6] };
      i += 2 + (b[i + 2] << 8 | b[i + 3]);
    }
  }
  if (b.length > 30 && b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) { // RIFF....WEBP
    const tag = String.fromCharCode(b[12], b[13], b[14], b[15]);
    if (tag === 'VP8 ') return { width: (b[26] | b[27] << 8) & 0x3fff, height: (b[28] | b[29] << 8) & 0x3fff };
    if (tag === 'VP8L') { const v = (b[21] | b[22] << 8 | b[23] << 16 | b[24] << 24) >>> 0; return { width: (v & 0x3fff) + 1, height: ((v >>> 14) & 0x3fff) + 1 }; }
    if (tag === 'VP8X') return { width: (b[24] | b[25] << 8 | b[26] << 16) + 1, height: (b[27] | b[28] << 8 | b[29] << 16) + 1 };
  }
  if (sharp) { const m = await sharp(b).metadata(); return { width: m.width, height: m.height }; }
  return null;
}

const pending = new Set(); // placeholders not decoded yet

/** Forget undecoded placeholders (end of a job in a reused process, so old scenes can be collected). */
export function clearPending() { pending.clear(); }

/** A not-yet-decoded image: real size, data null, decoded by prepareImages(). */
async function lazyImage(bytes, opts, flip = false) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (opts.blank) return Object.assign(await decodeImage(b, opts), { close() {} });
  const size = (await imageSize(b, opts.sharp)) ?? (opts.loadSharp && (await imageSize(b, opts.loadSharp()))) ?? { width: 4, height: 4 };
  const img = { ...size, data: null, close() {} };
  Object.defineProperty(img, '__bareThree', { value: { bytes: b, flip, opts }, enumerable: false, configurable: true });
  pending.add(img);
  return img;
}

/**
 * Decode the placeholder images that the visible scene actually uses, downscaled to fit maxSize (0 = full size).
 * Safe to call on any scene and more than once; a no-op when nothing is pending.
 * @returns {Promise<{decoded:number, skipped:number, ms:number}>}
 */
export async function prepareImages(scene, { maxSize = 1024, concurrency = 4 } = {}) {
  snapshotCanvases(scene);
  if (!pending.size) return { decoded: 0, skipped: 0, ms: 0 };
  const t0 = performance.now();
  const want = new Map(); // image -> textures using it
  const add = (t) => { const img = t?.isTexture ? t.image : null; if (img && pending.has(img)) (want.get(img) ?? want.set(img, []).get(img)).push(t); };
  const material = (m) => { for (const v of Object.values(m)) add(v); for (const u of Object.values(m.uniforms ?? {})) add(u?.value); };
  scene.traverseVisible((o) => { for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) material(m); });
  add(scene.background); add(scene.environment);
  const list = [...want];
  let next = 0;
  const worker = async () => {
    while (next < list.length) {
      const [img, textures] = list[next++];
      const { bytes, flip, opts } = img.__bareThree;
      const d = await decodeImage(bytes, { ...opts, maxSize });
      if (flip) flipRows(d);
      img.data = d.data; img.width = d.width; img.height = d.height;
      delete img.__bareThree; pending.delete(img);
      for (const t of textures) t.needsUpdate = true;
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, list.length) }, worker));
  return { decoded: list.length, skipped: pending.size, ms: Math.round(performance.now() - t0) };
}

function flipRows(img) {
  const { data, width: w, height: h } = img, row = w * 4, tmp = new Uint8ClampedArray(row);
  for (let y = 0; y < h >> 1; y++) {
    const a = y * row, b = (h - 1 - y) * row;
    tmp.set(data.subarray(a, a + row)); data.copyWithin(a, b, b + row); data.set(tmp, b);
  }
  return img;
}

let bases = [];
async function readBytes(url) {
  if (url instanceof URL) url = url.href;
  if (url.startsWith('blob:')) {
    const blob = (await import('node:buffer')).resolveObjectURL(url);
    if (!blob) throw new Error(`bare-three: unknown blob URL ${url}`);
    return new Uint8Array(await blob.arrayBuffer());
  }
  if (/^(https?|data):/.test(url)) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`bare-three: fetch ${url}: ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  }
  if (url.startsWith('file:')) return fs.readFileSync(fileURLToPath(url));
  url = decodeURI(url.split(/[?#]/)[0]);
  if (path.isAbsolute(url) && fs.existsSync(url)) return fs.readFileSync(url);
  // like a browser page: relative (and root-relative) paths resolve against the base directories
  const rel = url.replace(/^\/+/, '');
  for (const b of bases) { const p = path.resolve(b, rel); if (fs.existsSync(p)) return fs.readFileSync(p); }
  return fs.readFileSync(path.resolve(url));
}

export function installNodeImages(THREE, opts = {}) {
  bases = [opts.base ?? process.cwd()].flat().filter(Boolean);
  globalThis.self ??= globalThis; // GLTFLoader: self.URL.createObjectURL for embedded images
  installFileLoader(THREE);
  installCanvas(opts.loadCanvas);
  globalThis.createImageBitmap = async (src, a, b, c, d, options) => {
    options = typeof a === 'object' ? a : options;
    const flip = options?.imageOrientation === 'flipY';
    if (src?.data && src.width) { const img = { data: new Uint8ClampedArray(src.data), width: src.width, height: src.height, close() {} }; return flip ? flipRows(img) : img; }
    return lazyImage(src?.arrayBuffer ? await src.arrayBuffer() : src, opts, flip);
  };
  const finish = (texture, img) => { texture.image = img; texture.needsUpdate = true; return texture; };
  THREE.ImageLoader.prototype.load = function (url, onLoad, onProgress, onError) {
    const full = this.manager.resolveURL((this.path ?? '') + url);
    this.manager.itemStart(full);
    readBytes(full).then((b) => lazyImage(b, opts)).then((img) => { onLoad?.(img); this.manager.itemEnd(full); }, (e) => { onError?.(e); this.manager.itemError(full); this.manager.itemEnd(full); });
    return {};
  };
  THREE.TextureLoader.prototype.load = function (url, onLoad, onProgress, onError) {
    const texture = new THREE.Texture();
    new THREE.ImageLoader(this.manager).setPath(this.path ?? '').load(url, (img) => onLoad?.(finish(texture, img)), onProgress, onError);
    return texture;
  };
  THREE.ImageBitmapLoader.prototype.load = function (url, onLoad, onProgress, onError) {
    const full = this.manager.resolveURL((this.path ?? '') + url);
    this.manager.itemStart(full);
    readBytes(full).then((bytes) => globalThis.createImageBitmap(bytes, this.options)).then(
      (img) => { onLoad?.(img); this.manager.itemEnd(full); },
      (e) => { onError?.(e); this.manager.itemError(full); this.manager.itemEnd(full); });
    return {};
  };
  /** Load an image file as a THREE.Texture shaped like TextureLoader's result (flipY true, decoded lazily). */
  globalThis.__bareThreeLoadTexture = async (file) => finish(new THREE.Texture(), await lazyImage(await readBytes(file), opts));
}

/** THREE.FileLoader on local files and blob: URLs (three's version needs fetch(new Request(url)), which Node
 *  only has for http(s) and data:). Honours responseType arraybuffer | blob | json | text and the manager. */
function installFileLoader(THREE) {
  const FL = THREE.FileLoader?.prototype;
  if (!FL || FL.__bareThree) return;
  const orig = FL.load;
  Object.defineProperty(FL, '__bareThree', { value: true });
  FL.load = function (url, onLoad, onProgress, onError) {
    if (url === undefined) url = '';
    if (this.path !== undefined) url = this.path + url;
    url = this.manager.resolveURL(url);
    if (/^(https?|data):/.test(url)) return orig.call(this, url, onLoad, onProgress, onError);
    this.manager.itemStart(url);
    readBytes(url).then((b) => {
      const buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
      const type = this.responseType;
      const res = type === 'arraybuffer' ? buf : type === 'blob' ? new Blob([buf], { type: this.mimeType ?? '' })
        : type === 'json' ? JSON.parse(new TextDecoder().decode(b)) : new TextDecoder().decode(b);
      onLoad?.(res); this.manager.itemEnd(url);
    }, (e) => { onError ? onError(e) : console.error(e); this.manager.itemError(url); this.manager.itemEnd(url); });
  };
}

// ---------------------------------------------------------------- canvas 2D
let canvasModule;
const stub2d = () => new Proxy({ canvas: null, createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
  getImageData: (x, y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }), measureText: (t) => ({ width: String(t).length * 6 }),
  createLinearGradient: () => ({ addColorStop() {} }), createRadialGradient: () => ({ addColorStop() {} }), createPattern: () => ({}) },
{ get: (o, k) => (k in o ? o[k] : () => {}), set: () => true });
// napi's drawImage/createPattern only take its own Image/Canvas. Scenes also draw what our loaders return (lazy
// placeholders, {data,width,height} images, stub canvases): convert those once, cached per source.
const nativeOf = new WeakMap();
let warnedDraw = false;
function toNative(src) {
  const m = canvasModule;
  if (!src || typeof src !== 'object' || src instanceof m.Image || src.__bareThreeCanvas === true || (m.Canvas && src instanceof m.Canvas)) return src;
  if (src.__bareThreeCanvas === 'stub') return null;
  let n = nativeOf.get(src);
  if (n !== undefined) return n;
  n = null;
  const lazy = src.__bareThree;
  if (lazy) { // undecoded placeholder: decode synchronously from the file bytes, full size (its width/height)
    const img = new m.Image(); img.src = Buffer.from(lazy.bytes.buffer, lazy.bytes.byteOffset, lazy.bytes.byteLength);
    if (img.width) {
      if (!lazy.flip) n = img;
      else { n = m.createCanvas(img.width, img.height); const x = n.getContext('2d'); x.translate(0, img.height); x.scale(1, -1); x.drawImage(img, 0, 0); }
    }
  } else if (src.data && src.width && src.height && src.data.length === src.width * src.height * 4 && src.data.BYTES_PER_ELEMENT === 1) {
    n = m.createCanvas(src.width, src.height);
    const d = src.data instanceof Uint8ClampedArray ? src.data : new Uint8ClampedArray(src.data.buffer, src.data.byteOffset, src.data.length);
    n.getContext('2d').putImageData(new m.ImageData(d, src.width, src.height), 0, 0);
  }
  if (!n && !warnedDraw) { warnedDraw = true; console.warn('[bare-three] canvas drawImage: unsupported image source, skipped'); }
  nativeOf.set(src, n);
  return n;
}
function patch2d(ctx) {
  Object.defineProperty(ctx, '__bareThree', { value: true });
  const draw = ctx.drawImage.bind(ctx), pattern = ctx.createPattern?.bind(ctx);
  ctx.drawImage = (src, ...a) => { const n = toNative(src); if (n) draw(n, ...a); };
  if (pattern) ctx.createPattern = (src, rep) => { const n = toNative(src); return n ? pattern(n, rep) : null; };
}
function makeCanvas(w = 300, h = 150) {
  const m = canvasModule;
  if (m?.createCanvas) {
    const c = m.createCanvas(w, h);
    c.style ??= {}; c.addEventListener ??= () => {}; c.removeEventListener ??= () => {};
    const getContext = c.getContext.bind(c);
    c.getContext = (type, o) => { const ctx = getContext(type, o); if (type === '2d' && ctx && !ctx.__bareThree) patch2d(ctx); return ctx; };
    Object.defineProperty(c, '__bareThreeCanvas', { value: true });
    return c;
  }
  const c = { width: w, height: h, style: {}, addEventListener() {}, removeEventListener() {}, getContext: (t) => (t === '2d' ? stub2d() : null) };
  Object.defineProperty(c, '__bareThreeCanvas', { value: 'stub' });
  return c;
}
/** document.createElement('canvas') and OffscreenCanvas backed by @napi-rs/canvas (loaded on the first canvas). */
let canvasLoader = null, triedLoader = null;
function createCanvas(w, h) {
  if (!canvasModule && canvasLoader && triedLoader !== canvasLoader) { triedLoader = canvasLoader; canvasModule = canvasLoader() || null; }
  return makeCanvas(w, h);
}
function installCanvas(loadCanvas) {
  const g = globalThis;
  if (loadCanvas) canvasLoader = loadCanvas; // a later call without one (e.g. from a scene) keeps the job's loader
  const create = createCanvas;
  if (!g.document || g.document.__bareThree) {
    const node = () => ({ style: {}, setAttribute() {}, appendChild() {}, removeChild() {}, addEventListener() {}, removeEventListener() {} });
    const el = (tag) => (String(tag).toLowerCase() === 'canvas' ? create() : node());
    g.document = { __bareThree: true, createElement: el, createElementNS: (ns, tag) => el(tag), body: node(), head: node(), documentElement: node(),
      getElementById: () => null, querySelector: () => null, querySelectorAll: () => [], addEventListener() {}, removeEventListener() {} };
  }
  if (!g.OffscreenCanvas || g.OffscreenCanvas.__bareThree) { g.OffscreenCanvas = class { constructor(w, h) { return create(w, h); } }; g.OffscreenCanvas.__bareThree = true; }
}
/** CanvasTextures in the scene -> { data, width, height } snapshots every backend can upload or sample. */
function snapshotCanvases(scene) {
  const seen = new Set();
  const tex = (t) => {
    const c = t?.isTexture ? t.image : null;
    if (!c || seen.has(t) || !c.__bareThreeCanvas) return; seen.add(t);
    const w = c.width | 0, h = c.height | 0;
    const d = c.__bareThreeCanvas === 'stub' ? new Uint8ClampedArray(w * h * 4) : c.getContext('2d').getImageData(0, 0, w, h).data;
    t.image = { data: new Uint8ClampedArray(d.buffer, d.byteOffset, d.length), width: w, height: h };
    t.needsUpdate = true;
  };
  scene.traverseVisible((o) => { for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) for (const v of Object.values(m)) tex(v); });
  tex(scene.background); tex(scene.environment);
}
