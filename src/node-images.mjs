// Image decoding for three.js in Node (no DOM, no <img>, no real ImageBitmap).
//
// installNodeImages(THREE, { sharp?, blank? }) makes these work headless:
//   - THREE.TextureLoader / ImageLoader .load(url)     (file paths, file: URLs, http(s) via fetch)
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
// PNG is decoded by bare-three itself; JPEG, WebP and AVIF need `sharp` (pass the module: it is the caller's
// dependency). `blank: true` skips decoding and returns a 4x4 grey image (fast layout/geometry checks).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { decodePNG } from './png.mjs';

const isPNG = (b) => b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47;

export async function decodeImage(bytes, { sharp = null, blank = false, maxSize = 0 } = {}) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (blank) return { data: new Uint8ClampedArray(64).fill(160), width: 4, height: 4 };
  if (isPNG(b) && !(sharp && maxSize)) {
    try { const p = decodePNG(b); return { data: new Uint8ClampedArray(p.data.buffer, p.data.byteOffset, p.data.length), width: p.width, height: p.height }; }
    catch { /* 16-bit or interlaced: fall through to sharp */ }
  }
  if (!sharp) throw new Error('bare-three: decoding JPEG/WebP/AVIF needs sharp (installNodeImages(THREE, { sharp }))');
  let img = sharp(b).ensureAlpha();
  if (maxSize) img = img.resize({ width: maxSize, height: maxSize, fit: 'inside', withoutEnlargement: true });
  const { data, info } = await img.raw().toBuffer({ resolveWithObject: true });
  return { data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length), width: info.width, height: info.height };
}

/** Width/height from the file header, without decoding. */
async function imageSize(b, sharp) {
  if (isPNG(b)) return { width: (b[16] << 24 | b[17] << 16 | b[18] << 8 | b[19]) >>> 0, height: (b[20] << 24 | b[21] << 16 | b[22] << 8 | b[23]) >>> 0 };
  if (sharp) { const m = await sharp(b).metadata(); return { width: m.width, height: m.height }; }
  return { width: 1, height: 1 };
}

const pending = new Set(); // placeholders not decoded yet

/** Forget undecoded placeholders (end of a job in a reused process, so old scenes can be collected). */
export function clearPending() { pending.clear(); }

/** A not-yet-decoded image: real size, data null, decoded by prepareImages(). */
async function lazyImage(bytes, opts, flip = false) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (opts.blank) return Object.assign(await decodeImage(b, opts), { close() {} });
  const img = { ...(await imageSize(b, opts.sharp)), data: null, close() {} };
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

async function readBytes(url) {
  if (url instanceof URL) url = url.href;
  if (/^(https?|blob|data):/.test(url)) return new Uint8Array(await (await fetch(url)).arrayBuffer());
  const p = url.startsWith('file:') ? fileURLToPath(url) : path.resolve(url);
  return fs.readFileSync(p);
}

export function installNodeImages(THREE, opts = {}) {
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
