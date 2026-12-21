// CPU texture sampling for three.js textures: wrap modes, texture transforms, bilinear/trilinear with a lazily
// built mip chain, sRGB decode, half/float data, and environment maps (equirect or cube) prefiltered for IBL.
// Textures must carry pixel data the CPU can read: DataTexture-style `image.data`, or (for cube maps)
// six such images. Browser-decoded <img>/ImageBitmap sources are not readable in Node; see decodePNG in png.mjs.
//
// Memory: 8-bit textures stay 8-bit. An RGBA8 image is sampled in place (no copy); other 8-bit layouts are packed
// once to RGBA8. sRGB is decoded through a 256-entry table at sample time, and mip levels (RGBA8, filtered in
// linear light) are built only when a lookup first needs them. Only half/float/16-bit data becomes Float32 RGBA.
// Environment maps are reduced straight from the source to a 256-wide float equirect; no full-size copy is kept.

const LIN = new Float32Array(256), UN8 = new Float32Array(256);
for (let i = 0; i < 256; i++) { const v = i / 255; LIN[i] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; UN8[i] = v; }
export const SRGB_TO_LINEAR = LIN;
// linear -> sRGB byte, for building sRGB mip levels
const ENC_N = 4096, ENC = new Uint8Array(ENC_N + 1);
for (let i = 0; i <= ENC_N; i++) { const v = i / ENC_N; ENC[i] = Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)); }

const REPEAT = 1000, MIRROR = 1002;
const HALF = 1016;
const ALPHA_FORMAT = 1021, RED_FORMAT = 1028, RED_INT_FORMAT = 1029, RG_FORMAT = 1030, RG_INT_FORMAT = 1031;
const NEAREST = 1003, NEAREST_MIP_NEAREST = 1004, NEAREST_MIP_LINEAR = 1005, LINEAR_MIP_NEAREST = 1007, LINEAR_MIP_LINEAR = 1008;

let HALF_LUT = null; // 65536 half-float bit patterns -> float, built on first use
function halfTable() {
  if (HALF_LUT) return HALF_LUT;
  HALF_LUT = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    HALF_LUT[h] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return HALF_LUT;
}
const srgbToLinear = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
const is8 = (a) => a instanceof Uint8Array || a instanceof Uint8ClampedArray;

/**
 * How a GPU would read the texels of `img`: channel count, where each stored channel goes (RedFormat ->
 * (r, 0, 0, 1), RGFormat -> (r, g, 0, 1), AlphaFormat -> (0, 0, 0, a), RGB(A) as stored, untyped 1/2-channel data
 * as luminance(-alpha)), and a reader `read(texel, out4)` writing linear RGBA. Data type: Float32Array as is,
 * HalfFloatType from Uint16 bits, other integer arrays normalised (UnsignedShortType /65535, bytes /255 with sRGB
 * decode when tagged sRGB).
 */
function layout(img, tex) {
  const w = img.width, h = img.height, src = img.data, n = w * h, fmt = tex.format;
  const red = fmt === RED_FORMAT || fmt === RED_INT_FORMAT, rg = fmt === RG_FORMAT || fmt === RG_INT_FORMAT, alphaOnly = fmt === ALPHA_FORMAT;
  const ch = red || alphaOnly ? 1 : rg ? 2 : Math.max(1, Math.round(src.length / n));
  const grey = !alphaOnly && !red && !rg && ch <= 2;
  const srgb = tex.colorSpace === 'srgb';
  const isFloat = src instanceof Float32Array || src instanceof Float64Array, isHalf = !isFloat && tex.type === HALF;
  const norm = isFloat || isHalf ? 1 : is8(src) ? 255 : src instanceof Uint16Array ? 65535 : src instanceof Uint32Array ? 4294967295
    : src instanceof Int8Array ? 127 : src instanceof Int16Array ? 32767 : src instanceof Int32Array ? 2147483647 : 255;
  const HL = isHalf ? halfTable() : null, byte = is8(src);
  const conv = (raw, colour) => (isFloat ? raw : isHalf ? HL[raw] : colour && srgb ? (byte ? LIN[raw] : srgbToLinear(raw / norm)) : Math.max(-1, raw / norm));
  const read = (i, out) => {
    const b = i * ch;
    if (alphaOnly) { out[0] = out[1] = out[2] = 0; out[3] = conv(src[b], false); return; }
    if (grey) { const l = conv(src[b], true); out[0] = out[1] = out[2] = l; out[3] = ch === 2 ? conv(src[b + 1], false) : 1; return; }
    out[0] = conv(src[b], true); out[1] = ch > 1 ? conv(src[b + 1], true) : 0; out[2] = ch > 2 ? conv(src[b + 2], true) : 0; out[3] = ch > 3 ? conv(src[b + 3], false) : 1;
  };
  return { w, h, n, ch, srgb, byte, grey, alphaOnly, read };
}

/** Level 0: { w, h, data, u8, srgb }. RGBA8 sources are used in place; other 8-bit layouts packed; the rest Float32. */
function baseLevel(img, tex) {
  const w = img.width, h = img.height, src = img.data;
  if (!src || !w || !h) return null;
  const L = layout(img, tex);
  if (L.byte) {
    if (L.ch === 4 && !L.alphaOnly) return { w, h, data: src, u8: true, srgb: L.srgb };
    const d = new Uint8Array(L.n * 4), ch = L.ch;
    for (let i = 0; i < L.n; i++) {
      const b = i * ch, o = i * 4;
      if (L.alphaOnly) { d[o + 3] = src[b]; continue; }
      if (L.grey) { d[o] = d[o + 1] = d[o + 2] = src[b]; d[o + 3] = ch === 2 ? src[b + 1] : 255; continue; }
      d[o] = src[b]; d[o + 1] = ch > 1 ? src[b + 1] : 0; d[o + 2] = ch > 2 ? src[b + 2] : 0; d[o + 3] = 255;
    }
    return { w, h, data: d, u8: true, srgb: L.srgb };
  }
  const out = new Float32Array(L.n * 4), t = new Float32Array(4);
  for (let i = 0; i < L.n; i++) { L.read(i, t); out[i * 4] = t[0]; out[i * 4 + 1] = t[1]; out[i * 4 + 2] = t[2]; out[i * 4 + 3] = t[3]; }
  return { w, h, data: out, u8: false, srgb: false };
}

/** Half-size level of a float RGBA level (box filter). */
function downsample(l) {
  const w = Math.max(1, l.w >> 1), h = Math.max(1, l.h >> 1), d = new Float32Array(w * h * 4), s = l.data;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.min(l.w - 1, x * 2), x1 = Math.min(l.w - 1, x * 2 + 1), y0 = Math.min(l.h - 1, y * 2), y1 = Math.min(l.h - 1, y * 2 + 1);
    for (let c = 0; c < 4; c++) d[(y * w + x) * 4 + c] = 0.25 * (s[(y0 * l.w + x0) * 4 + c] + s[(y0 * l.w + x1) * 4 + c] + s[(y1 * l.w + x0) * 4 + c] + s[(y1 * l.w + x1) * 4 + c]);
  }
  return { w, h, data: d, u8: false, srgb: false };
}
/** Half-size level of an RGBA8 level, averaged in linear light (as GPU mip generation on sRGB formats). */
function downsample8(l) {
  const w = Math.max(1, l.w >> 1), h = Math.max(1, l.h >> 1), d = new Uint8Array(w * h * 4), s = l.data, lut = l.srgb ? LIN : UN8;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.min(l.w - 1, x * 2), x1 = Math.min(l.w - 1, x * 2 + 1), y0 = Math.min(l.h - 1, y * 2), y1 = Math.min(l.h - 1, y * 2 + 1);
    const a = (y0 * l.w + x0) * 4, b = (y0 * l.w + x1) * 4, c = (y1 * l.w + x0) * 4, e = (y1 * l.w + x1) * 4, o = (y * w + x) * 4;
    for (let k = 0; k < 3; k++) {
      const v = 0.25 * (lut[s[a + k]] + lut[s[b + k]] + lut[s[c + k]] + lut[s[e + k]]);
      d[o + k] = l.srgb ? ENC[(v * ENC_N + 0.5) | 0] : (v * 255 + 0.5) | 0;
    }
    d[o + 3] = (s[a + 3] + s[b + 3] + s[c + 3] + s[e + 3] + 2) >> 2;
  }
  return { w, h, data: d, u8: true, srgb: l.srgb };
}

const cache = new WeakMap();

/**
 * A sampler for one texture, or null when the CPU cannot read its pixels.
 * sampler.sample(u, v, lod, out, o) writes linear RGBA. u/v are already transformed by texture.matrix.
 */
export function getSampler(tex) {
  if (!tex) return null;
  const img = tex.image;
  const c = cache.get(tex);
  if (c && c.version === tex.version && c.img === img) return c.sampler;
  const base = img && img.data && img.width ? baseLevel(img, tex) : null;
  const sampler = base ? makeSampler(tex, base) : null;
  cache.set(tex, { version: tex.version, img, sampler });
  return sampler;
}

function wrap(i, n, mode) {
  if (mode === REPEAT) { i %= n; return i < 0 ? i + n : i; }
  if (mode === MIRROR) { const p = 2 * n; i %= p; if (i < 0) i += p; return i >= n ? p - 1 - i : i; }
  return i < 0 ? 0 : i >= n ? n - 1 : i;
}

function makeSampler(tex, base) {
  const ws = tex.wrapS, wt = tex.wrapT, flip = !!tex.flipY;
  const magNearest = tex.magFilter === NEAREST;
  const minNearest = tex.minFilter === NEAREST || tex.minFilter === NEAREST_MIP_NEAREST || tex.minFilter === NEAREST_MIP_LINEAR;
  const mipmapped = tex.generateMipmaps !== false && (tex.minFilter === LINEAR_MIP_LINEAR || tex.minFilter === LINEAR_MIP_NEAREST || tex.minFilter === NEAREST_MIP_LINEAR || tex.minFilter === NEAREST_MIP_NEAREST);
  const maxLod = mipmapped ? Math.floor(Math.log2(Math.max(base.w, base.h))) : 0;
  const trilinear = maxLod > 0 && (tex.minFilter === LINEAR_MIP_LINEAR || tex.minFilter === NEAREST_MIP_LINEAR);
  const levels = [base]; // mips are appended the first time a lookup needs them
  const level = (l) => { while (levels.length <= l) { const p = levels[levels.length - 1]; levels.push(p.u8 ? downsample8(p) : downsample(p)); } return levels[l]; };
  const tmp = new Float32Array(4);
  function fetch(L, u, v, nearest, out, o) {
    const w = L.w, h = L.h, d = L.data;
    // three's convention: v=0 is the first row in memory unless flipY (images uploaded flipped)
    const fy = flip ? 1 - v : v;
    if (nearest) {
      const x = wrap(Math.floor(u * w), w, ws), y = wrap(Math.floor(fy * h), h, wt), i = (y * w + x) * 4;
      if (L.u8) { const lut = L.srgb ? LIN : UN8; out[o] = lut[d[i]]; out[o + 1] = lut[d[i + 1]]; out[o + 2] = lut[d[i + 2]]; out[o + 3] = UN8[d[i + 3]]; }
      else { out[o] = d[i]; out[o + 1] = d[i + 1]; out[o + 2] = d[i + 2]; out[o + 3] = d[i + 3]; }
      return;
    }
    const fx = u * w - 0.5, fyy = fy * h - 0.5, x0 = Math.floor(fx), y0 = Math.floor(fyy), tx = fx - x0, ty = fyy - y0;
    const xa = wrap(x0, w, ws), xb = wrap(x0 + 1, w, ws), ya = wrap(y0, h, wt), yb = wrap(y0 + 1, h, wt);
    const i00 = (ya * w + xa) * 4, i10 = (ya * w + xb) * 4, i01 = (yb * w + xa) * 4, i11 = (yb * w + xb) * 4;
    const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
    if (L.u8) {
      const lut = L.srgb ? LIN : UN8;
      out[o] = lut[d[i00]] * w00 + lut[d[i10]] * w10 + lut[d[i01]] * w01 + lut[d[i11]] * w11;
      out[o + 1] = lut[d[i00 + 1]] * w00 + lut[d[i10 + 1]] * w10 + lut[d[i01 + 1]] * w01 + lut[d[i11 + 1]] * w11;
      out[o + 2] = lut[d[i00 + 2]] * w00 + lut[d[i10 + 2]] * w10 + lut[d[i01 + 2]] * w01 + lut[d[i11 + 2]] * w11;
      out[o + 3] = UN8[d[i00 + 3]] * w00 + UN8[d[i10 + 3]] * w10 + UN8[d[i01 + 3]] * w01 + UN8[d[i11 + 3]] * w11;
      return;
    }
    for (let c = 0; c < 4; c++) out[o + c] = d[i00 + c] * w00 + d[i10 + c] * w10 + d[i01 + c] * w01 + d[i11 + c] * w11;
  }
  return {
    width: base.w, height: base.h,
    get levels() { return levels.length; },
    /** lod = log2(texels per pixel) at level 0 */
    sample(u, v, lod, out, o = 0) {
      if (!(lod > 0) || maxLod === 0) { fetch(base, u, v, lod > 0 ? minNearest : magNearest, out, o); return; }
      if (lod >= maxLod) { fetch(level(maxLod), u, v, minNearest, out, o); return; }
      const l0 = Math.floor(lod), f = lod - l0;
      if (!trilinear || f < 0.02) { fetch(level(f > 0.5 && !trilinear ? l0 + 1 : l0), u, v, minNearest, out, o); return; }
      fetch(level(l0), u, v, minNearest, out, o);
      fetch(level(l0 + 1), u, v, minNearest, tmp, 0);
      for (let c = 0; c < 4; c++) out[o + c] += (tmp[c] - out[o + c]) * f;
    },
  };
}

/** 3x3 uv transform (texture.matrix, column-major) as a flat array, refreshed when matrixAutoUpdate. */
export function uvTransform(tex) {
  if (tex.matrixAutoUpdate !== false) tex.updateMatrix?.();
  return tex.matrix ? tex.matrix.elements : [1, 0, 0, 0, 1, 0, 0, 0, 1];
}

// ---- environment maps -------------------------------------------------------------------------------------
// Reduced to a float equirect of at most 256x128, then: SH9 irradiance for diffuse IBL and a roughness-indexed
// prefiltered stack (equirect mips, each blurred) for specular IBL. three uses PMREM (GGX-filtered cube UV
// atlas); this is a cheaper approximation that matches it closely for smooth-to-mid roughness. Direction
// convention follows three's equirectUV(): u = atan2(z, x)/2π + 0.5, v = asin(y)/π + 0.5.

const ENV_W = 256;
const envCache = new WeakMap();

/** Box-filter an equirect source straight down to at most ENV_W wide (float RGBA), flipping rows when flipY. */
function equirectBase(tex) {
  const img = tex.image; if (!img?.data || !img.width || !img.height) return null;
  const L = layout(img, tex), sw = img.width, sh = img.height;
  const w = Math.min(ENV_W, sw), h = Math.max(1, Math.round(sh * w / sw)), d = new Float32Array(w * h * 4), t = new Float32Array(4);
  // WebGPU flips buffer uploads when flipY (HDRLoader sets it): v = 1 (up) then samples the first stored row
  const flip = !!tex.flipY;
  for (let y = 0; y < h; y++) {
    const y0 = Math.floor(y * sh / h), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sh / h)), oy = flip ? h - 1 - y : y;
    for (let x = 0; x < w; x++) {
      const x0 = Math.floor(x * sw / w), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sw / w));
      let r = 0, g = 0, b = 0;
      for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) { L.read(yy * sw + xx, t); r += t[0]; g += t[1]; b += t[2]; }
      const k = 1 / ((y1 - y0) * (x1 - x0)), o = (oy * w + x) * 4;
      d[o] = r * k; d[o + 1] = g * k; d[o + 2] = b * k; d[o + 3] = 1;
    }
  }
  return { w, h, data: d };
}

function cubeToEquirect(tex) {
  const faces = tex.image; if (!faces || faces.length !== 6 || !faces[0]?.data) return null;
  const F = faces.map((f) => layout(f, tex)), t = new Float32Array(4);
  const W = Math.min(ENV_W, F[0].w * 4), H = W / 2, d = new Float32Array(W * H * 4);
  // 2x2 samples per output texel
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let r = 0, g = 0, b = 0;
    for (let s = 0; s < 4; s++) {
      const phi = ((x + 0.25 + (s & 1) * 0.5) / W - 0.5) * 2 * Math.PI, th = ((y + 0.25 + (s >> 1) * 0.5) / H - 0.5) * Math.PI;
      const dx = Math.cos(th) * Math.cos(phi), dy = Math.sin(th), dz = Math.cos(th) * Math.sin(phi);
      const ax = Math.abs(dx), ay = Math.abs(dy), az = Math.abs(dz);
      let f, u, v;
      // three's CubeTexture faces: px nx py ny pz nz, with the x axis flipped (flipEnvMap = -1)
      const X = -dx;
      if (ax >= ay && ax >= az) { f = X > 0 ? 0 : 1; u = X > 0 ? -dz / ax : dz / ax; v = -dy / ax; }
      else if (ay >= az) { f = dy > 0 ? 2 : 3; u = X / ay; v = dy > 0 ? dz / ay : -dz / ay; }
      else { f = dz > 0 ? 4 : 5; u = dz > 0 ? X / az : -X / az; v = -dy / az; }
      const L = F[f], px = Math.min(L.w - 1, Math.floor((u * 0.5 + 0.5) * L.w)), py = Math.min(L.h - 1, Math.floor((v * 0.5 + 0.5) * L.h));
      L.read(py * L.w + px, t); r += t[0]; g += t[1]; b += t[2];
    }
    const o = (y * W + x) * 4; d[o] = r / 4; d[o + 1] = g / 4; d[o + 2] = b / 4; d[o + 3] = 1;
  }
  return { w: W, h: H, data: d };
}

function blurEquirect(L, radiusTexels) {
  // separable box blur ×2 (≈ gaussian); horizontal radius widened by 1/cos(latitude) so the blur is angular
  const { w, h } = L; let src = L.data, dst = new Float32Array(src.length);
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < h; y++) {
      const lat = ((y + 0.5) / h - 0.5) * Math.PI, rx = Math.min(w / 2, Math.round(radiusTexels / Math.max(0.05, Math.cos(lat))));
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let k = -rx; k <= rx; k++) { const i = (y * w + ((x + k) % w + w) % w) * 4; r += src[i]; g += src[i + 1]; b += src[i + 2]; }
        const o = (y * w + x) * 4, n = 2 * rx + 1; dst[o] = r / n; dst[o + 1] = g / n; dst[o + 2] = b / n; dst[o + 3] = 1;
      }
    }
    [src, dst] = [dst, src];
    const ry = Math.round(radiusTexels);
    for (let x = 0; x < w; x++) for (let y = 0; y < h; y++) {
      let r = 0, g = 0, b = 0, n = 0;
      for (let k = -ry; k <= ry; k++) { const yy = y + k; if (yy < 0 || yy >= h) continue; const i = (yy * w + x) * 4; r += src[i]; g += src[i + 1]; b += src[i + 2]; n++; }
      const o = (y * w + x) * 4; dst[o] = r / n; dst[o + 1] = g / n; dst[o + 2] = b / n; dst[o + 3] = 1;
    }
    [src, dst] = [dst, src];
  }
  return { w, h, data: src };
}

/** Environment (equirect or cube texture) -> { sh: Float64Array(27), irradiance(n, out), radiance(dir, roughness, out) } */
export function getEnvironment(tex) {
  if (!tex) return null;
  const c = envCache.get(tex);
  if (c && c.version === tex.version && c.img === tex.image) return c.env;
  const L = tex.isCubeTexture ? cubeToEquirect(tex) : equirectBase(tex);
  if (!L) { envCache.set(tex, { version: tex.version, img: tex.image, env: null }); return null; }
  // specular stack levels at roughness 0, .2, .4, .6, .8, 1
  const ROUGH = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const stack = [];
  let cur = L;
  for (let i = 0; i < ROUGH.length; i++) {
    const r = ROUGH[i];
    if (i > 0) {
      // GGX lobe half-width ≈ roughness² · 90°; reduce resolution as the lobe widens, then blur the rest
      const target = Math.max(8, Math.min(L.w, Math.round(L.w / Math.max(1, r * r * 8))));
      while (cur.w > target && cur.w > 8) cur = downsample(cur);
      const lobe = Math.max(r * r, 0.02) * Math.PI / 2, texel = 2 * Math.PI / cur.w;
      cur = blurEquirect(cur, Math.max(1, Math.min(cur.w / 4, lobe / texel / 2)));
    }
    stack.push(cur);
  }
  // SH9 irradiance (Ramamoorthi & Hanrahan) from the base level
  const sh = new Float64Array(27), b = new Float64Array(9);
  { const { w, h, data } = L;
    for (let y = 0; y < h; y++) {
      const th = ((y + 0.5) / h - 0.5) * Math.PI, dOmega = (2 * Math.PI / w) * (Math.PI / h) * Math.cos(th);
      for (let x = 0; x < w; x++) {
        const phi = ((x + 0.5) / w - 0.5) * 2 * Math.PI, dx = Math.cos(th) * Math.cos(phi), dy = Math.sin(th), dz = Math.cos(th) * Math.sin(phi);
        b[0] = 0.282095; b[1] = 0.488603 * dy; b[2] = 0.488603 * dz; b[3] = 0.488603 * dx; b[4] = 1.092548 * dx * dy; b[5] = 1.092548 * dy * dz; b[6] = 0.315392 * (3 * dz * dz - 1); b[7] = 1.092548 * dx * dz; b[8] = 0.546274 * (dx * dx - dy * dy);
        const i = (y * w + x) * 4;
        for (let k = 0; k < 9; k++) for (let ch = 0; ch < 3; ch++) sh[k * 3 + ch] += data[i + ch] * b[k] * dOmega;
      }
    }
  }
  const A = [Math.PI, 2 * Math.PI / 3, 2 * Math.PI / 3, 2 * Math.PI / 3, Math.PI / 4, Math.PI / 4, Math.PI / 4, Math.PI / 4, Math.PI / 4];
  for (let k = 0; k < 9; k++) for (let ch = 0; ch < 3; ch++) sh[k * 3 + ch] *= A[k];
  const tmp = new Float32Array(4);
  // bilinear lookup at equirect (u, v); u wraps, v clamps
  const look = (lvl, u, v, out) => {
    const { w, h, data } = lvl;
    const fx = u * w - 0.5, fy = v * h - 0.5, x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    const xa = ((x0 % w) + w) % w, xb = ((x0 + 1) % w + w) % w, ya = Math.max(0, Math.min(h - 1, y0)), yb = Math.max(0, Math.min(h - 1, y0 + 1));
    const i00 = (ya * w + xa) * 4, i10 = (ya * w + xb) * 4, i01 = (yb * w + xa) * 4, i11 = (yb * w + xb) * 4;
    const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
    out[0] = data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11;
    out[1] = data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11;
    out[2] = data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11;
  };
  const env = {
    sh,
    /** irradiance E(n) (already cosine-convolved; uniform radiance L gives π·L) */
    irradiance(nx, ny, nz, out) {
      const b1 = 0.488603 * ny, b2 = 0.488603 * nz, b3 = 0.488603 * nx, b4 = 1.092548 * nx * ny, b5 = 1.092548 * ny * nz, b6 = 0.315392 * (3 * nz * nz - 1), b7 = 1.092548 * nx * nz, b8 = 0.546274 * (nx * nx - ny * ny);
      for (let ch = 0; ch < 3; ch++) {
        const s = sh[ch] * 0.282095 + sh[3 + ch] * b1 + sh[6 + ch] * b2 + sh[9 + ch] * b3 + sh[12 + ch] * b4 + sh[15 + ch] * b5 + sh[18 + ch] * b6 + sh[21 + ch] * b7 + sh[24 + ch] * b8;
        out[ch] = s > 0 ? s : 0;
      }
    },
    /** prefiltered radiance along dir for a GGX roughness */
    radiance(dx, dy, dz, rough, out) {
      const f = Math.max(0, Math.min(1, rough)) * (ROUGH.length - 1), i = Math.floor(f), t = f - i;
      // three's equirectUV, computed once for both stack levels
      const u = Math.atan2(dz, dx) * INV_2PI + 0.5, v = Math.asin(dy < -1 ? -1 : dy > 1 ? 1 : dy) * INV_PI + 0.5;
      look(stack[i], u, v, out);
      if (t > 0.01 && i + 1 < stack.length) { look(stack[i + 1], u, v, tmp); out[0] += (tmp[0] - out[0]) * t; out[1] += (tmp[1] - out[1]) * t; out[2] += (tmp[2] - out[2]) * t; }
    },
  };
  envCache.set(tex, { version: tex.version, img: tex.image, env });
  return env;
}

const INV_PI = 1 / Math.PI, INV_2PI = 1 / (2 * Math.PI);
