// CPU texture sampling for three.js textures: wrap modes, texture transforms, bilinear/trilinear with a lazily
// built mip chain, sRGB decode, half/float data, and environment maps (equirect or cube) prefiltered for IBL.
// Textures must carry pixel data the CPU can read: DataTexture-style `image.data`, or (for cube maps)
// six such images. Browser-decoded <img>/ImageBitmap sources are not readable in Node; see decodePNG in png.mjs.

const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) { const v = i / 255; LIN[i] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }
export const SRGB_TO_LINEAR = LIN;

const REPEAT = 1000, CLAMP = 1001, MIRROR = 1002;
const HALF = 1016, FLOAT = 1015, UNSIGNED_BYTE = 1009;
const NEAREST = 1003, NEAREST_MIP_NEAREST = 1004, NEAREST_MIP_LINEAR = 1005, LINEAR = 1006, LINEAR_MIP_NEAREST = 1007, LINEAR_MIP_LINEAR = 1008;

function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

/** Decode any readable image into linear Float32 RGBA. */
function toLinearRGBA(img, tex) {
  const w = img.width, h = img.height, src = img.data, n = w * h;
  if (!src || !w || !h) return null;
  const ch = Math.round(src.length / n);
  const out = new Float32Array(n * 4);
  const srgb = tex.colorSpace === 'srgb';
  const isHalf = tex.type === HALF || src instanceof Uint16Array;
  const isFloat = src instanceof Float32Array;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 4; c++) {
      let v;
      if (c >= ch) v = c === 3 ? 1 : (ch === 1 ? out[i * 4] : 0); // grey -> rgb, missing alpha -> 1
      else {
        const raw = src[i * ch + c];
        v = isFloat ? raw : isHalf ? halfToFloat(raw) : (srgb && c < 3 ? LIN[raw] : raw / 255);
      }
      out[i * 4 + c] = v;
    }
    if (ch === 2) { out[i * 4 + 3] = out[i * 4 + 1]; out[i * 4 + 1] = out[i * 4 + 2] = out[i * 4]; } // luminance-alpha
  }
  return { w, h, data: out };
}

function downsample(l) {
  const w = Math.max(1, l.w >> 1), h = Math.max(1, l.h >> 1), d = new Float32Array(w * h * 4), s = l.data;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.min(l.w - 1, x * 2), x1 = Math.min(l.w - 1, x * 2 + 1), y0 = Math.min(l.h - 1, y * 2), y1 = Math.min(l.h - 1, y * 2 + 1);
    for (let c = 0; c < 4; c++) d[(y * w + x) * 4 + c] = 0.25 * (s[(y0 * l.w + x0) * 4 + c] + s[(y0 * l.w + x1) * 4 + c] + s[(y1 * l.w + x0) * 4 + c] + s[(y1 * l.w + x1) * 4 + c]);
  }
  return { w, h, data: d };
}

const cache = new WeakMap();

/**
 * A sampler for one texture, or null when the CPU cannot read its pixels.
 * sampler.sample(u, v, lod, out, o) writes linear RGBA. u/v are already transformed by texture.matrix.
 */
export function getSampler(tex) {
  if (!tex) return null;
  const img = tex.image;
  let c = cache.get(tex);
  if (c && c.version === tex.version) return c.sampler;
  if (!img || !img.data || !img.width) { cache.set(tex, { version: tex.version, sampler: null }); return null; }
  const base = toLinearRGBA(img, tex);
  const mipmapped = tex.generateMipmaps !== false && (tex.minFilter === LINEAR_MIP_LINEAR || tex.minFilter === LINEAR_MIP_NEAREST || tex.minFilter === NEAREST_MIP_LINEAR || tex.minFilter === NEAREST_MIP_NEAREST);
  const levels = [base];
  if (mipmapped) while (levels[levels.length - 1].w > 1 || levels[levels.length - 1].h > 1) levels.push(downsample(levels[levels.length - 1]));
  const sampler = makeSampler(tex, levels);
  cache.set(tex, { version: tex.version, sampler });
  return sampler;
}

function wrap(i, n, mode) {
  if (mode === REPEAT) { i %= n; return i < 0 ? i + n : i; }
  if (mode === MIRROR) { const p = 2 * n; i %= p; if (i < 0) i += p; return i >= n ? p - 1 - i : i; }
  return i < 0 ? 0 : i >= n ? n - 1 : i;
}

function makeSampler(tex, levels) {
  const ws = tex.wrapS, wt = tex.wrapT, flip = !!tex.flipY;
  const magNearest = tex.magFilter === NEAREST;
  const minNearest = tex.minFilter === NEAREST || tex.minFilter === NEAREST_MIP_NEAREST || tex.minFilter === NEAREST_MIP_LINEAR;
  const trilinear = levels.length > 1 && (tex.minFilter === LINEAR_MIP_LINEAR || tex.minFilter === NEAREST_MIP_LINEAR);
  const maxLod = levels.length - 1;
  const tmp = new Float32Array(4);
  function fetchBilinear(L, u, v, nearest, out, o) {
    const w = L.w, h = L.h, d = L.data;
    // three's convention: v=0 is the first row in memory unless flipY (images uploaded flipped)
    const fy = flip ? 1 - v : v;
    if (nearest) {
      const x = wrap(Math.floor(u * w), w, ws), y = wrap(Math.floor(fy * h), h, wt), i = (y * w + x) * 4;
      out[o] = d[i]; out[o + 1] = d[i + 1]; out[o + 2] = d[i + 2]; out[o + 3] = d[i + 3]; return;
    }
    const fx = u * w - 0.5, fyy = fy * h - 0.5, x0 = Math.floor(fx), y0 = Math.floor(fyy), tx = fx - x0, ty = fyy - y0;
    const xa = wrap(x0, w, ws), xb = wrap(x0 + 1, w, ws), ya = wrap(y0, h, wt), yb = wrap(y0 + 1, h, wt);
    const i00 = (ya * w + xa) * 4, i10 = (ya * w + xb) * 4, i01 = (yb * w + xa) * 4, i11 = (yb * w + xb) * 4;
    const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
    for (let c = 0; c < 4; c++) out[o + c] = d[i00 + c] * w00 + d[i10 + c] * w10 + d[i01 + c] * w01 + d[i11 + c] * w11;
  }
  return {
    width: levels[0].w, height: levels[0].h, levels: levels.length,
    /** lod = log2(texels per pixel) at level 0 */
    sample(u, v, lod, out, o = 0) {
      if (!(lod > 0) || levels.length === 1) { fetchBilinear(levels[0], u, v, lod > 0 ? minNearest : magNearest, out, o); return; }
      if (lod >= maxLod) { fetchBilinear(levels[maxLod], u, v, minNearest, out, o); return; }
      const l0 = Math.floor(lod), f = lod - l0;
      if (!trilinear || f < 0.02) { fetchBilinear(levels[f > 0.5 && !trilinear ? l0 + 1 : l0], u, v, minNearest, out, o); return; }
      fetchBilinear(levels[l0], u, v, minNearest, out, o);
      fetchBilinear(levels[l0 + 1], u, v, minNearest, tmp, 0);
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
// Normalised to a float equirect, then: SH9 irradiance for diffuse IBL and a roughness-indexed prefiltered stack
// (equirect mips, each blurred) for specular IBL. three uses PMREM (GGX-filtered cube UV atlas); this is a cheaper
// approximation that matches it closely for smooth-to-mid roughness. Direction convention follows three's
// equirectUV(): u = atan2(z, x)/2π + 0.5, v = asin(y)/π + 0.5.

const envCache = new WeakMap();

function cubeToEquirect(tex) {
  const faces = tex.image; if (!faces || faces.length !== 6 || !faces[0]?.data) return null;
  const F = faces.map((f) => toLinearRGBA(f, tex));
  const W = Math.min(512, F[0].w * 4), H = W / 2, d = new Float32Array(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const phi = ((x + 0.5) / W - 0.5) * 2 * Math.PI, th = ((y + 0.5) / H - 0.5) * Math.PI;
    const dx = Math.cos(th) * Math.cos(phi), dy = Math.sin(th), dz = Math.cos(th) * Math.sin(phi);
    const ax = Math.abs(dx), ay = Math.abs(dy), az = Math.abs(dz);
    let f, u, v;
    // three's CubeTexture faces: px nx py ny pz nz, with the x axis flipped (flipEnvMap = -1)
    const X = -dx;
    if (ax >= ay && ax >= az) { f = X > 0 ? 0 : 1; u = X > 0 ? -dz / ax : dz / ax; v = -dy / ax; }
    else if (ay >= az) { f = dy > 0 ? 2 : 3; u = X / ay; v = dy > 0 ? dz / ay : -dz / ay; }
    else { f = dz > 0 ? 4 : 5; u = dz > 0 ? X / az : -X / az; v = -dy / az; }
    const L = F[f], px = Math.min(L.w - 1, Math.floor((u * 0.5 + 0.5) * L.w)), py = Math.min(L.h - 1, Math.floor((v * 0.5 + 0.5) * L.h)), i = (py * L.w + px) * 4, o = (y * W + x) * 4;
    d[o] = L.data[i]; d[o + 1] = L.data[i + 1]; d[o + 2] = L.data[i + 2]; d[o + 3] = 1;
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

/** Environment (equirect or cube texture) -> { sh: Float32Array(27), radiance(dir, roughness, out), background(dir, blur, out) } */
export function getEnvironment(tex) {
  if (!tex) return null;
  const c = envCache.get(tex);
  if (c && c.version === tex.version) return c.env;
  let base = null;
  if (tex.isCubeTexture) base = cubeToEquirect(tex);
  else if (tex.image?.data) base = toLinearRGBA(tex.image, tex);
  if (!base) { envCache.set(tex, { version: tex.version, env: null }); return null; }
  // working size 256x128; specular stack levels at roughness 0, .2, .4, .6, .8, 1
  let L = base;
  while (L.w > 256) L = downsample(L);
  const flipV = false;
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
  const sh = new Float64Array(27);
  { const { w, h, data } = L;
    for (let y = 0; y < h; y++) {
      const th = ((y + 0.5) / h - 0.5) * Math.PI, dOmega = (2 * Math.PI / w) * (Math.PI / h) * Math.cos(th);
      for (let x = 0; x < w; x++) {
        const [dx, dy, dz] = dirFromEquirect((x + 0.5) / w, (y + 0.5) / h);
        const b = [0.282095, 0.488603 * dy, 0.488603 * dz, 0.488603 * dx, 1.092548 * dx * dy, 1.092548 * dy * dz, 0.315392 * (3 * dz * dz - 1), 1.092548 * dx * dz, 0.546274 * (dx * dx - dy * dy)];
        const i = (y * w + x) * 4;
        for (let k = 0; k < 9; k++) for (let ch = 0; ch < 3; ch++) sh[k * 3 + ch] += data[i + ch] * b[k] * dOmega;
      }
    }
  }
  const A = [Math.PI, 2 * Math.PI / 3, 2 * Math.PI / 3, 2 * Math.PI / 3, Math.PI / 4, Math.PI / 4, Math.PI / 4, Math.PI / 4, Math.PI / 4];
  for (let k = 0; k < 9; k++) for (let ch = 0; ch < 3; ch++) sh[k * 3 + ch] *= A[k];
  const tmp = new Float32Array(4);
  const look = (lvl, dx, dy, dz, out) => {
    const u = Math.atan2(dz, dx) / (2 * Math.PI) + 0.5, v = Math.asin(Math.max(-1, Math.min(1, dy))) / Math.PI + 0.5;
    const { w, h, data } = lvl;
    const fx = u * w - 0.5, fy = (flipV ? 1 - v : v) * h - 0.5, x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    const xa = ((x0 % w) + w) % w, xb = ((x0 + 1) % w + w) % w, ya = Math.max(0, Math.min(h - 1, y0)), yb = Math.max(0, Math.min(h - 1, y0 + 1));
    for (let c = 0; c < 3; c++) out[c] = (data[(ya * w + xa) * 4 + c] * (1 - tx) + data[(ya * w + xb) * 4 + c] * tx) * (1 - ty) + (data[(yb * w + xa) * 4 + c] * (1 - tx) + data[(yb * w + xb) * 4 + c] * tx) * ty;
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
      look(stack[i], dx, dy, dz, out);
      if (t > 0.01 && i + 1 < stack.length) { look(stack[i + 1], dx, dy, dz, tmp); for (let c = 0; c < 3; c++) out[c] += (tmp[c] - out[c]) * t; }
    },
  };
  envCache.set(tex, { version: tex.version, env });
  return env;
}

function dirFromEquirect(u, v) {
  const phi = (u - 0.5) * 2 * Math.PI, th = (v - 0.5) * Math.PI;
  return [Math.cos(th) * Math.cos(phi), Math.sin(th), Math.cos(th) * Math.sin(phi)];
}
