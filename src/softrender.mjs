// softrender: a tiny CPU rasterizer that draws a three.js scene graph. Plain JS, zero deps beyond the
// `three` objects you hand it, so it runs in Node, Bun, Deno, workers and browsers alike.
//
// Model: per-vertex lighting (Gouraud) with three's physical light units (Lambert /π + GGX specular),
// hemisphere/ambient/directional/point/spot lights, vertex colours, emissive, flat shading, exp/linear
// fog, ACES or no tone mapping, sRGB output. Per-pixel: depth test, perspective-correct colour and texture
// sampling (DataTexture-style `image.data`, texture.matrix, all three wrap modes), alpha blending for
// transparent materials, top-left fill rule. Skinned and morphed meshes deform positions and normals.
// Not modelled: shadows, env maps, TSL colorNode graphs (falls back to .color/.map), post FX.
//
// Hot paths use preallocated typed arrays and an edge-function scanline that solves each row's covered
// span analytically, so there is no per-pixel inside test and no per-triangle allocation.

const SRGB_LUT_N = 4096;
const SRGB_ENC = new Uint8Array(SRGB_LUT_N + 1);
for (let i = 0; i <= SRGB_LUT_N; i++) {
  const v = i / SRGB_LUT_N;
  SRGB_ENC[i] = Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055));
}
const SRGB_DEC = new Float32Array(256);
for (let i = 0; i < 256; i++) { const v = i / 255; SRGB_DEC[i] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }
const LIN_DEC = new Float32Array(256);
for (let i = 0; i < 256; i++) LIN_DEC[i] = i / 255;

const INV_PI = 1 / Math.PI;
const UV_IDENT = [1, 0, 0, 0, 1, 0, 0, 0, 1];
/** texture.matrix (offset/repeat/rotation/center, column-major 3x3), refreshed when matrixAutoUpdate. */
function uvTransform(tex) {
  if (tex.matrixAutoUpdate !== false && tex.updateMatrix) tex.updateMatrix();
  return tex.matrix ? tex.matrix.elements : UV_IDENT;
}
const WEBGPU_CS = 2001; // camera.coordinateSystem for WebGPU: NDC z in [0, 1] instead of [-1, 1]

/** three's ACESFilmicToneMapping (exposure folded in), writes into out[o..o+2]. */
function aces(r, g, b, exposure, out, o) {
  const k = exposure / 0.6;
  r *= k; g *= k; b *= k;
  let x = 0.59719 * r + 0.35458 * g + 0.04823 * b;
  let y = 0.07600 * r + 0.90834 * g + 0.01566 * b;
  let z = 0.02840 * r + 0.13383 * g + 0.83777 * b;
  x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081);
  y = (y * (y + 0.0245786) - 0.000090537) / (y * (0.983729 * y + 0.4329510) + 0.238081);
  z = (z * (z + 0.0245786) - 0.000090537) / (z * (0.983729 * z + 0.4329510) + 0.238081);
  out[o] = 1.60475 * x - 0.53108 * y - 0.07367 * z;
  out[o + 1] = -0.10208 * x + 1.10813 * y - 0.00605 * z;
  out[o + 2] = -0.00327 * x - 0.07276 * y + 1.07602 * z;
}
const enc = (v) => SRGB_ENC[v <= 0 ? 0 : v >= 1 ? SRGB_LUT_N : (v * SRGB_LUT_N + 0.5) | 0];

/** three's getDistanceAttenuation: 1 / max(d^decay, 0.01), windowed to 0 at `cutoff` when cutoff > 0. */
export function distAtten(d, cutoff, decay) {
  let f = 1 / Math.max(decay === 2 ? d * d : decay === 0 ? 1 : Math.pow(d, decay), 0.01);
  if (cutoff > 0) { const r = d / cutoff, r2 = r * r; const s = Math.max(0, Math.min(1, 1 - r2 * r2)); f *= s * s; }
  return f;
}

/** Flatten an attribute to (array, stride, offset, scale) so hot loops read typed arrays directly. */
export function attrView(attr) {
  if (!attr) return null;
  const inter = attr.isInterleavedBufferAttribute;
  const arr = inter ? attr.data.array : attr.array, stride = inter ? attr.data.stride : attr.itemSize, off = inter ? attr.offset : 0;
  let scale = 1;
  if (attr.normalized) scale = arr instanceof Uint8Array ? 1 / 255 : arr instanceof Uint16Array ? 1 / 65535 : arr instanceof Int8Array ? 1 / 127 : arr instanceof Int16Array ? 1 / 32767 : 1;
  return { arr, stride, off, scale, size: attr.itemSize };
}

/** Does three deform this mesh on the GPU (skinning, or morph targets with a non-zero influence)? */
export function isDeformed(mesh) {
  const geo = mesh.geometry;
  if (mesh.isSkinnedMesh && mesh.skeleton && geo.attributes.skinIndex && geo.attributes.skinWeight) return true;
  const inf = mesh.morphTargetInfluences, mp = geo.morphAttributes && geo.morphAttributes.position;
  if (!inf || !mp) return false;
  for (let i = 0; i < inf.length && i < mp.length; i++) if (inf[i] !== 0) return true;
  return false;
}

const deformCache = new WeakMap(); // mesh -> { pos, nrm, n, bones }
/**
 * Morph then skin positions and normals as three's vertex shaders do (morphtarget/morphnormal, then
 * skinning with bindMatrixInverse · Σ wᵢ·boneMatrixᵢ · bindMatrix; normals use the same blend with w = 0).
 * Returns { pos: Float32Array(n*3), nrm: Float32Array(n*3) | null, n }, reused across calls for the mesh.
 */
export function deformMesh(mesh) {
  const geo = mesh.geometry, P = attrView(geo.attributes.position), Nv = attrView(geo.attributes.normal), n = geo.attributes.position.count;
  let c = deformCache.get(mesh);
  if (!c || c.n !== n || !!c.nrm !== !!Nv) { c = { pos: new Float32Array(n * 3), nrm: Nv ? new Float32Array(n * 3) : null, n, bones: null }; deformCache.set(mesh, c); }
  const pos = c.pos, nrm = c.nrm;
  { const a = P.arr, s = P.stride, o = P.off, k = P.scale; for (let i = 0; i < n; i++) { const j = i * s + o; pos[i * 3] = a[j] * k; pos[i * 3 + 1] = a[j + 1] * k; pos[i * 3 + 2] = a[j + 2] * k; } }
  if (nrm) { const a = Nv.arr, s = Nv.stride, o = Nv.off, k = Nv.scale; for (let i = 0; i < n; i++) { const j = i * s + o; nrm[i * 3] = a[j] * k; nrm[i * 3 + 1] = a[j + 1] * k; nrm[i * 3 + 2] = a[j + 2] * k; } }
  const inf = mesh.morphTargetInfluences, ma = geo.morphAttributes || {};
  if (inf) {
    const rel = !!geo.morphTargetsRelative;
    const morph = (targets, out, base) => {
      if (!targets || !out) return;
      for (let t = 0; t < targets.length && t < inf.length; t++) {
        const f = inf[t]; if (f === 0) continue;
        const V = attrView(targets[t]), a = V.arr, s = V.stride, o = V.off, k = V.scale;
        if (rel) for (let i = 0; i < n; i++) { const j = i * s + o; out[i * 3] += a[j] * k * f; out[i * 3 + 1] += a[j + 1] * k * f; out[i * 3 + 2] += a[j + 2] * k * f; }
        else {
          const b = base.arr, bs = base.stride, bo = base.off, bk = base.scale;
          for (let i = 0; i < n; i++) {
            const j = i * s + o, q = i * bs + bo;
            out[i * 3] += (a[j] * k - b[q] * bk) * f; out[i * 3 + 1] += (a[j + 1] * k - b[q + 1] * bk) * f; out[i * 3 + 2] += (a[j + 2] * k - b[q + 2] * bk) * f;
          }
        }
      }
    };
    morph(ma.position, pos, P); morph(ma.normal, nrm, Nv);
  }
  const sk = mesh.skeleton, si = geo.attributes.skinIndex, sw = geo.attributes.skinWeight;
  if (mesh.isSkinnedMesh && sk && si && sw) {
    const bones = sk.bones, inv = sk.boneInverses, nb = bones.length;
    if (!c.bones || c.bones.length < nb * 12) c.bones = new Float64Array(nb * 12);
    const B = c.bones, bm = mesh.bindMatrix.elements, bi = mesh.bindMatrixInverse.elements, t1 = TMP16A, t2 = TMP16B;
    for (let j = 0; j < nb; j++) {
      // C_j = bindMatrixInverse · (bone.matrixWorld · boneInverse) · bindMatrix, kept as its top 3 rows
      if (bones[j]) mul4into(t1, bones[j].matrixWorld.elements, inv[j] ? inv[j].elements : IDENT); else t1.set(IDENT);
      mul4into(t2, t1, bm); mul4into(t1, bi, t2);
      for (let col = 0; col < 4; col++) for (let r = 0; r < 3; r++) B[j * 12 + col * 3 + r] = t1[col * 4 + r];
    }
    const I = attrView(si), Wt = attrView(sw), ia = I.arr, is = I.stride, io = I.off, wa = Wt.arr, ws = Wt.stride, wo = Wt.off, wk = Wt.scale;
    for (let i = 0; i < n; i++) {
      let m0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0, m5 = 0, m6 = 0, m7 = 0, m8 = 0, m9 = 0, m10 = 0, m11 = 0;
      const ji = i * is + io, jw = i * ws + wo;
      for (let q = 0; q < 4; q++) {
        const wgt = wa[jw + q] * wk; if (wgt === 0) continue;
        const b = ia[ji + q]; if (!(b < nb)) continue;
        const o = b * 12;
        m0 += B[o] * wgt; m1 += B[o + 1] * wgt; m2 += B[o + 2] * wgt; m3 += B[o + 3] * wgt; m4 += B[o + 4] * wgt; m5 += B[o + 5] * wgt;
        m6 += B[o + 6] * wgt; m7 += B[o + 7] * wgt; m8 += B[o + 8] * wgt; m9 += B[o + 9] * wgt; m10 += B[o + 10] * wgt; m11 += B[o + 11] * wgt;
      }
      const i3 = i * 3, x = pos[i3], y = pos[i3 + 1], z = pos[i3 + 2];
      pos[i3] = m0 * x + m3 * y + m6 * z + m9; pos[i3 + 1] = m1 * x + m4 * y + m7 * z + m10; pos[i3 + 2] = m2 * x + m5 * y + m8 * z + m11;
      if (nrm) { const a = nrm[i3], b = nrm[i3 + 1], d = nrm[i3 + 2]; nrm[i3] = m0 * a + m3 * b + m6 * d; nrm[i3 + 1] = m1 * a + m4 * b + m7 * d; nrm[i3 + 2] = m2 * a + m5 * b + m8 * d; }
    }
  }
  return c;
}

/** Vertex range [lo, hi) referenced by the triangle ranges (whole buffer for a full indexed draw). */
export function vertexRange(ranges, index, n, whole) {
  if (!index) { let lo = n, hi = 0; for (let r = 0; r < ranges.length; r += 2) { lo = Math.min(lo, ranges[r] * 3); hi = Math.max(hi, ranges[r + 1] * 3); } return [lo, Math.min(hi, n)]; }
  if (whole) return [0, n];
  let lo = n, hi = 0;
  for (let r = 0; r < ranges.length; r += 2) for (let j = ranges[r] * 3, e = ranges[r + 1] * 3; j < e; j++) { const v = index[j]; if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, Math.min(hi + 1, n)];
}

/**
 * Triangle ranges [start, end) to draw for (mesh, material), as three does: with an array material each
 * geometry group whose materialIndex picks `mat` (and nothing without groups), else the whole index; both
 * intersected with geometry.drawRange.
 */
export function triRanges(o, mat, triCount) {
  const geo = o.geometry, dr = geo.drawRange, d0 = Math.max(0, dr.start), d1 = dr.count === Infinity ? Infinity : d0 + dr.count, out = [];
  const add = (s, e) => { s = Math.max(s, d0); e = Math.min(e, d1); const a = Math.ceil(s / 3), b = Math.min(triCount, Math.floor(e / 3)); if (b > a) out.push(a, b); };
  if (Array.isArray(o.material)) { for (const g of geo.groups) if (o.material[g.materialIndex] === mat) add(g.start, g.start + g.count); }
  else add(0, Infinity);
  return out;
}

/** Frustum planes (normalised, world space) from a view-projection matrix; near plane depends on the NDC depth range. */
export function makeFrustum(m, zMin) {
  const p = [];
  const row = (r) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
  const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
  const planes = [[r3, r0, 1], [r3, r0, -1], [r3, r1, 1], [r3, r1, -1], [zMin === 0 ? [0, 0, 0, 0] : r3, r2, 1], [r3, r2, -1]];
  for (const [base, r, s] of planes) {
    const q = [base[0] + s * r[0], base[1] + s * r[1], base[2] + s * r[2], base[3] + s * r[3]]; const l = Math.hypot(q[0], q[1], q[2]) || 1;
    p.push(q.map((v) => v / l));
  }
  return p;
}

/** World bounding sphere of `geo` (or a BatchedMesh geometry's `local` sphere) under column-major `e`, into out[0..3]. */
export function worldSphere(geo, e, out, local = null) {
  let s = local;
  if (!s) { if (!geo.boundingSphere) geo.computeBoundingSphere(); s = geo.boundingSphere; }
  if (!s || !(s.radius >= 0)) return null;
  const x = s.center.x, y = s.center.y, z = s.center.z;
  out[0] = e[0] * x + e[4] * y + e[8] * z + e[12];
  out[1] = e[1] * x + e[5] * y + e[9] * z + e[13];
  out[2] = e[2] * x + e[6] * y + e[10] * z + e[14];
  out[3] = s.radius * Math.sqrt(Math.max(e[0] * e[0] + e[1] * e[1] + e[2] * e[2], e[4] * e[4] + e[5] * e[5] + e[6] * e[6], e[8] * e[8] + e[9] * e[9] + e[10] * e[10]));
  return out;
}
const inFrustum = (sp, planes) => { for (let i = 0; i < planes.length; i++) { const p = planes[i]; if (p[0] * sp[0] + p[1] * sp[1] + p[2] * sp[2] + p[3] < -sp[3]) return false; } return true; };
/** Bounding-sphere test of `geo` under the column-major matrix `e` against frustum planes. */
export function sphereVisible(geo, e, planes) {
  if (!geo) return true;
  const sp = worldSphere(geo, e, SPH);
  return !sp || inFrustum(sp, planes);
}
const SPH = new Float64Array(4), DRAW_W = new Float64Array(16), DRAW_IM = new Float64Array(16), DRAW_C = new Float32Array(3), DRAW_S = new Float64Array(4);
const BATCH_SPHERE = { center: { x: 0, y: 0, z: 0 }, radius: 0, copy(s) { this.center.x = s.center.x; this.center.y = s.center.y; this.center.z = s.center.z; this.radius = s.radius; return this; } };

/**
 * The draws three issues for (object, material), with per-instance frustum culling. Calls
 *   emit(key, world, color, v0, v1, ranges, sphere)
 * once for a Mesh (key = the mesh, so its transform can be reused by its other materials), and per visible
 * InstancedMesh / BatchedMesh instance (key = null). `world` (column-major) and `color` (instance colour or
 * null) are scratch valid during the call; [v0, v1) is the vertex range to transform; `ranges` a flat list
 * of [start, end) triangle ranges; `sphere` [x, y, z, r] the world bounds, or null when unknown.
 */
export function forEachDraw(o, m, frustum, emit) {
  const geo = o.geometry, pos = geo.attributes.position; if (!pos) return;
  const n = pos.count, index = geo.index ? geo.index.array : null;
  const triCount = index ? (geo.index.count / 3) | 0 : (n / 3) | 0;
  if (o.isBatchedMesh) {
    const info = o._instanceInfo, ginfo = o._geometryInfo, mt = o._matricesTexture && o._matricesTexture.image.data, ct = o._colorsTexture ? o._colorsTexture.image.data : null;
    if (!info || !ginfo || !mt) return;
    const cull = o.perObjectFrustumCulled !== false, mw = o.matrixWorld.elements;
    for (let i = 0; i < info.length; i++) {
      const it = info[i]; if (!it || !it.active || !it.visible) continue;
      const g = ginfo[it.geometryIndex]; if (!g || g.active === false || !(g.count > 0)) continue;
      for (let j = 0; j < 16; j++) DRAW_IM[j] = mt[i * 16 + j];
      mul4into(DRAW_W, mw, DRAW_IM);
      let sp = null;
      if (o.getBoundingSphereAt) { const ls = o.getBoundingSphereAt(it.geometryIndex, BATCH_SPHERE); if (ls) sp = worldSphere(geo, DRAW_W, DRAW_S, ls); }
      if (cull && sp && !inFrustum(sp, frustum)) continue;
      if (ct) { DRAW_C[0] = ct[i * 4]; DRAW_C[1] = ct[i * 4 + 1]; DRAW_C[2] = ct[i * 4 + 2]; }
      const a = Math.ceil(g.start / 3), b = Math.min(triCount, Math.floor((g.start + g.count) / 3));
      if (b <= a) continue;
      const v0 = Math.max(0, g.vertexStart), v1 = Math.min(n, g.vertexStart + (g.vertexCount >= 0 ? g.vertexCount : n));
      emit(null, DRAW_W, ct ? DRAW_C : null, v0, v1, [a, b], sp);
    }
    return;
  }
  const ranges = triRanges(o, m, triCount);
  if (!ranges.length) return;
  if (o.isInstancedMesh) {
    const [v0, v1] = vertexRange(ranges, index, n, !Array.isArray(o.material));
    const im = o.instanceMatrix.array, ic = o.instanceColor ? o.instanceColor.array : null, cull = o.frustumCulled !== false, mw = o.matrixWorld.elements;
    for (let k = 0; k < o.count; k++) {
      for (let j = 0; j < 16; j++) DRAW_IM[j] = im[k * 16 + j];
      mul4into(DRAW_W, mw, DRAW_IM);
      const sp = worldSphere(geo, DRAW_W, DRAW_S);
      if (cull && sp && !inFrustum(sp, frustum)) continue;
      if (ic) { DRAW_C[0] = ic[k * 3]; DRAW_C[1] = ic[k * 3 + 1]; DRAW_C[2] = ic[k * 3 + 2]; }
      emit(null, DRAW_W, ic ? DRAW_C : null, v0, v1, ranges, sp);
    }
    return;
  }
  const w = o.matrixWorld.elements;
  emit(o, w, null, 0, n, ranges, o.isSkinnedMesh || isDeformed(o) ? null : worldSphere(geo, w, DRAW_S));
}

/**
 * Indices into `lights` (each { p: [x, y, z], dist }) that can reach the sphere [x, y, z, r]: lights with
 * distance 0 reach everything, others only within their cutoff distance. Writes into `out`, returns the count.
 */
export function lightsReaching(lights, sp, out) {
  let k = 0;
  for (let i = 0; i < lights.length; i++) {
    const L = lights[i];
    if (sp && L.dist > 0) { const dx = L.p[0] - sp[0], dy = L.p[1] - sp[1], dz = L.p[2] - sp[2], R = L.dist + sp[3]; if (dx * dx + dy * dy + dz * dz >= R * R) continue; }
    out[k++] = i;
  }
  return k;
}

/**
 * @param {{ width: number, height: number, toneMapping?: 'aces'|'none', exposure?: number }} opts
 */
export function createSoftRenderer(opts) {
  const W = opts.width | 0, H = opts.height | 0, N = W * H;
  const color = new Uint8ClampedArray(N * 4);
  const color32 = new Uint32Array(color.buffer);
  const depth = new Float32Array(N);
  const state = { toneMapping: opts.toneMapping ?? 'aces', exposure: opts.exposure ?? 1 };

  // per-vertex scratch, grown on demand: clip xyzw, vrec (screen x y z 1/w, front colour: display 0..1 or
  // linear diffuse for textured meshes, alpha), outcode, world position, world normal (DoubleSide only),
  // albedo, linear spec + emissive (textured), lazily shaded back-face colours (DoubleSide), uv, fog factor
  let cap = 0, clip, vrec, outc, wpos, tnrm, vcr, vspec, vcolB, vspecB, vstamp, bstamp, vuv, vfog;
  function ensure(n) {
    if (n <= cap) return;
    cap = Math.max(n, cap * 2, 1024);
    clip = new Float32Array(cap * 4); vrec = new Float32Array(cap * 8); outc = new Uint8Array(cap); wpos = new Float32Array(cap * 3);
    tnrm = new Float32Array(cap * 3); vcr = new Float32Array(cap * 3); vspec = new Float32Array(cap * 3);
    vcolB = new Float32Array(cap * 3); vspecB = new Float32Array(cap * 3); vstamp = new Uint32Array(cap); bstamp = new Uint32Array(cap);
    vuv = new Float32Array(cap * 2); vfog = new Float32Array(cap);
  }
  const tmp3 = new Float32Array(3), tmpS = new Float32Array(3);

  // polygon clip scratch: up to 4 verts after the near plane, each x y z w r g b a u v f sr sg sb
  const STRIDE = 14;
  const polyA = new Float32Array(9 * STRIDE), polyB = new Float32Array(9 * STRIDE);
  const sv = new Float32Array(3 * STRIDE); // screen-space triangle; attributes 4..13 are premultiplied by 1/w
  let zMin = -1; // NDC near depth: -1 for WebGL-style projections, 0 for WebGPU (camera.coordinateSystem 2001)

  /** Collect lights once per frame into flat arrays (world space). */
  function gatherLights(scene) {
    const L = { amb: [0, 0, 0], hemi: [], dir: [], point: [], spot: [], pointAll: [], spotAll: [] };
    scene.traverseVisible((o) => {
      if (!o.isLight) return;
      const c = o.color, I = o.intensity;
      if (o.isAmbientLight) { L.amb[0] += c.r * I; L.amb[1] += c.g * I; L.amb[2] += c.b * I; }
      else if (o.isHemisphereLight) {
        const e = o.matrixWorld.elements; let x = e[12], y = e[13], z = e[14]; const l = Math.hypot(x, y, z) || 1;
        L.hemi.push({ d: [x / l, y / l, z / l], sky: [c.r * I, c.g * I, c.b * I], gnd: [o.groundColor.r * I, o.groundColor.g * I, o.groundColor.b * I] });
      } else if (o.isDirectionalLight) {
        o.target.updateMatrixWorld();
        const a = o.matrixWorld.elements, b = o.target.matrixWorld.elements;
        let x = a[12] - b[12], y = a[13] - b[13], z = a[14] - b[14]; const l = Math.hypot(x, y, z) || 1;
        L.dir.push({ d: [x / l, y / l, z / l], c: [c.r * I, c.g * I, c.b * I] });
      } else if (o.isPointLight || o.isSpotLight) {
        const a = o.matrixWorld.elements;
        const p = { p: [a[12], a[13], a[14]], c: [c.r * I, c.g * I, c.b * I], dist: o.distance, decay: o.decay };
        if (o.isSpotLight) {
          o.target.updateMatrixWorld(); const b = o.target.matrixWorld.elements;
          let x = a[12] - b[12], y = a[13] - b[13], z = a[14] - b[14]; const l = Math.hypot(x, y, z) || 1;
          p.d = [x / l, y / l, z / l]; p.cosOuter = Math.cos(o.angle); p.cosInner = Math.cos(o.angle * (1 - o.penumbra));
          L.spotAll.push(p);
        } else L.pointAll.push(p);
      }
    });
    return L;
  }

  // light accumulators for the current vertex (avoids closures and allocation in the hot path):
  // acc[0..2] diffuse, acc[3..5] specular
  const acc = new Float64Array(6);
  let gnx = 0, gny = 0, gnz = 0, gvx = 0, gvy = 0, gvz = 0, gnv = 0, gM = null;
  function direct(lx, ly, lz, cr, cg, cb) {
    const nl = gnx * lx + gny * ly + gnz * lz;
    if (nl <= 0) return;
    const M = gM;
    acc[0] += nl * cr * M.dr * INV_PI; acc[1] += nl * cg * M.dg * INV_PI; acc[2] += nl * cb * M.db * INV_PI;
    if (!M.spec) return;
    const a2 = M.alpha2, nv = gnv;
    let hx = lx + gvx, hy = ly + gvy, hz = lz + gvz; const hl = Math.sqrt(hx * hx + hy * hy + hz * hz) || 1; hx /= hl; hy /= hl; hz /= hl;
    const nh = Math.max(gnx * hx + gny * hy + gnz * hz, 0), vh = Math.max(gvx * hx + gvy * hy + gvz * hz, 0);
    const dd = nh * nh * (a2 - 1) + 1, D = a2 * INV_PI / (dd * dd);
    const gv = nl * Math.sqrt(nv * nv * (1 - a2) + a2), gl = nv * Math.sqrt(nl * nl * (1 - a2) + a2);
    const V = 0.5 / Math.max(gv + gl, 1e-6);
    const t = 1 - vh, t2 = t * t, fw = t2 * t2 * t, k = nl * D * V;
    acc[3] += cr * k * (M.sr + (1 - M.sr) * fw); acc[4] += cg * k * (M.sg + (1 - M.sg) * fw); acc[5] += cb * k * (M.sb + (1 - M.sb) * fw);
  }

  /**
   * Shade one vertex with three's physical model: diffuse = albedo/π · E, spec = GGX(D·V·F) · E.
   * Writes linear outgoing radiance (before tone mapping): diffuse to tmp3, specular + emissive to tmpS.
   */
  function shade(L, px, py, pz, nx, ny, nz, vx, vy, vz, M) {
    if (M.unlit) { tmp3[0] = M.dr; tmp3[1] = M.dg; tmp3[2] = M.db; tmpS[0] = M.emr; tmpS[1] = M.emg; tmpS[2] = M.emb; return; }
    let er = L.amb[0], eg = L.amb[1], eb = L.amb[2]; // indirect irradiance
    const hemi = L.hemi;
    for (let i = 0; i < hemi.length; i++) {
      const h = hemi[i], w = 0.5 * (nx * h.d[0] + ny * h.d[1] + nz * h.d[2]) + 0.5;
      er += h.gnd[0] + (h.sky[0] - h.gnd[0]) * w; eg += h.gnd[1] + (h.sky[1] - h.gnd[1]) * w; eb += h.gnd[2] + (h.sky[2] - h.gnd[2]) * w;
    }
    acc[0] = er * M.dr * INV_PI; acc[1] = eg * M.dg * INV_PI; acc[2] = eb * M.db * INV_PI; acc[3] = acc[4] = acc[5] = 0;
    gnx = nx; gny = ny; gnz = nz; gvx = vx; gvy = vy; gvz = vz; gM = M;
    gnv = Math.max(nx * vx + ny * vy + nz * vz, 1e-4);
    const dir = L.dir;
    for (let i = 0; i < dir.length; i++) { const d = dir[i]; direct(d.d[0], d.d[1], d.d[2], d.c[0], d.c[1], d.c[2]); }
    for (let i = 0; i < L.point.length; i++) {
      const p = L.point[i];
      let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz; const d2 = lx * lx + ly * ly + lz * lz;
      if (p.dist > 0 && d2 >= p.dist * p.dist) continue; // beyond the light's cutoff distance
      const dl = Math.sqrt(d2) || 1; lx /= dl; ly /= dl; lz /= dl;
      const f = distAtten(dl, p.dist, p.decay); direct(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f);
    }
    for (let i = 0; i < L.spot.length; i++) {
      const p = L.spot[i];
      let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz; const d2 = lx * lx + ly * ly + lz * lz;
      if (p.dist > 0 && d2 >= p.dist * p.dist) continue;
      const dl = Math.sqrt(d2) || 1; lx /= dl; ly /= dl; lz /= dl;
      const cosA = lx * p.d[0] + ly * p.d[1] + lz * p.d[2];
      if (cosA <= p.cosOuter) continue;
      const t = Math.min(1, (cosA - p.cosOuter) / Math.max(p.cosInner - p.cosOuter, 1e-4)), sc = t * t * (3 - 2 * t);
      const f = distAtten(dl, p.dist, p.decay) * sc; direct(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f);
    }
    tmp3[0] = acc[0]; tmp3[1] = acc[1]; tmp3[2] = acc[2];
    tmpS[0] = acc[3] + M.emr; tmpS[1] = acc[4] + M.emg; tmpS[2] = acc[5] + M.emb;
  }

  /** Material → flat params, including per-vertex colour scaling done later. */
  function matParams(m) {
    const c = m.color ?? { r: 1, g: 1, b: 1 };
    const metal = m.metalness ?? 0, rough = Math.max(m.roughness ?? (m.shininess !== undefined ? Math.sqrt(2 / (m.shininess + 2)) : 1), 0.0525);
    const em = m.emissive, ei = m.emissiveIntensity ?? 1;
    const unlit = !!(m.isMeshBasicMaterial || m.isMeshBasicNodeMaterial || m.isLineBasicMaterial || m.isPointsMaterial || m.isSpriteMaterial);
    const isLambert = !!(m.isMeshLambertMaterial || m.isMeshLambertNodeMaterial);
    const spec = !unlit && !isLambert;
    const sr = m.isMeshPhongMaterial ? m.specular.r : 0.04 + (c.r - 0.04) * metal;
    const sg = m.isMeshPhongMaterial ? m.specular.g : 0.04 + (c.g - 0.04) * metal;
    const sb = m.isMeshPhongMaterial ? m.specular.b : 0.04 + (c.b - 0.04) * metal;
    const d = m.map && m.map.image && m.map.image.data;
    const tex = d && m.map.image.width && m.map.image.height && (d instanceof Uint8Array || d instanceof Uint8ClampedArray || d instanceof Float32Array) ? m.map : null;
    return {
      cr: c.r, cg: c.g, cb: c.b, k: 1 - metal, dr: 0, dg: 0, db: 0,
      emr: em ? em.r * ei : 0, emg: em ? em.g * ei : 0, emb: em ? em.b * ei : 0,
      alpha2: rough ** 4, sr, sg, sb, spec, unlit,
      opacity: m.opacity ?? 1, transparent: !!m.transparent, side: m.side ?? 0, flat: !!m.flatShading,
      vertexColors: !!m.vertexColors, tex, uvm: tex ? uvTransform(tex) : null, depthWrite: m.depthWrite !== false,
      // depthFunc: three's default LessEqual (3) lets coplanar later draws win; Always (1) is no test; others → Less
      depthTest: m.depthTest !== false && m.depthFunc !== 1, dle: (m.depthFunc ?? 3) === 3,
      poF: m.polygonOffset ? m.polygonOffsetFactor ?? 0 : 0, poU: m.polygonOffset ? m.polygonOffsetUnits ?? 0 : 0,
      fog: m.fog !== false,
    };
  }

  function fogFactor(fog, viewDist) {
    if (!fog) return 0;
    if (fog.isFogExp2) { const d = fog.density * viewDist; return 1 - Math.exp(-d * d); }
    return Math.max(0, Math.min(1, (viewDist - fog.near) / (fog.far - fog.near)));
  }

  /** Clip polygon (in `inp`, n verts) against z >= zMin·w (near). Returns vertex count in `out`. */
  function clipNear(inp, n, out) {
    let m = 0;
    for (let i = 0; i < n; i++) {
      const a = i * STRIDE, b = ((i + 1) % n) * STRIDE;
      const da = inp[a + 2] - zMin * inp[a + 3], db = inp[b + 2] - zMin * inp[b + 3];
      if (da >= 0) { for (let k = 0; k < STRIDE; k++) out[m * STRIDE + k] = inp[a + k]; m++; }
      if ((da >= 0) !== (db >= 0)) {
        // interpolate from the inside vertex, so neighbours sharing this edge get bitwise-identical points
        const s = da >= 0 ? a : b, e = da >= 0 ? b : a, ds = da >= 0 ? da : db, de = da >= 0 ? db : da, t = ds / (ds - de), o = m * STRIDE;
        for (let k = 0; k < STRIDE; k++) out[o + k] = inp[s + k] + (inp[e + k] - inp[s + k]) * t;
        out[o + 2] = zMin * out[o + 3];
        m++;
      }
    }
    return m;
  }

  // ---- triangle setup shared by the span loops -------------------------------------------------------------
  // Edges are kept as (kind, x0, y0, dx/dy) with the anchor at the endpoint of smaller y, so two triangles that
  // share an edge compute bitwise-identical crossings. Top-left rule: a pixel centre exactly on a left edge (or
  // on a horizontal top edge) belongs to the triangle, on a right or bottom edge it does not.
  const EG = new Float64Array(12);
  let spanY0 = 0, spanY1 = 0;
  function setupEdge(o, px, py, qx, qy) { // edge P→Q of a triangle whose interior is where (py-qy)·x + (qx-px)·y + c >= 0
    if (py === qy) {
      EG[o] = 2;
      if (qx > px) { const t = Math.ceil(py - 0.5); if (t > spanY0) spanY0 = t; } // top edge: rows with centre >= y
      else { const t = Math.ceil(py - 0.5) - 1; if (t < spanY1) spanY1 = t; } // bottom edge: rows with centre < y
      return;
    }
    EG[o] = py > qy ? 0 : 1; // 0: left edge (interior to its right), 1: right edge
    if (py < qy) { EG[o + 1] = px; EG[o + 2] = py; EG[o + 3] = (qx - px) / (qy - py); }
    else { EG[o + 1] = qx; EG[o + 2] = qy; EG[o + 3] = (px - qx) / (py - qy); }
  }
  // attribute planes: value(p) = v0 + dx*(px-ax) + dy*(py-ay); index k of sv → PL[k*3..]
  const PL = new Float64Array(STRIDE * 3);

  /** polygonOffset as GPUs apply it: factor · max depth slope + units · r (r: depth resolution over the NDC range). */
  const polyOffset = (M, zdx, zdy) => M.poF * Math.max(Math.abs(zdx), Math.abs(zdy)) + M.poU * (1 - zMin) * 5.96e-8;
  /** Rasterize one screen-space triangle from `sv` (x y z(ndc) 1/w, then attributes premultiplied by 1/w). */
  function rasterTri(M, blend) {
    let area = (sv[STRIDE] - sv[0]) * (sv[2 * STRIDE + 1] - sv[1]) - (sv[2 * STRIDE] - sv[0]) * (sv[STRIDE + 1] - sv[1]);
    if (area === 0 || area !== area) return;
    let B = STRIDE, C = 2 * STRIDE; // swap to positive orientation
    if (area < 0) { B = 2 * STRIDE; C = STRIDE; area = -area; }
    const ax = sv[0], ay = sv[1], bx = sv[B], by = sv[B + 1], cx = sv[C], cy = sv[C + 1];
    // pixel centres at +0.5: covered pixels lie in [ceil(min-0.5), floor(max-0.5)]
    let k0 = 2, x0 = 0, y0 = 0, s0 = 0, k1 = 2, x1 = 0, y1 = 0, s1 = 0, k2 = 2, x2 = 0, y2 = 0, s2 = 0;
    let minX = Math.ceil(Math.min(ax, bx, cx) - 0.5), maxX = Math.floor(Math.max(ax, bx, cx) - 0.5);
    spanY0 = Math.ceil(Math.min(ay, by, cy) - 0.5); spanY1 = Math.floor(Math.max(ay, by, cy) - 0.5);
    if (minX < 0) minX = 0; if (maxX > W - 1) maxX = W - 1;
    if (minX > maxX || spanY1 < 0 || spanY0 > H - 1) return;
    if (M.tex) { setupEdge(0, bx, by, cx, cy); setupEdge(4, cx, cy, ax, ay); setupEdge(8, ax, ay, bx, by); }
    else {
      // same as setupEdge, inlined into locals for the hot untextured path
      if (by === cy) { k0 = 2; if (cx > bx) { const t = Math.ceil(by - 0.5); if (t > spanY0) spanY0 = t; } else { const t = Math.ceil(by - 0.5) - 1; if (t < spanY1) spanY1 = t; } }
      else if (by > cy) { k0 = 0; x0 = cx; y0 = cy; s0 = (bx - cx) / (by - cy); } else { k0 = 1; x0 = bx; y0 = by; s0 = (cx - bx) / (cy - by); }
      if (cy === ay) { k1 = 2; if (ax > cx) { const t = Math.ceil(cy - 0.5); if (t > spanY0) spanY0 = t; } else { const t = Math.ceil(cy - 0.5) - 1; if (t < spanY1) spanY1 = t; } }
      else if (cy > ay) { k1 = 0; x1 = ax; y1 = ay; s1 = (cx - ax) / (cy - ay); } else { k1 = 1; x1 = cx; y1 = cy; s1 = (ax - cx) / (ay - cy); }
      if (ay === by) { k2 = 2; if (bx > ax) { const t = Math.ceil(ay - 0.5); if (t > spanY0) spanY0 = t; } else { const t = Math.ceil(ay - 0.5) - 1; if (t < spanY1) spanY1 = t; } }
      else if (ay > by) { k2 = 0; x2 = bx; y2 = by; s2 = (ax - bx) / (ay - by); } else { k2 = 1; x2 = ax; y2 = ay; s2 = (bx - ax) / (by - ay); }
    }
    const minY = spanY0 < 0 ? 0 : spanY0, maxY = spanY1 > H - 1 ? H - 1 : spanY1;
    if (minY > maxY) return;
    const inv = 1 / area;
    const l1dx = (cy - ay) * inv, l1dy = -(cx - ax) * inv, l2dx = -(by - ay) * inv, l2dy = (bx - ax) * inv;
    // per-pixel depth range test only when a vertex lies outside [zMin, 1] (far plane, or near-clip rounding)
    const za = sv[2], zb = sv[B + 2], zc = sv[C + 2];
    const zr = za < zMin || zb < zMin || zc < zMin || za > 1 || zb > 1 || zc > 1;
    if (M.tex) {
      for (let k = 2; k < STRIDE; k++) {
        const d1 = sv[B + k] - sv[k], d2 = sv[C + k] - sv[k];
        PL[k * 3] = sv[k]; PL[k * 3 + 1] = d1 * l1dx + d2 * l2dx; PL[k * 3 + 2] = d1 * l1dy + d2 * l2dy;
      }
      if (M.poF || M.poU) PL[6] += polyOffset(M, PL[7], PL[8]);
      rasterTex(M, blend, minY, maxY, minX, maxX, ax, ay, zr);
      return;
    }
    // untextured: perspective-correct Gouraud colour (display space) and alpha, planes kept in locals
    let d1 = sv[B + 2] - sv[2], d2 = sv[C + 2] - sv[2];
    const zdx = d1 * l1dx + d2 * l2dx, zdy = d1 * l1dy + d2 * l2dy;
    const z0 = M.poF || M.poU ? sv[2] + polyOffset(M, zdx, zdy) : sv[2];
    const qa = sv[3], qb = sv[B + 3], qc = sv[C + 3];
    d1 = qb - qa; d2 = qc - qa; const q0 = qa, qdx = d1 * l1dx + d2 * l2dx, qdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 4] - sv[4]; d2 = sv[C + 4] - sv[4]; const r0 = sv[4], rdx = d1 * l1dx + d2 * l2dx, rdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 5] - sv[5]; d2 = sv[C + 5] - sv[5]; const g0 = sv[5], gdx = d1 * l1dx + d2 * l2dx, gdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 6] - sv[6]; d2 = sv[C + 6] - sv[6]; const b0 = sv[6], bdx = d1 * l1dx + d2 * l2dx, bdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 7] - sv[7]; d2 = sv[C + 7] - sv[7]; const a0 = sv[7], adx = d1 * l1dx + d2 * l2dx, ady = d1 * l1dy + d2 * l2dy;
    // when 1/w varies by under 1/512 across the triangle a constant divisor is off by < 0.5 levels: skip the
    // per-pixel divide (most small or fronto-parallel triangles)
    const qmin = Math.min(qa, qb, qc), qmax = Math.max(qa, qb, qc), persp = qmax - qmin > qmax * (1 / 512), wc = 2 / (qmin + qmax);
    const depthTest = M.depthTest, depthWrite = M.depthWrite && !blend, zm = zMin, dle = M.dle;
    for (let y = minY; y <= maxY; y++) {
      const py = y + 0.5;
      let lo = minX, hi = maxX, t;
      if (k0 !== 2) { t = Math.ceil(x0 + (py - y0) * s0 - 0.5); if (k0 === 0) { if (t > lo) lo = t; } else if (t - 1 < hi) hi = t - 1; }
      if (k1 !== 2) { t = Math.ceil(x1 + (py - y1) * s1 - 0.5); if (k1 === 0) { if (t > lo) lo = t; } else if (t - 1 < hi) hi = t - 1; }
      if (k2 !== 2) { t = Math.ceil(x2 + (py - y2) * s2 - 0.5); if (k2 === 0) { if (t > lo) lo = t; } else if (t - 1 < hi) hi = t - 1; }
      if (lo > hi) continue;
      const dy = py - ay, dx0 = lo + 0.5 - ax;
      let z = z0 + zdx * dx0 + zdy * dy, q = q0 + qdx * dx0 + qdy * dy;
      let r = r0 + rdx * dx0 + rdy * dy, g = g0 + gdx * dx0 + gdy * dy, b = b0 + bdx * dx0 + bdy * dy;
      let idx = y * W + lo;
      if (!blend) {
        for (let x = lo; x <= hi; x++, idx++) {
          if ((!depthTest || z < depth[idx] || (dle && z === depth[idx])) && (!zr || (z >= zm && z <= 1))) {
            const w = persp ? 255 / q : 255 * wc;
            let R = r * w + 0.5, G = g * w + 0.5, Bc = b * w + 0.5;
            R = R < 0 ? 0 : R > 255 ? 255 : R; G = G < 0 ? 0 : G > 255 ? 255 : G; Bc = Bc < 0 ? 0 : Bc > 255 ? 255 : Bc;
            color32[idx] = 0xff000000 | ((Bc | 0) << 16) | ((G | 0) << 8) | (R | 0);
            if (depthWrite) depth[idx] = z;
          }
          z += zdx; q += qdx; r += rdx; g += gdx; b += bdx;
        }
      } else {
        let a = a0 + adx * dx0 + ady * dy;
        for (let x = lo; x <= hi; x++, idx++) {
          if ((!depthTest || z < depth[idx] || (dle && z === depth[idx])) && (!zr || (z >= zm && z <= 1))) {
            const w = persp ? 1 / q : wc, al = a * w, o = idx * 4, ia = 1 - al, k = al * 255 * w;
            color[o] = r * k + color[o] * ia; color[o + 1] = g * k + color[o + 1] * ia; color[o + 2] = b * k + color[o + 2] * ia;
          }
          z += zdx; q += qdx; r += rdx; g += gdx; b += bdx; a += adx;
        }
      }
    }
  }

  /** Textured: rgb = diffuse · texel + specular, perspective-correct; nearest texel; per-pixel fog + tone map + encode. */
  function rasterTex(M, blend, minY, maxY, minX, maxX, ax, ay, zr) {
    const z0 = PL[6], zdx = PL[7], zdy = PL[8], q0 = PL[9], qdx = PL[10], qdy = PL[11];
    const r0 = PL[12], rdx = PL[13], rdy = PL[14], g0 = PL[15], gdx = PL[16], gdy = PL[17];
    const b0 = PL[18], bdx = PL[19], bdy = PL[20], a0 = PL[21], adx = PL[22], ady = PL[23];
    const u0 = PL[24], udx = PL[25], udy = PL[26], v0 = PL[27], vdx = PL[28], vdy = PL[29], f0 = PL[30], fdx = PL[31], fdy = PL[32];
    const sr0 = PL[33], srdx = PL[34], srdy = PL[35], sg0 = PL[36], sgdx = PL[37], sgdy = PL[38], sb0 = PL[39], sbdx = PL[40], sbdy = PL[41];
    const k0 = EG[0], x0 = EG[1], y0 = EG[2], s0 = EG[3], k1 = EG[4], x1 = EG[5], y1 = EG[6], s1 = EG[7], k2 = EG[8], x2 = EG[9], y2 = EG[10], s2 = EG[11];
    const tex = M.tex, tw = tex.image.width, th = tex.image.height, td = tex.image.data;
    const tfloat = td instanceof Float32Array, dec = tex.colorSpace === 'srgb' ? SRGB_DEC : LIN_DEC;
    const tstride = Math.max(1, (td.length / (tw * th)) | 0), og = tstride >= 3 ? 1 : 0, ob = tstride >= 3 ? 2 : 0, hasA = tstride === 4;
    const ws = tex.wrapS, wt = tex.wrapT, tflip = !!tex.flipY;
    const fogC = curFogColor, tm = state.toneMapping === 'aces', expo = state.exposure;
    const depthTest = M.depthTest, depthWrite = M.depthWrite && !blend, zm = zMin, dle = M.dle;
    for (let y = minY; y <= maxY; y++) {
      const py = y + 0.5;
      let lo = minX, hi = maxX, t;
      if (k0 !== 2) { t = Math.ceil(x0 + (py - y0) * s0 - 0.5); if (k0 === 0) { if (t > lo) lo = t; } else if (t - 1 < hi) hi = t - 1; }
      if (k1 !== 2) { t = Math.ceil(x1 + (py - y1) * s1 - 0.5); if (k1 === 0) { if (t > lo) lo = t; } else if (t - 1 < hi) hi = t - 1; }
      if (k2 !== 2) { t = Math.ceil(x2 + (py - y2) * s2 - 0.5); if (k2 === 0) { if (t > lo) lo = t; } else if (t - 1 < hi) hi = t - 1; }
      if (lo > hi) continue;
      const dy = py - ay, dx0 = lo + 0.5 - ax;
      let z = z0 + zdx * dx0 + zdy * dy, q = q0 + qdx * dx0 + qdy * dy;
      let r = r0 + rdx * dx0 + rdy * dy, g = g0 + gdx * dx0 + gdy * dy, b = b0 + bdx * dx0 + bdy * dy, a = a0 + adx * dx0 + ady * dy;
      let u = u0 + udx * dx0 + udy * dy, v = v0 + vdx * dx0 + vdy * dy, f = f0 + fdx * dx0 + fdy * dy;
      let sr = sr0 + srdx * dx0 + srdy * dy, sg = sg0 + sgdx * dx0 + sgdy * dy, sb = sb0 + sbdx * dx0 + sbdy * dy;
      let idx = y * W + lo;
      for (let x = lo; x <= hi; x++, idx++) {
        if ((!depthTest || z < depth[idx] || (dle && z === depth[idx])) && (!zr || (z >= zm && z <= 1))) {
          const w = 1 / q; let s = u * w, tt = v * w;
          if (ws === 1000) s -= Math.floor(s); else if (ws === 1002) { s -= 2 * Math.floor(s * 0.5); if (s > 1) s = 2 - s; } else s = s < 0 ? 0 : s > 1 ? 1 : s;
          if (wt === 1000) tt -= Math.floor(tt); else if (wt === 1002) { tt -= 2 * Math.floor(tt * 0.5); if (tt > 1) tt = 2 - tt; } else tt = tt < 0 ? 0 : tt > 1 ? 1 : tt;
          if (tflip) tt = 1 - tt;
          let ty = (tt * th) | 0; if (ty >= th) ty = th - 1; let tx = (s * tw) | 0; if (tx >= tw) tx = tw - 1;
          const ti = (ty * tw + tx) * tstride;
          let tr, tg, tb, ta;
          if (tfloat) { tr = td[ti]; tg = td[ti + og]; tb = td[ti + ob]; ta = hasA ? td[ti + 3] : 1; }
          else { tr = dec[td[ti]]; tg = dec[td[ti + og]]; tb = dec[td[ti + ob]]; ta = hasA ? td[ti + 3] / 255 : 1; }
          let R = (r * tr + sr) * w, G = (g * tg + sg) * w, Bc = (b * tb + sb) * w;
          const Al = a * w * ta;
          if (fogC) { const fw = f * w; R += (fogC.r - R) * fw; G += (fogC.g - G) * fw; Bc += (fogC.b - Bc) * fw; }
          if (tm) { aces(R, G, Bc, expo, tmp3, 0); R = tmp3[0]; G = tmp3[1]; Bc = tmp3[2]; }
          if (blend) {
            const o = idx * 4, ia = 1 - Al;
            color[o] = enc(R) * Al + color[o] * ia; color[o + 1] = enc(G) * Al + color[o + 1] * ia; color[o + 2] = enc(Bc) * Al + color[o + 2] * ia;
          } else {
            color32[idx] = 0xff000000 | (enc(Bc) << 16) | (enc(G) << 8) | enc(R);
            if (depthWrite) depth[idx] = z;
          }
        }
        z += zdx; q += qdx; r += rdx; g += gdx; b += bdx; a += adx; u += udx; v += vdx; f += fdx; sr += srdx; sg += sgdx; sb += sbdx;
      }
    }
  }

  let curFogColor = null;
  const stats = { meshes: 0, vertices: 0, triangles: 0, ms: 0 };

  // ---- per-mesh vertex transform, cached for consecutive draws of the same mesh within a frame ----------
  let frameNo = 0, xfObj = null, xfFrame = -1, xfV0 = 0, xfV1 = 0, xfMirror = false, xfNrm = null, pass = 0;
  let xfW = null; // world matrix used by the current transform (mesh.matrixWorld or the instance scratch)
  const xfNM = new Float64Array(9);
  // vrec: per-vertex record read by triangle setup, 8 floats: screen x y z(ndc) 1/w | front r g b | alpha
  function prepare(o, w, vp, v0, v1) {
    const geo = o.geometry, posA = geo.attributes.position, n = posA.count; ensure(n);
    let pa, ps, po, pk;
    if (isDeformed(o)) {
      const d = deformMesh(o); pa = d.pos; ps = 3; po = 0; pk = 1;
      xfNrm = d.nrm ? { arr: d.nrm, stride: 3, off: 0, scale: 1 } : null;
    } else {
      const P = attrView(posA); pa = P.arr; ps = P.stride; po = P.off; pk = P.scale;
      xfNrm = attrView(geo.attributes.normal);
    }
    normalMatInto(xfNM, w);
    xfMirror = w[0] * (w[5] * w[10] - w[6] * w[9]) - w[1] * (w[4] * w[10] - w[6] * w[8]) + w[2] * (w[4] * w[9] - w[5] * w[8]) < 0;
    xfW = w; xfV0 = v0; xfV1 = v1;
    const e = vp, zm = zMin, vr = vrec;
    for (let i = v0; i < v1; i++) {
      const j = i * ps + po, lx = pa[j] * pk, ly = pa[j + 1] * pk, lz = pa[j + 2] * pk;
      const wx = w[0] * lx + w[4] * ly + w[8] * lz + w[12], wy = w[1] * lx + w[5] * ly + w[9] * lz + w[13], wz = w[2] * lx + w[6] * ly + w[10] * lz + w[14];
      const i3 = i * 3; wpos[i3] = wx; wpos[i3 + 1] = wy; wpos[i3 + 2] = wz;
      const cx = e[0] * wx + e[4] * wy + e[8] * wz + e[12], cy = e[1] * wx + e[5] * wy + e[9] * wz + e[13];
      const cz = e[2] * wx + e[6] * wy + e[10] * wz + e[14], cw = e[3] * wx + e[7] * wy + e[11] * wz + e[15];
      const o4 = i * 4;
      clip[o4] = cx; clip[o4 + 1] = cy; clip[o4 + 2] = cz; clip[o4 + 3] = cw;
      const nearOut = cz < zm * cw;
      outc[i] = (cx < -cw ? 1 : 0) | (cx > cw ? 2 : 0) | (cy < -cw ? 4 : 0) | (cy > cw ? 8 : 0) | (nearOut ? 16 : 0) | (cz > cw ? 32 : 0);
      if (!nearOut) { const iw = 1 / cw, o8 = i * 8; vr[o8] = (cx * iw * 0.5 + 0.5) * W; vr[o8 + 1] = (0.5 - cy * iw * 0.5) * H; vr[o8 + 2] = cz * iw; vr[o8 + 3] = iw; }
    }
  }

  // per-pass (draw × material) shading state; vertices are shaded lazily when a visible triangle uses them
  let pM = null, pL = null, pCam = null, pFog = null, pCr = 1, pCg = 1, pCb = 1, pCv = null, pUv = null, pFlat = false, pTm = false, pExpo = 1;
  function beginPass(M, L, cam, fog, instanceColor, geo) {
    pass = (pass + 1) >>> 0 || 1;
    pM = M; pL = L; pCam = cam; pFog = M.fog && fog ? fog : null; pFlat = M.flat || !xfNrm;
    pCr = M.cr; pCg = M.cg; pCb = M.cb;
    if (instanceColor) { pCr *= instanceColor[0]; pCg *= instanceColor[1]; pCb *= instanceColor[2]; }
    pCv = M.vertexColors ? attrView(geo.attributes.color) : null; pUv = M.tex ? attrView(geo.attributes.uv) : null;
    pTm = state.toneMapping === 'aces'; pExpo = state.exposure;
  }
  /** Shade vertex i of the prepared mesh for the current pass: fog, albedo, alpha, uv and (smooth) colour. */
  function shadeV(i) {
    vstamp[i] = pass;
    const M = pM, Cv = pCv, Uv = pUv, fog = pFog, cam = pCam, textured = !!M.tex, nm = xfNM, side = M.side;
    const i3 = i * 3, wx = wpos[i3], wy = wpos[i3 + 1], wz = wpos[i3 + 2];
    const vx0 = cam[0] - wx, vy0 = cam[1] - wy, vz0 = cam[2] - wz, vd = Math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0) || 1;
    const f = fog ? fogFactor(fog, vd) : 0; vfog[i] = f;
    let ar = 1, ag = 1, ab = 1, aa = 1;
    if (Cv) { const j = i * Cv.stride + Cv.off, k = Cv.scale, a = Cv.arr; ar = a[j] * k; ag = a[j + 1] * k; ab = a[j + 2] * k; if (Cv.size === 4) aa = a[j + 3] * k; }
    vrec[i * 8 + 7] = M.opacity * aa;
    const r = pCr * ar, g = pCg * ag, b = pCb * ab;
    vcr[i3] = r; vcr[i3 + 1] = g; vcr[i3 + 2] = b;
    if (textured) {
      let u = 0, v = 0;
      if (Uv) { const j = i * Uv.stride + Uv.off; u = Uv.arr[j] * Uv.scale; v = Uv.arr[j + 1] * Uv.scale; }
      const uvm = M.uvm; vuv[i * 2] = uvm[0] * u + uvm[3] * v + uvm[6]; vuv[i * 2 + 1] = uvm[1] * u + uvm[4] * v + uvm[7];
    }
    if (pFlat) return; // lit per face in the triangle loop
    const Nv = xfNrm, j = i * Nv.stride + Nv.off, na = Nv.arr, nk = Nv.scale;
    const nx = na[j] * nk, ny = na[j + 1] * nk, nz = na[j + 2] * nk;
    let tx = nm[0] * nx + nm[3] * ny + nm[6] * nz, ty = nm[1] * nx + nm[4] * ny + nm[7] * nz, tz = nm[2] * nx + nm[5] * ny + nm[8] * nz;
    const nl = Math.sqrt(tx * tx + ty * ty + tz * tz) || 1; tx /= nl; ty /= nl; tz /= nl;
    if (side === 1) { tx = -tx; ty = -ty; tz = -tz; } // BackSide: three flips the normal (FLIP_SIDED)
    else if (side === 2) { tnrm[i3] = tx; tnrm[i3 + 1] = ty; tnrm[i3 + 2] = tz; }
    shadeVertex(pL, M, wx, wy, wz, tx, ty, tz, vx0 / vd, vy0 / vd, vz0 / vd, r, g, b, textured, pTm, pExpo, fog, f, vrec, i * 8 + 4, vspec, i3);
  }

  /** DoubleSide: shade the back-face colours of vertex i (normal negated, as three's faceDirection) on first use. */
  function shadeBack(i, L, M, cam, fog, textured, tm, expo) {
    if (bstamp[i] === pass) return; bstamp[i] = pass;
    const i3 = i * 3, wx = wpos[i3], wy = wpos[i3 + 1], wz = wpos[i3 + 2];
    const vx0 = cam[0] - wx, vy0 = cam[1] - wy, vz0 = cam[2] - wz, vd = Math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0) || 1;
    shadeVertex(L, M, wx, wy, wz, -tnrm[i3], -tnrm[i3 + 1], -tnrm[i3 + 2], vx0 / vd, vy0 / vd, vz0 / vd, vcr[i3], vcr[i3 + 1], vcr[i3 + 2], textured, tm, expo, fog, vfog[i], vcolB, i3, vspecB, i3);
  }

  // colour source of the current triangle: 0 front (vrec), 1 back (vcolB/vspecB), 2 flat (faceCol/faceSpec)
  const SRC_FRONT = 0, SRC_BACK = 1, SRC_FACE = 2;
  /** Rasterize triangle ranges (flat list of [start, end)) of the prepared, shaded mesh. */
  function rasterRanges(M, ranges, blend, L, cam, fog, index) {
    const flat = pFlat, textured = !!M.tex, tm = state.toneMapping === 'aces', expo = state.exposure, side = M.side, v0 = xfV0, span = xfV1 - xfV0;
    const vr = vrec, mirror = xfMirror, st = vstamp, ps = pass;
    fog = pFog;
    let drawn = 0;
    for (let r = 0; r < ranges.length; r += 2) {
      for (let t = ranges[r]; t < ranges[r + 1]; t++) {
        const i0 = index ? index[t * 3] : t * 3, i1 = index ? index[t * 3 + 1] : t * 3 + 1, i2 = index ? index[t * 3 + 2] : t * 3 + 2;
        if (!(((i0 - v0) >>> 0) < span && ((i1 - v0) >>> 0) < span && ((i2 - v0) >>> 0) < span)) continue; // index outside the transformed range
        const o0 = outc[i0], o1 = outc[i1], o2 = outc[i2];
        if (o0 & o1 & o2) continue; // all outside one clip plane
        const near = ((o0 | o1 | o2) & 16) === 0;
        let ccw;
        if (near) { // screen-space winding (y down: counter-clockwise has negative area)
          const a = i0 * 8, b = i1 * 8, c = i2 * 8;
          const area = (vr[b] - vr[a]) * (vr[c + 1] - vr[a + 1]) - (vr[c] - vr[a]) * (vr[b + 1] - vr[a + 1]);
          if (!(area > 0 || area < 0)) continue;
          ccw = area < 0;
        } else {
          // clip-space (x, y, w) determinant: > 0 is counter-clockwise; the part in front of the near plane keeps the sign
          const A = i0 * 4, Bq = i1 * 4, Cq = i2 * 4;
          const det = clip[A] * (clip[Bq + 1] * clip[Cq + 3] - clip[Cq + 1] * clip[Bq + 3]) - clip[A + 1] * (clip[Bq] * clip[Cq + 3] - clip[Cq] * clip[Bq + 3]) + clip[A + 3] * (clip[Bq] * clip[Cq + 1] - clip[Cq] * clip[Bq + 1]);
          if (!(det > 0 || det < 0)) continue;
          ccw = det > 0;
        }
        const front = ccw !== mirror; // mirrored transforms flip the front face, as in three
        if ((side === 0 && !front) || (side === 1 && front)) continue;
        drawn++;
        if (st[i0] !== ps) shadeV(i0); if (st[i1] !== ps) shadeV(i1); if (st[i2] !== ps) shadeV(i2);
        let src = SRC_FRONT;
        if (flat) { shadeFace(L, M, cam, fog, i0, i1, i2, textured, tm, expo, ccw ? 1 : -1); src = SRC_FACE; }
        else if (side === 2 && !front) {
          shadeBack(i0, L, M, cam, fog, textured, tm, expo); shadeBack(i1, L, M, cam, fog, textured, tm, expo); shadeBack(i2, L, M, cam, fog, textured, tm, expo);
          src = SRC_BACK;
        }
        if (near) {
          // fast path: screen coords precomputed per vertex
          loadScreen(0, i0, 0, src, textured); loadScreen(STRIDE, i1, 1, src, textured); loadScreen(2 * STRIDE, i2, 2, src, textured);
          rasterTri(M, blend);
        } else clipAndRaster(M, blend, i0, i1, i2, src, textured);
      }
    }
    stats.triangles += drawn;
  }

  // per-face colours for flat shading (3 corners)
  const faceCol = new Float32Array(9), faceSpec = new Float32Array(9);
  function loadScreen(o, i, k, src, textured) {
    const i8 = i * 8, vr = vrec, iw = vr[i8 + 3];
    sv[o] = vr[i8]; sv[o + 1] = vr[i8 + 1]; sv[o + 2] = vr[i8 + 2]; sv[o + 3] = iw;
    if (src === SRC_FRONT) { sv[o + 4] = vr[i8 + 4] * iw; sv[o + 5] = vr[i8 + 5] * iw; sv[o + 6] = vr[i8 + 6] * iw; }
    else { const c = src === SRC_BACK ? vcolB : faceCol, ci = src === SRC_BACK ? i * 3 : k * 3; sv[o + 4] = c[ci] * iw; sv[o + 5] = c[ci + 1] * iw; sv[o + 6] = c[ci + 2] * iw; }
    sv[o + 7] = vr[i8 + 7] * iw;
    if (textured) {
      sv[o + 8] = vuv[i * 2] * iw; sv[o + 9] = vuv[i * 2 + 1] * iw; sv[o + 10] = vfog[i] * iw;
      const s = src === SRC_FACE ? faceSpec : src === SRC_BACK ? vspecB : vspec, si = src === SRC_FACE ? k * 3 : i * 3;
      sv[o + 11] = s[si] * iw; sv[o + 12] = s[si + 1] * iw; sv[o + 13] = s[si + 2] * iw;
    }
  }

  /** Flat shading: the face normal, turned towards the viewer as three's derivative normal is. */
  function shadeFace(L, M, cam, fog, i0, i1, i2, textured, tm, expo, sign) {
    const a = i0 * 3, b = i1 * 3, c = i2 * 3;
    const ux = wpos[b] - wpos[a], uy = wpos[b + 1] - wpos[a + 1], uz = wpos[b + 2] - wpos[a + 2];
    const vx = wpos[c] - wpos[a], vy = wpos[c + 1] - wpos[a + 1], vz = wpos[c + 2] - wpos[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const nl = (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1) * sign; nx /= nl; ny /= nl; nz /= nl;
    for (let k = 0; k < 3; k++) {
      const i = k === 0 ? i0 : k === 1 ? i1 : i2, o = i * 3;
      const vx0 = cam[0] - wpos[o], vy0 = cam[1] - wpos[o + 1], vz0 = cam[2] - wpos[o + 2], vd = Math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0) || 1;
      shadeVertex(L, M, wpos[o], wpos[o + 1], wpos[o + 2], nx, ny, nz, vx0 / vd, vy0 / vd, vz0 / vd, vcr[o], vcr[o + 1], vcr[o + 2], textured, tm, expo, fog, vfog[i], faceCol, k * 3, faceSpec, k * 3);
    }
  }

  /** Slow path for triangles crossing the near plane: clip in homogeneous space, fan, project. */
  function clipAndRaster(M, blend, i0, i1, i2, src, textured) {
    for (let k = 0; k < 3; k++) {
      const i = k === 0 ? i0 : k === 1 ? i1 : i2, o = k * STRIDE, i4 = i * 4;
      polyA[o] = clip[i4]; polyA[o + 1] = clip[i4 + 1]; polyA[o + 2] = clip[i4 + 2]; polyA[o + 3] = clip[i4 + 3];
      const c = src === SRC_FRONT ? vrec : src === SRC_BACK ? vcolB : faceCol, ci = src === SRC_FRONT ? i * 8 + 4 : src === SRC_BACK ? i * 3 : k * 3;
      polyA[o + 4] = c[ci]; polyA[o + 5] = c[ci + 1]; polyA[o + 6] = c[ci + 2]; polyA[o + 7] = vrec[i * 8 + 7];
      polyA[o + 8] = vuv[i * 2]; polyA[o + 9] = vuv[i * 2 + 1]; polyA[o + 10] = vfog[i];
      const s = src === SRC_FACE ? faceSpec : src === SRC_BACK ? vspecB : vspec, si = src === SRC_FACE ? k * 3 : i * 3;
      polyA[o + 11] = s[si]; polyA[o + 12] = s[si + 1]; polyA[o + 13] = s[si + 2];
    }
    const n = clipNear(polyA, 3, polyB); if (n < 3) return;
    for (let k = 0; k < n; k++) {
      const o = k * STRIDE, iw = 1 / polyB[o + 3];
      polyB[o] = (polyB[o] * iw * 0.5 + 0.5) * W; polyB[o + 1] = (0.5 - polyB[o + 1] * iw * 0.5) * H; polyB[o + 2] *= iw; polyB[o + 3] = iw;
      for (let j = 4; j < STRIDE; j++) polyB[o + j] *= iw;
    }
    for (let k = 1; k + 1 < n; k++) {
      for (let j = 0; j < STRIDE; j++) { sv[j] = polyB[j]; sv[STRIDE + j] = polyB[k * STRIDE + j]; sv[2 * STRIDE + j] = polyB[(k + 1) * STRIDE + j]; }
      rasterTri(M, blend);
    }
  }

  /**
   * Shade one vertex into outCol[oc..oc+2] / outSpec[os..os+2]. Untextured: display-space colour (fog, tone map,
   * sRGB encode). Textured: linear diffuse (albedo included) and linear spec + emissive, so the rasterizer can do
   * diffuse · texel + spec per pixel.
   */
  function shadeVertex(L, M, wx, wy, wz, nx, ny, nz, vx, vy, vz, cr, cg, cb, textured, tm, expo, fog, f, outCol, oc, outSpec, os) {
    if (M.unlit) { M.dr = cr; M.dg = cg; M.db = cb; }
    else { const k = M.k; M.dr = cr * k; M.dg = cg * k; M.db = cb * k; }
    shade(L, wx, wy, wz, nx, ny, nz, vx, vy, vz, M);
    if (textured) { outCol[oc] = tmp3[0]; outCol[oc + 1] = tmp3[1]; outCol[oc + 2] = tmp3[2]; outSpec[os] = tmpS[0]; outSpec[os + 1] = tmpS[1]; outSpec[os + 2] = tmpS[2]; return; }
    let r = tmp3[0] + tmpS[0], g = tmp3[1] + tmpS[1], b = tmp3[2] + tmpS[2];
    if (fog && f > 0) { r += (fog.color.r - r) * f; g += (fog.color.g - g) * f; b += (fog.color.b - b) * f; }
    if (tm) { aces(r, g, b, expo, tmp3, 0); r = tmp3[0]; g = tmp3[1]; b = tmp3[2]; }
    outCol[oc] = enc(r) / 255; outCol[oc + 1] = enc(g) / 255; outCol[oc + 2] = enc(b) / 255;
  }

  function selectLights(L, sp) {
    L.point.length = 0; L.spot.length = 0;
    for (const p of L.pointAll) if (reaches(p, sp)) L.point.push(p);
    for (const p of L.spotAll) if (reaches(p, sp)) L.spot.push(p);
  }
  const reaches = (p, sp) => { if (!sp || !(p.dist > 0)) return true; const dx = p.p[0] - sp[0], dy = p.p[1] - sp[1], dz = p.p[2] - sp[2], R = p.dist + sp[3]; return dx * dx + dy * dy + dz * dz < R * R; };

  function drawItem(item, L, vp, cam, fog, frustum) {
    const { o, m } = item, geo = o.geometry;
    if (!geo.attributes.position) return;
    const M = matParams(m); stats.meshes++;
    const blend = M.transparent && (M.opacity < 1 || M.vertexColors);
    const index = geo.index ? geo.index.array : null;
    forEachDraw(o, m, frustum, (key, w, ic, v0, v1, ranges, sp) => {
      if (key === null || xfObj !== key || xfFrame !== frameNo) {
        prepare(o, w, vp, v0, v1); stats.vertices += v1 - v0;
        xfObj = key; xfFrame = frameNo;
      }
      selectLights(L, sp);
      beginPass(M, L, cam, fog, ic, geo);
      rasterRanges(M, ranges, blend, L, cam, fog, index);
    });
  }

  /**
   * Render `scene` from `camera`. Returns the RGBA8 sRGB buffer (row 0 = top).
   * @returns {Uint8ClampedArray}
   */
  function render(scene, camera) {
    const t0 = performance.now();
    stats.meshes = stats.vertices = stats.triangles = 0; frameNo++; xfObj = null;
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera.parent === null && camera.matrixWorldAutoUpdate !== false) camera.updateMatrixWorld();
    zMin = camera.coordinateSystem === WEBGPU_CS ? 0 : -1;
    const vp = mul4into(new Float64Array(16), camera.projectionMatrix.elements, camera.matrixWorldInverse.elements);
    const ce = camera.matrixWorld.elements, cam = [ce[12], ce[13], ce[14]];
    // background
    const bg = scene.background && scene.background.isColor ? scene.background : null;
    let bgPx = 0xff000000;
    if (bg) {
      // three applies tone mapping to a colour background only via the output pass; render targets skip it
      bgPx = 0xff000000 | (enc(bg.b) << 16) | (enc(bg.g) << 8) | enc(bg.r);
    }
    color32.fill(bgPx); depth.fill(Infinity);
    const fog = scene.fog || null;
    curFogColor = fog ? fog.color : null;
    const L = gatherLights(scene);
    const frustum = makeFrustum(vp, zMin);
    const opaque = [], transparent = [];
    scene.traverseVisible((o) => {
      if (!o.isMesh) return;
      if (o.layers && camera.layers && !o.layers.test(camera.layers)) return;
      if (o.frustumCulled && !o.isInstancedMesh && !o.isBatchedMesh && !o.isSkinnedMesh && !sphereVisible(o.geometry, o.matrixWorld.elements, frustum)) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (let i = 0; i < mats.length; i++) {
        const m = mats[i];
        if (!m || m.visible === false || mats.indexOf(m) !== i) continue; // a material listed twice draws its groups once
        const item = { o, m, z: 0 };
        if (m.transparent) {
          const e = o.matrixWorld.elements; item.z = -(vp[2] * e[12] + vp[6] * e[13] + vp[10] * e[14] + vp[14]);
          transparent.push(item);
        } else opaque.push(item);
      }
    });
    transparent.sort((a, b) => a.z - b.z);
    for (let i = 0; i < opaque.length; i++) drawItem(opaque[i], L, vp, cam, fog, frustum);
    for (let i = 0; i < transparent.length; i++) drawItem(transparent[i], L, vp, cam, fog, frustum);
    stats.ms = performance.now() - t0;
    return color;
  }

  return { render, color, depth, width: W, height: H, stats, state };
}

const IDENT = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const TMP16A = new Float64Array(16), TMP16B = new Float64Array(16);
/** o = a · b (column-major 4x4); o must not alias a or b. Returns o. */
export function mul4into(o, a, b) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    o[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    o[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    o[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    o[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return o;
}
function normalMatInto(o, m) { // inverse-transpose of the upper 3x3, column-major
  const a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C || 1, k = 1 / det;
  o[0] = A * k; o[1] = B * k; o[2] = C * k; o[3] = -(b * i - c * h) * k; o[4] = (a * i - c * g) * k; o[5] = -(a * h - b * g) * k;
  o[6] = (b * f - c * e) * k; o[7] = -(a * f - c * d) * k; o[8] = (a * e - b * d) * k;
  return o;
}
