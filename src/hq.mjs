// hq: a deferred, per-pixel CPU renderer for three.js scenes (plain JS, no deps).
//
// Pass 1  shadow maps: depth from each shadow-casting directional/spot light (light.shadow.camera)
// Pass 2  G-buffer: rasterize opaque meshes once with perspective-correct normals/uvs/vertex colours, sample all
//         material maps there (map, normalMap, roughnessMap, metalnessMap, aoMap, emissiveMap, alphaMap +
//         alphaTest), write depth + normal + albedo + roughness/metalness/ao + material id (+ emissive)
// Pass 3  shading: every covered pixel shaded once with three's physical model: direct lights (+ PCF shadows),
//         hemisphere/ambient/light probes, image-based lighting from scene.environment (SH irradiance +
//         prefiltered radiance, split-sum DFG + multi-scattering as in three), clearcoat, fog. Empty pixels get
//         the background (colour, equirect/cube texture with blurriness/intensity/rotation, or 2D texture).
// Pass 4  forward: transparent and transmissive meshes, shaded per pixel and blended in linear HDR, back to
//         front; transmission samples the opaque HDR image through a refracted ray (three's screen-space
//         approach). Lines, line segments and points are drawn here too (helpers!).
// Output  tone mapping (none | aces | agx-ish reinhard | neutral) + sRGB encode.
//
// Not modelled: TSL node graphs (colorNode etc. fall back to the classic properties), point-light shadows,
// RectAreaLight (approximated as a point light), sheen, iridescence, anisotropy, dispersion, clipping planes,
// post-processing, BatchedMesh (skipped). See docs/FEATURES.md.
import { getSampler, uvTransform, getEnvironment, SRGB_TO_LINEAR } from './texture.mjs';

const INV_PI = 1 / Math.PI;
const ENC_N = 4096, ENC = new Uint8Array(ENC_N + 1);
for (let i = 0; i <= ENC_N; i++) { const v = i / ENC_N; ENC[i] = Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)); }
const enc = (v) => ENC[v <= 0 ? 0 : v >= 1 ? ENC_N : (v * ENC_N + 0.5) | 0];
const WEBGPU_CS = 2001;

function tonemap(mode, exposure, r, g, b, out) {
  r *= exposure; g *= exposure; b *= exposure;
  if (mode === 'aces') {
    const k = 1 / 0.6; r *= k; g *= k; b *= k;
    let x = 0.59719 * r + 0.35458 * g + 0.04823 * b, y = 0.07600 * r + 0.90834 * g + 0.01566 * b, z = 0.02840 * r + 0.13383 * g + 0.83777 * b;
    x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081);
    y = (y * (y + 0.0245786) - 0.000090537) / (y * (0.983729 * y + 0.4329510) + 0.238081);
    z = (z * (z + 0.0245786) - 0.000090537) / (z * (0.983729 * z + 0.4329510) + 0.238081);
    out[0] = 1.60475 * x - 0.53108 * y - 0.07367 * z; out[1] = -0.10208 * x + 1.10813 * y - 0.00605 * z; out[2] = -0.00327 * x - 0.07276 * y + 1.07602 * z; return;
  }
  if (mode === 'reinhard') { out[0] = r / (1 + r); out[1] = g / (1 + g); out[2] = b / (1 + b); return; }
  if (mode === 'neutral') { // three's NeutralToneMapping (Khronos PBR neutral)
    const startC = 0.8 - 0.04, desat = 0.15, x = Math.min(r, g, b), off = x < 0.08 ? x - 6.25 * x * x : 0.04;
    r -= off; g -= off; b -= off; const peak = Math.max(r, g, b);
    if (peak >= startC) { const d = 1 - startC, np = 1 - d * d / (peak + d - startC), s = np / peak; r *= s; g *= s; b *= s; const gg = 1 - 1 / (desat * (peak - np) + 1); r += (np - r) * gg; g += (np - g) * gg; b += (np - b) * gg; }
  }
  out[0] = r; out[1] = g; out[2] = b;
}

function mul4(a, b, o = new Float64Array(16)) {
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
}
function inv4(m) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  return new Float64Array([(a11 * b11 - a12 * b10 + a13 * b09) * det, (a02 * b10 - a01 * b11 - a03 * b09) * det, (a31 * b05 - a32 * b04 + a33 * b03) * det, (a22 * b04 - a21 * b05 - a23 * b03) * det,
    (a12 * b08 - a10 * b11 - a13 * b07) * det, (a00 * b11 - a02 * b08 + a03 * b07) * det, (a32 * b02 - a30 * b05 - a33 * b01) * det, (a20 * b05 - a22 * b02 + a23 * b01) * det,
    (a10 * b10 - a11 * b08 + a13 * b06) * det, (a01 * b08 - a00 * b10 - a03 * b06) * det, (a30 * b04 - a31 * b02 + a33 * b00) * det, (a21 * b02 - a20 * b04 - a23 * b00) * det,
    (a11 * b07 - a10 * b09 - a12 * b06) * det, (a00 * b09 - a01 * b07 + a02 * b06) * det, (a31 * b01 - a30 * b03 - a32 * b00) * det, (a20 * b03 - a21 * b01 + a22 * b00) * det]);
}
function normalMat(m) {
  const a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C || 1, k = 1 / det;
  return [A * k, B * k, C * k, -(b * i - c * h) * k, (a * i - c * g) * k, -(a * h - b * g) * k, (b * f - c * e) * k, -(a * f - c * d) * k, (a * e - b * d) * k];
}
function rotFromEuler(e) { // three Euler (any order) -> column-major 3x3, via the object's own Matrix4 if available
  if (!e) return null;
  if (e.x === 0 && e.y === 0 && e.z === 0) return null;
  const cx = Math.cos(e.x), sx = Math.sin(e.x), cy = Math.cos(e.y), sy = Math.sin(e.y), cz = Math.cos(e.z), sz = Math.sin(e.z);
  // XYZ order (three's default)
  return [cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz, -cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz, sy, -sx * cy, cx * cy];
}

/** Attribute view: typed array + stride/offset/normalisation scale, for fast reads. */
function view(attr) {
  if (!attr) return null;
  const inter = attr.isInterleavedBufferAttribute, arr = inter ? attr.data.array : attr.array;
  let scale = 1;
  if (attr.normalized) scale = arr instanceof Uint8Array ? 1 / 255 : arr instanceof Uint16Array ? 1 / 65535 : arr instanceof Int8Array ? 1 / 127 : arr instanceof Int16Array ? 1 / 32767 : 1;
  return { arr, stride: inter ? attr.data.stride : attr.itemSize, off: inter ? attr.offset : 0, scale, size: attr.itemSize };
}

// per-vertex attribute layout for raster (perspective-divided by w at setup):
// 0 sx 1 sy 2 z 3 1/w | 4 nx 5 ny 6 nz | 7 u 8 v | 9 u1 10 v1 | 11 r 12 g 13 b 14 a | 15 wx 16 wy 17 wz
const VS = 18, NATTR = 14; // attributes 4..17 are interpolated perspective-correctly

export function createHQRenderer(opts) {
  const W = opts.width | 0, H = opts.height | 0, N = W * H;
  // points: 'webgpu' draws 1px points like three's WebGPURenderer (PointsMaterial.size is ignored there);
  // 'webgl' honours size / sizeAttenuation like WebGLRenderer.
  const state = { toneMapping: opts.toneMapping ?? 'none', exposure: opts.exposure ?? 1, shadows: opts.shadows ?? true, shadowMax: opts.shadowMax ?? 1024, points: opts.points ?? 'webgpu' };
  // G-buffer
  const depth = new Float32Array(N), gN = new Float32Array(N * 3), gA = new Float32Array(N * 3), gR = new Float32Array(N * 3), gM = new Uint16Array(N);
  let gE = null; // emissive, allocated when a material emits
  const hdr = new Float32Array(N * 3); // shaded linear HDR
  const out8 = new Uint8ClampedArray(N * 4);
  const stats = { meshes: 0, triangles: 0, ms: 0, passes: {} };

  // ---------------------------------------------------------------- material table
  let mats = [];
  function materialEntry(m, instanceColor) {
    const c = m.color ?? { r: 1, g: 1, b: 1 };
    const tex = (t) => { const s = getSampler(t); return s ? { s, m: uvTransform(t), ch: t.channel ?? 0 } : null; };
    const metal = m.metalness ?? 0;
    const e = {
      m, idx: mats.length,
      kind: m.isMeshBasicMaterial || m.isMeshBasicNodeMaterial || m.isLineBasicMaterial || m.isPointsMaterial || m.isSpriteMaterial ? 'unlit'
        : m.isMeshNormalMaterial ? 'normal' : m.isMeshMatcapMaterial ? 'matcap' : m.isMeshLambertMaterial || m.isMeshLambertNodeMaterial ? 'lambert'
        : m.isMeshPhongMaterial || m.isMeshPhongNodeMaterial ? 'phong' : m.isMeshToonMaterial || m.isMeshToonNodeMaterial ? 'toon'
        : m.isMeshDepthMaterial ? 'depth' : 'physical',
      cr: c.r * (instanceColor ? instanceColor[0] : 1), cg: c.g * (instanceColor ? instanceColor[1] : 1), cb: c.b * (instanceColor ? instanceColor[2] : 1),
      opacity: m.opacity ?? 1, alphaTest: m.alphaTest ?? 0, transparent: !!m.transparent,
      rough: m.roughness ?? (m.shininess !== undefined ? Math.sqrt(2 / (m.shininess + 2)) : 1), metal,
      em: m.emissive ? [m.emissive.r * (m.emissiveIntensity ?? 1), m.emissive.g * (m.emissiveIntensity ?? 1), m.emissive.b * (m.emissiveIntensity ?? 1)] : null,
      map: tex(m.map), normalMap: tex(m.normalMap), roughMap: tex(m.roughnessMap), metalMap: tex(m.metalnessMap), aoMap: tex(m.aoMap), emMap: tex(m.emissiveMap), alphaMap: tex(m.alphaMap),
      matcap: tex(m.matcap), aoInt: m.aoMapIntensity ?? 1, normalScale: m.normalScale ? [m.normalScale.x, m.normalScale.y] : [1, 1],
      vcol: !!m.vertexColors, side: m.side ?? 0, flat: !!m.flatShading, fog: m.fog !== false,
      depthTest: m.depthTest !== false, depthWrite: m.depthWrite !== false, colorWrite: m.colorWrite !== false,
      envMap: m.envMap ?? null, envInt: m.envMapIntensity ?? 1, envRot: rotFromEuler(m.envMapRotation),
      // physical extras
      ior: m.ior ?? 1.5, specInt: m.specularIntensity ?? 1, specColor: m.specularColor ? [m.specularColor.r, m.specularColor.g, m.specularColor.b] : [1, 1, 1],
      specularPhong: m.specular ? [m.specular.r, m.specular.g, m.specular.b] : null,
      clearcoat: m.clearcoat ?? 0, ccRough: m.clearcoatRoughness ?? 0,
      transmission: m.transmission ?? 0, thickness: m.thickness ?? 0, attColor: m.attenuationColor ? [m.attenuationColor.r, m.attenuationColor.g, m.attenuationColor.b] : [1, 1, 1], attDist: m.attenuationDistance ?? Infinity,
      wireframe: !!m.wireframe,
    };
    if (e.em && (e.em[0] || e.em[1] || e.em[2]) || e.emMap) { if (!gE) gE = new Float32Array(N * 3); }
    mats.push(e);
    return e;
  }

  // ---------------------------------------------------------------- lights & shadows
  function gatherLights(scene) {
    const L = { amb: [0, 0, 0], hemi: [], dir: [], point: [], spot: [], probes: [] };
    scene.traverseVisible((o) => {
      if (!o.isLight) return;
      const c = o.color, I = o.intensity, e = o.matrixWorld.elements;
      const unit = (x, y, z) => { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; };
      if (o.isAmbientLight) { L.amb[0] += c.r * I; L.amb[1] += c.g * I; L.amb[2] += c.b * I; }
      else if (o.isLightProbe) L.probes.push(o);
      else if (o.isHemisphereLight) L.hemi.push({ d: unit(e[12], e[13], e[14]), sky: [c.r * I, c.g * I, c.b * I], gnd: [o.groundColor.r * I, o.groundColor.g * I, o.groundColor.b * I] });
      else if (o.isDirectionalLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; L.dir.push({ d: unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), c: [c.r * I, c.g * I, c.b * I], shadow: shadowFor(o) }); }
      else if (o.isSpotLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; L.spot.push({ p: [e[12], e[13], e[14]], c: [c.r * I, c.g * I, c.b * I], dist: o.distance, decay: o.decay, d: unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), co: Math.cos(o.angle), ci: Math.cos(o.angle * (1 - o.penumbra)), shadow: shadowFor(o) }); }
      else if (o.isPointLight) L.point.push({ p: [e[12], e[13], e[14]], c: [c.r * I, c.g * I, c.b * I], dist: o.distance, decay: o.decay });
      else if (o.isRectAreaLight) { const k = o.width * o.height; L.point.push({ p: [e[12], e[13], e[14]], c: [c.r * I * k, c.g * I * k, c.b * I * k], dist: 0, decay: 2 }); }
    });
    return L;
  }

  let shadowCasters = [];
  function shadowFor(light) {
    if (!state.shadows || !light.castShadow || !light.shadow) return null;
    const sh = light.shadow;
    if (sh.updateMatrices) sh.updateMatrices(light); else { sh.camera.updateMatrixWorld(); }
    const cam = sh.camera; cam.updateProjectionMatrix?.();
    const size = Math.min(state.shadowMax, sh.mapSize?.x ?? 512);
    const vp = mul4(cam.projectionMatrix.elements, cam.matrixWorldInverse.elements);
    const zMin = cam.coordinateSystem === WEBGPU_CS ? 0 : -1;
    const map = new Float32Array(size * size).fill(Infinity);
    for (const { o, geoN } of shadowCasters) rasterDepthOnly(o, vp, map, size, zMin);
    // world-space size of one shadow texel (ortho: constant; perspective: per unit distance), for normal-offset bias
    const texelWorld = cam.isOrthographicCamera ? (cam.right - cam.left) / cam.zoom / size : 2 * Math.tan((cam.fov ?? 50) * Math.PI / 360) / size;
    const e = light.matrixWorld.elements;
    return { vp, map, size, bias: sh.bias ?? 0, normalBias: sh.normalBias ?? 0, texelWorld, zMin, persp: !cam.isOrthographicCamera, radius: sh.radius ?? 1, lp: [e[12], e[13], e[14]] };
  }

  function rasterDepthOnly(o, vp, map, S, zMin) {
    const geo = o.geometry, P = view(geo.attributes.position); if (!P) return;
    const mats = o.isInstancedMesh ? instanceMatrices(o) : [o.matrixWorld.elements];
    const idx = geo.index ? geo.index.array : null, n = geo.attributes.position.count;
    const tris = idx ? idx.length / 3 : n / 3;
    const sx = new Float32Array(n), sy = new Float32Array(n), sz = new Float32Array(n), ok = new Uint8Array(n);
    for (const w of mats) {
      const m = mul4(vp, w);
      for (let i = 0; i < n; i++) {
        const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale;
        const cx = m[0] * x + m[4] * y + m[8] * z + m[12], cy = m[1] * x + m[5] * y + m[9] * z + m[13], cz = m[2] * x + m[6] * y + m[10] * z + m[14], cw = m[3] * x + m[7] * y + m[11] * z + m[15];
        ok[i] = cw > 1e-6 && cz >= zMin * cw ? 1 : 0;
        const iw = 1 / cw; sx[i] = (cx * iw * 0.5 + 0.5) * S; sy[i] = (cy * iw * 0.5 + 0.5) * S; sz[i] = cz * iw;
      }
      for (let t = 0; t < tris; t++) {
        const a = idx ? idx[t * 3] : t * 3, b = idx ? idx[t * 3 + 1] : t * 3 + 1, c = idx ? idx[t * 3 + 2] : t * 3 + 2;
        if (!(ok[a] && ok[b] && ok[c])) continue;
        triDepth(sx[a], sy[a], sz[a], sx[b], sy[b], sz[b], sx[c], sy[c], sz[c], map, S);
      }
    }
  }
  function triDepth(ax, ay, az, bx, by, bz, cx, cy, cz, map, S) {
    let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if (!area) return;
    if (area < 0) { let t = bx; bx = cx; cx = t; t = by; by = cy; cy = t; t = bz; bz = cz; cz = t; area = -area; }
    const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5)), x1 = Math.min(S - 1, Math.floor(Math.max(ax, bx, cx) - 0.5));
    const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5)), y1 = Math.min(S - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
    if (x0 > x1 || y0 > y1) return;
    const inv = 1 / area;
    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5;
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5;
        const w0 = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) * inv, w1 = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) * inv, w2 = 1 - w0 - w1;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        const z = az * w0 + bz * w1 + cz * w2, i = y * S + x;
        if (z < map[i]) map[i] = z;
      }
    }
  }
  /** 0 = fully shadowed, 1 = lit. PCF over a (2r+1)^2 kernel. */
  function shadowFactor(s, px, py, pz, nx, ny, nz) {
    // normal offset: 1.5 shadow texels (plus three's normalBias, in world units) along the surface normal
    const texel = s.persp ? s.texelWorld * Math.hypot(px - s.lp[0], py - s.lp[1], pz - s.lp[2]) : s.texelWorld;
    const nb = 1.5 * texel + s.normalBias;
    const x = px + nx * nb, y = py + ny * nb, z = pz + nz * nb, m = s.vp;
    const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (cw <= 0) return 1;
    const u = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / cw * 0.5 + 0.5) * s.size, v = ((m[1] * x + m[5] * y + m[9] * z + m[13]) / cw * 0.5 + 0.5) * s.size;
    const d = (m[2] * x + m[6] * y + m[10] * z + m[14]) / cw + s.bias * 2; // NDC z spans 2 where three's shadow coords span 1
    if (u < 0 || v < 0 || u >= s.size || v >= s.size || d > 1) return 1;
    let lit = 0, n = 0; const r = 1;
    for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) {
      const xi = Math.min(s.size - 1, Math.max(0, (u | 0) + i)), yi = Math.min(s.size - 1, Math.max(0, (v | 0) + j));
      lit += d <= s.map[yi * s.size + xi] ? 1 : 0; n++;
    }
    return lit / n;
  }

  function instanceMatrices(o) {
    const out = [], im = o.instanceMatrix.array, w = o.matrixWorld.elements, t = new Float64Array(16);
    for (let k = 0; k < o.count; k++) { for (let j = 0; j < 16; j++) t[j] = im[k * 16 + j]; out.push(mul4(w, t)); }
    return out;
  }

  // ---------------------------------------------------------------- geometry stage
  let vcap = 0, VB = null;
  const ensure = (n) => { if (n > vcap) { vcap = Math.max(n, vcap * 2, 4096); VB = new Float32Array(vcap * VS); } };
  let VP, zMin, camPos, fog;

  /** Transform one mesh (or instance) into VB; returns per-vertex 'inside near plane' flags via VB[2] semantics. */
  function vertexStage(o, w, mat) {
    const geo = o.geometry, posA = geo.attributes.position, n = posA.count;
    ensure(n);
    const P = view(posA), Nv = view(geo.attributes.normal), U0 = view(geo.attributes.uv), U1 = view(geo.attributes.uv1 ?? geo.attributes.uv2);
    const Cv = mat.vcol ? view(geo.attributes.color) : null;
    const nm = normalMat(w), m = mul4(VP, w);
    const skin = o.isSkinnedMesh || (geo.morphAttributes?.position && o.morphTargetInfluences?.some((x) => x));
    const tmpV = skin ? new o.position.constructor() : null;
    for (let i = 0; i < n; i++) {
      let x, y, z;
      if (skin) { o.getVertexPosition(i, tmpV); x = tmpV.x; y = tmpV.y; z = tmpV.z; }
      else { const j = i * P.stride + P.off; x = P.arr[j] * P.scale; y = P.arr[j + 1] * P.scale; z = P.arr[j + 2] * P.scale; }
      const b = i * VS;
      const cx = m[0] * x + m[4] * y + m[8] * z + m[12], cy = m[1] * x + m[5] * y + m[9] * z + m[13], cz = m[2] * x + m[6] * y + m[10] * z + m[14], cw = m[3] * x + m[7] * y + m[11] * z + m[15];
      VB[b] = cx; VB[b + 1] = cy; VB[b + 2] = cz; VB[b + 3] = cw; // clip space; divided at triangle setup
      VB[b + 15] = w[0] * x + w[4] * y + w[8] * z + w[12]; VB[b + 16] = w[1] * x + w[5] * y + w[9] * z + w[13]; VB[b + 17] = w[2] * x + w[6] * y + w[10] * z + w[14];
      if (Nv) {
        const j = i * Nv.stride + Nv.off, a = Nv.arr, k = Nv.scale, nx = a[j] * k, ny = a[j + 1] * k, nz = a[j + 2] * k;
        let tx = nm[0] * nx + nm[3] * ny + nm[6] * nz, ty = nm[1] * nx + nm[4] * ny + nm[7] * nz, tz = nm[2] * nx + nm[5] * ny + nm[8] * nz;
        const l = Math.hypot(tx, ty, tz) || 1; VB[b + 4] = tx / l; VB[b + 5] = ty / l; VB[b + 6] = tz / l;
      } else { VB[b + 4] = 0; VB[b + 5] = 1; VB[b + 6] = 0; }
      if (U0) { const j = i * U0.stride + U0.off; VB[b + 7] = U0.arr[j] * U0.scale; VB[b + 8] = U0.arr[j + 1] * U0.scale; } else { VB[b + 7] = VB[b + 8] = 0; }
      if (U1) { const j = i * U1.stride + U1.off; VB[b + 9] = U1.arr[j] * U1.scale; VB[b + 10] = U1.arr[j + 1] * U1.scale; } else { VB[b + 9] = VB[b + 7]; VB[b + 10] = VB[b + 8]; }
      if (Cv) { const j = i * Cv.stride + Cv.off, a = Cv.arr, k = Cv.scale; VB[b + 11] = a[j] * k; VB[b + 12] = a[j + 1] * k; VB[b + 13] = a[j + 2] * k; VB[b + 14] = Cv.size === 4 ? a[j + 3] * k : 1; }
      else { VB[b + 11] = VB[b + 12] = VB[b + 13] = VB[b + 14] = 1; }
    }
    return n;
  }

  // triangle scratch (3 verts, then up to 9 after near clipping)
  const TA = new Float64Array(9 * VS), TB = new Float64Array(9 * VS), TV = new Float64Array(3 * VS);
  function clipNear(inp, n, out) {
    let m = 0;
    for (let i = 0; i < n; i++) {
      const a = i * VS, b = ((i + 1) % n) * VS;
      const da = inp[a + 2] - zMin * inp[a + 3], db = inp[b + 2] - zMin * inp[b + 3];
      if (da >= 0) { for (let k = 0; k < VS; k++) out[m * VS + k] = inp[a + k]; m++; }
      if ((da >= 0) !== (db >= 0)) { const t = da / (da - db); for (let k = 0; k < VS; k++) out[m * VS + k] = inp[a + k] + (inp[b + k] - inp[a + k]) * t; m++; }
    }
    return m;
  }

  /**
   * Assemble every triangle of the mesh: cull/clip, then call `raster(TV, front)` with screen-space vertices
   * whose attributes 4..17 are pre-multiplied by 1/w.
   */
  function forEachTriangle(o, mat, raster) {
    const geo = o.geometry, n = geo.attributes.position.count, index = geo.index ? geo.index.array : null;
    const triCount = index ? (geo.index.count / 3) | 0 : (n / 3) | 0;
    let ranges = [[0, triCount]];
    if (Array.isArray(o.material) && geo.groups.length) ranges = geo.groups.filter((g) => o.material[g.materialIndex] === mat.m).map((g) => [(g.start / 3) | 0, Math.min(triCount, ((g.start + g.count) / 3) | 0)]);
    const dr = geo.drawRange;
    let drawn = 0;
    for (let [a, b] of ranges) {
      a = Math.max(a, (dr.start / 3) | 0); if (dr.count !== Infinity) b = Math.min(b, ((dr.start + dr.count) / 3) | 0);
      for (let t = a; t < b; t++) {
        const i0 = index ? index[t * 3] : t * 3, i1 = index ? index[t * 3 + 1] : t * 3 + 1, i2 = index ? index[t * 3 + 2] : t * 3 + 2;
        // trivial reject on clip planes
        let oc = 0x3f;
        for (let k = 0; k < 3; k++) {
          const b2 = (k === 0 ? i0 : k === 1 ? i1 : i2) * VS, x = VB[b2], y = VB[b2 + 1], z = VB[b2 + 2], w = VB[b2 + 3];
          oc &= (x < -w ? 1 : 0) | (x > w ? 2 : 0) | (y < -w ? 4 : 0) | (y > w ? 8 : 0) | (z < zMin * w ? 16 : 0) | (z > w ? 32 : 0);
        }
        if (oc) continue;
        for (let k = 0; k < 3; k++) { const s = (k === 0 ? i0 : k === 1 ? i1 : i2) * VS; for (let j = 0; j < VS; j++) TA[k * VS + j] = VB[s + j]; }
        if (mat.flat) { // face normal from world positions
          const ux = TA[VS + 15] - TA[15], uy = TA[VS + 16] - TA[16], uz = TA[VS + 17] - TA[17], vx = TA[2 * VS + 15] - TA[15], vy = TA[2 * VS + 16] - TA[16], vz = TA[2 * VS + 17] - TA[17];
          let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
          for (let k = 0; k < 3; k++) { TA[k * VS + 4] = nx; TA[k * VS + 5] = ny; TA[k * VS + 6] = nz; }
        }
        let poly = TA, pn = 3;
        if (TA[2] < zMin * TA[3] || TA[VS + 2] < zMin * TA[VS + 3] || TA[2 * VS + 2] < zMin * TA[2 * VS + 3]) { pn = clipNear(TA, 3, TB); poly = TB; if (pn < 3) continue; }
        for (let k = 0; k < pn; k++) {
          const b2 = k * VS, iw = 1 / poly[b2 + 3];
          poly[b2] = (poly[b2] * iw * 0.5 + 0.5) * W; poly[b2 + 1] = (0.5 - poly[b2 + 1] * iw * 0.5) * H; poly[b2 + 2] *= iw; poly[b2 + 3] = iw;
          for (let j = 4; j < VS; j++) poly[b2 + j] *= iw;
        }
        for (let k = 1; k + 1 < pn; k++) {
          for (let j = 0; j < VS; j++) { TV[j] = poly[j]; TV[VS + j] = poly[k * VS + j]; TV[2 * VS + j] = poly[(k + 1) * VS + j]; }
          const area = (TV[VS] - TV[0]) * (TV[2 * VS + 1] - TV[1]) - (TV[2 * VS] - TV[0]) * (TV[VS + 1] - TV[1]);
          const front = (area < 0) !== (o._bt_det < 0);
          if (mat.side === 0 && !front) continue;
          if (mat.side === 1 && front) continue;
          raster(TV, front, mat);
          drawn++;
        }
      }
    }
    stats.triangles += drawn;
  }

  // Generic perspective-correct span rasterizer. Calls pixel(idx, x, y, z, A, dA/dx, dA/dy) where A holds the
  // perspective-corrected attributes 4..17 at the pixel centre and the derivative arrays hold their screen
  // gradients (for texture LOD).
  const A = new Float64Array(NATTR), DX = new Float64Array(NATTR), DY = new Float64Array(NATTR);
  const P0 = new Float64Array(NATTR), PX = new Float64Array(NATTR), PY = new Float64Array(NATTR);
  function rasterize(T, pixel, depthTest) {
    let area = (T[VS] - T[0]) * (T[2 * VS + 1] - T[1]) - (T[2 * VS] - T[0]) * (T[VS + 1] - T[1]);
    if (!area || area !== area) return;
    let B = VS, C = 2 * VS;
    if (area < 0) { B = 2 * VS; C = VS; area = -area; }
    const ax = T[0], ay = T[1], bx = T[B], by = T[B + 1], cx = T[C], cy = T[C + 1];
    const minX = Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5)), maxX = Math.min(W - 1, Math.floor(Math.max(ax, bx, cx) - 0.5));
    const minY = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5)), maxY = Math.min(H - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
    if (minX > maxX || minY > maxY) return;
    const inv = 1 / area, ex1 = bx - ax, ey1 = by - ay, ex2 = cx - ax, ey2 = cy - ay;
    const l1dx = ey2 * inv, l1dy = -ex2 * inv, l2dx = -ey1 * inv, l2dy = ex1 * inv;
    const pl = (k) => { const d1 = T[B + k] - T[k], d2 = T[C + k] - T[k]; return [T[k], d1 * l1dx + d2 * l2dx, d1 * l1dy + d2 * l2dy]; };
    const [z0, zdx, zdy] = pl(2), [q0, qdx, qdy] = pl(3);
    for (let k = 0; k < NATTR; k++) { const [a, b, c] = pl(4 + k); P0[k] = a; PX[k] = b; PY[k] = c; }
    const e0x = -(cy - by), e0y = cx - bx, e0c = (cy - by) * bx - (cx - bx) * by;
    const e1x = -(ay - cy), e1y = ax - cx, e1c = (ay - cy) * cx - (ax - cx) * cy;
    const e2x = -(by - ay), e2y = bx - ax, e2c = (by - ay) * ax - (bx - ax) * ay;
    for (let y = minY; y <= maxY; y++) {
      const py = y + 0.5; let lo = minX, hi = maxX, c, t;
      c = e0y * py + e0c; if (e0x > 0) { t = Math.ceil(-c / e0x - 0.5); if (t > lo) lo = t; } else if (e0x < 0) { t = Math.floor(-c / e0x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e1y * py + e1c; if (e1x > 0) { t = Math.ceil(-c / e1x - 0.5); if (t > lo) lo = t; } else if (e1x < 0) { t = Math.floor(-c / e1x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e2y * py + e2c; if (e2x > 0) { t = Math.ceil(-c / e2x - 0.5); if (t > lo) lo = t; } else if (e2x < 0) { t = Math.floor(-c / e2x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      const dy = py - ay;
      for (let x = lo; x <= hi; x++) {
        const dx = x + 0.5 - ax, z = z0 + zdx * dx + zdy * dy, idx = y * W + x;
        if (depthTest && !(z < depth[idx] && z >= zMin)) continue;
        if (z > 1) continue;
        const q = q0 + qdx * dx + qdy * dy, w = 1 / q;
        for (let k = 0; k < NATTR; k++) {
          const v = (P0[k] + PX[k] * dx + PY[k] * dy) * w;
          A[k] = v; DX[k] = (PX[k] - v * qdx) * w; DY[k] = (PY[k] - v * qdy) * w;
        }
        pixel(idx, z);
      }
    }
  }

  // ---------------------------------------------------------------- material evaluation at a pixel
  const S4 = new Float32Array(4);
  const SURF = { r: 0, g: 0, b: 0, a: 1, rough: 1, metal: 0, ao: 1, er: 0, eg: 0, eb: 0, nx: 0, ny: 1, nz: 0 };
  function uvFor(t, which) { // transformed uv and its gradient length in texels -> lod
    const u0 = which === 1 ? A[5] : A[3], v0 = which === 1 ? A[6] : A[4];
    const m = t.m, u = m[0] * u0 + m[3] * v0 + m[6], v = m[1] * u0 + m[4] * v0 + m[7];
    const dux = which === 1 ? DX[5] : DX[3], dvx = which === 1 ? DX[6] : DX[4], duy = which === 1 ? DY[5] : DY[3], dvy = which === 1 ? DY[6] : DY[4];
    const tw = t.s.width, th = t.s.height;
    const ax = (m[0] * dux + m[3] * dvx) * tw, ay = (m[1] * dux + m[4] * dvx) * th, bx = (m[0] * duy + m[3] * dvy) * tw, by = (m[1] * duy + m[4] * dvy) * th;
    const rho2 = Math.max(ax * ax + ay * ay, bx * bx + by * by);
    UVL[0] = u; UVL[1] = v; UVL[2] = rho2 > 1 ? 0.5 * Math.log2(rho2) : 0;
  }
  const UVL = new Float64Array(3);
  function sampleTex(t, out) { uvFor(t, t.ch); t.s.sample(UVL[0], UVL[1], UVL[2] * lodScale, out, 0); }
  let lodScale = 1;

  function evalSurface(mat, front) {
    // A: 0 nx 1 ny 2 nz 3 u 4 v 5 u1 6 v1 7 r 8 g 9 b 10 a 11 wx 12 wy 13 wz
    let r = mat.cr, g = mat.cg, b = mat.cb, a = mat.opacity;
    if (mat.vcol) { r *= A[7]; g *= A[8]; b *= A[9]; a *= A[10]; }
    if (mat.map) { sampleTex(mat.map, S4); r *= S4[0]; g *= S4[1]; b *= S4[2]; a *= S4[3]; }
    if (mat.alphaMap) { sampleTex(mat.alphaMap, S4); a *= S4[1]; }
    SURF.r = r; SURF.g = g; SURF.b = b; SURF.a = a;
    let rough = mat.rough, metal = mat.metal;
    if (mat.roughMap) { sampleTex(mat.roughMap, S4); rough *= S4[1]; }
    if (mat.metalMap) { sampleTex(mat.metalMap, S4); metal *= S4[2]; }
    SURF.rough = rough; SURF.metal = metal;
    SURF.ao = 1; if (mat.aoMap) { sampleTex(mat.aoMap, S4); SURF.ao = 1 + mat.aoInt * (S4[0] - 1); }
    SURF.er = SURF.eg = SURF.eb = 0;
    if (mat.em) { SURF.er = mat.em[0]; SURF.eg = mat.em[1]; SURF.eb = mat.em[2]; if (mat.emMap) { sampleTex(mat.emMap, S4); SURF.er *= S4[0]; SURF.eg *= S4[1]; SURF.eb *= S4[2]; } }
    let nx = A[0], ny = A[1], nz = A[2]; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    if (!front) { nx = -nx; ny = -ny; nz = -nz; } // back face of a double-sided (or BackSide) material
    if (mat.normalMap) {
      // tangent frame from screen derivatives of world position and uv (three's perturbNormal2Arb)
      // screen y grows downward here; GL's dFdy grows upward, so negate the y derivatives
      const q0x = DX[11], q0y = DX[12], q0z = DX[13], q1x = -DY[11], q1y = -DY[12], q1z = -DY[13];
      const s0 = DX[3], t0 = DX[4], s1 = -DY[3], t1 = -DY[4];
      // N x q1, q0 x N
      const q1px = q1y * nz - q1z * ny, q1py = q1z * nx - q1x * nz, q1pz = q1x * ny - q1y * nx;
      const q0px = ny * q0z - nz * q0y, q0py = nz * q0x - nx * q0z, q0pz = nx * q0y - ny * q0x;
      let Tx = q1px * s0 + q0px * s1, Ty = q1py * s0 + q0py * s1, Tz = q1pz * s0 + q0pz * s1;
      let Bx = q1px * t0 + q0px * t1, By = q1py * t0 + q0py * t1, Bz = q1pz * t0 + q0pz * t1;
      const det = Math.max(Tx * Tx + Ty * Ty + Tz * Tz, Bx * Bx + By * By + Bz * Bz), sc = det === 0 ? 0 : 1 / Math.sqrt(det);
      sampleTex(mat.normalMap, S4);
      let mx = (S4[0] * 2 - 1) * mat.normalScale[0], my = (S4[1] * 2 - 1) * mat.normalScale[1]; const mz = S4[2] * 2 - 1;
      // the normal map is linear data even if tagged sRGB; S4 already holds linear 0..1 from Uint8
      Tx *= sc; Ty *= sc; Tz *= sc; Bx *= sc; By *= sc; Bz *= sc;
      if (!front) { mx = -mx; my = -my; }
      nx = Tx * mx + Bx * my + nx * mz; ny = Ty * mx + By * my + ny * mz; nz = Tz * mx + Bz * my + nz * mz;
      const l2 = Math.hypot(nx, ny, nz) || 1; nx /= l2; ny /= l2; nz /= l2;
    }
    SURF.nx = nx; SURF.ny = ny; SURF.nz = nz;
  }

  // ---------------------------------------------------------------- shading (three's physical model)
  const C3 = new Float64Array(3), E3 = new Float64Array(3), T3 = new Float64Array(3);
  let LIGHTS = null, ENV = null, ENVROT = null, ENVINT = 1;
  function ggxDirect(nx, ny, nz, vx, vy, vz, lx, ly, lz, a2, f0r, f0g, f0b, f90, out, cr, cg, cb, nl) {
    let hx = lx + vx, hy = ly + vy, hz = lz + vz; const hl = Math.hypot(hx, hy, hz) || 1; hx /= hl; hy /= hl; hz /= hl;
    const nh = Math.max(nx * hx + ny * hy + nz * hz, 0), vh = Math.max(vx * hx + vy * hy + vz * hz, 0), nv = Math.max(nx * vx + ny * vy + nz * vz, 1e-4);
    const dd = nh * nh * (a2 - 1) + 1, D = a2 * INV_PI / (dd * dd);
    const V = 0.5 / Math.max(nl * Math.sqrt(nv * nv * (1 - a2) + a2) + nv * Math.sqrt(nl * nl * (1 - a2) + a2), 1e-6);
    const t = 1 - vh, fw = t * t * t * t * t, k = nl * D * V;
    out[0] += cr * k * (f0r + (f90 - f0r) * fw); out[1] += cg * k * (f0g + (f90 - f0g) * fw); out[2] += cb * k * (f0b + (f90 - f0b) * fw);
  }
  function envDir(dx, dy, dz, rot) {
    if (!rot) { T3[0] = dx; T3[1] = dy; T3[2] = dz; return; }
    T3[0] = rot[0] * dx + rot[3] * dy + rot[6] * dz; T3[1] = rot[1] * dx + rot[4] * dy + rot[7] * dz; T3[2] = rot[2] * dx + rot[5] * dy + rot[8] * dz;
  }

  const D3 = new Float64Array(3);
  const DS = { nx: 0, ny: 0, nz: 0, vx: 0, vy: 0, vz: 0, dr: 0, dg: 0, db: 0, a2: 0, f0r: 0, f0g: 0, f0b: 0, f90: 1, spec: true, toon: false };
  function directLight(lx, ly, lz, cr, cg, cb) {
    let nl = DS.nx * lx + DS.ny * ly + DS.nz * lz; if (nl <= 0) return;
    if (DS.toon) nl = nl > 0.5 ? 1 : 0.35; // two-step gradient (three's default without gradientMap is 2 tones)
    D3[0] += nl * cr * DS.dr * INV_PI; D3[1] += nl * cg * DS.dg * INV_PI; D3[2] += nl * cb * DS.db * INV_PI;
    if (DS.spec) ggxDirect(DS.nx, DS.ny, DS.nz, DS.vx, DS.vy, DS.vz, lx, ly, lz, DS.a2, DS.f0r, DS.f0g, DS.f0b, DS.f90, E3, cr, cg, cb, nl);
  }

  /** Shade the surface in SURF at world position p for material `mat`; writes linear HDR to C3. Returns alpha. */
  function shade(mat, px, py, pz) {
    let vx = camPos[0] - px, vy = camPos[1] - py, vz = camPos[2] - pz; const vd = Math.hypot(vx, vy, vz) || 1; vx /= vd; vy /= vd; vz /= vd;
    const nx = SURF.nx, ny = SURF.ny, nz = SURF.nz;
    let r = SURF.r, g = SURF.g, b = SURF.b;
    const kind = mat.kind;
    if (kind === 'unlit') { C3[0] = r; C3[1] = g; C3[2] = b; }
    else if (kind === 'normal') { // view-space normal -> colour, as three
      const m = VIEW; const ax = m[0] * nx + m[4] * ny + m[8] * nz, ay = m[1] * nx + m[5] * ny + m[9] * nz, az = m[2] * nx + m[6] * ny + m[10] * nz;
      C3[0] = SRGB_TO_LINEAR[Math.round((ax * 0.5 + 0.5) * 255)] ?? 0; C3[1] = SRGB_TO_LINEAR[Math.round((ay * 0.5 + 0.5) * 255)] ?? 0; C3[2] = SRGB_TO_LINEAR[Math.round((az * 0.5 + 0.5) * 255)] ?? 0;
    } else if (kind === 'matcap') {
      const m = VIEW; const ax = m[0] * nx + m[4] * ny + m[8] * nz, ay = m[1] * nx + m[5] * ny + m[9] * nz;
      if (mat.matcap) { mat.matcap.s.sample(ax * 0.495 + 0.5, ay * 0.495 + 0.5, 0, S4, 0); r *= S4[0]; g *= S4[1]; b *= S4[2]; }
      C3[0] = r; C3[1] = g; C3[2] = b;
    } else if (kind === 'depth') { const z = 1 - Math.min(1, vd / 50); C3[0] = C3[1] = C3[2] = z; }
    else {
      const physical = kind === 'physical', lambert = kind === 'lambert', toon = kind === 'toon';
      const metal = physical ? SURF.metal : 0, rough = Math.max(physical ? SURF.rough : kind === 'phong' ? mat.rough : 1, 0.0525);
      const a2 = rough ** 4;
      const dr = r * (1 - metal), dg = g * (1 - metal), db = b * (1 - metal);
      // F0 / F90 (MeshPhysicalMaterial ior + specularColor/Intensity; standard: ior 1.5 -> 0.04)
      let f0r, f0g, f0b, f90 = 1;
      if (kind === 'phong' && mat.specularPhong) { f0r = mat.specularPhong[0]; f0g = mat.specularPhong[1]; f0b = mat.specularPhong[2]; }
      else {
        const f0 = ((mat.ior - 1) / (mat.ior + 1)) ** 2;
        const sr = Math.min(f0 * mat.specColor[0], 1) * mat.specInt, sg = Math.min(f0 * mat.specColor[1], 1) * mat.specInt, sb = Math.min(f0 * mat.specColor[2], 1) * mat.specInt;
        f0r = sr + (r - sr) * metal; f0g = sg + (g - sg) * metal; f0b = sb + (b - sb) * metal; f90 = metal + (1 - metal) * mat.specInt;
      }
      const spec = !lambert && !toon;
      const L = LIGHTS;
      // indirect diffuse irradiance from lights
      let ir = L.amb[0], ig = L.amb[1], ib = L.amb[2];
      for (let hi = 0; hi < L.hemi.length; hi++) { const h = L.hemi[hi]; const w = 0.5 * (nx * h.d[0] + ny * h.d[1] + nz * h.d[2]) + 0.5; ir += h.gnd[0] + (h.sky[0] - h.gnd[0]) * w; ig += h.gnd[1] + (h.sky[1] - h.gnd[1]) * w; ib += h.gnd[2] + (h.sky[2] - h.gnd[2]) * w; }
      for (const p of L.probes) { p.sh.getIrradianceAt(PROBE_N.set(nx, ny, nz), PROBE_C); ir += PROBE_C.x * p.intensity; ig += PROBE_C.y * p.intensity; ib += PROBE_C.z * p.intensity; }
      const ao = SURF.ao;
      let outR = ir * dr * INV_PI * ao, outG = ig * dg * INV_PI * ao, outB = ib * db * INV_PI * ao;
      // direct (accumulates diffuse into D3 and specular into E3 via shared state, no per-pixel closures)
      E3[0] = E3[1] = E3[2] = 0; D3[0] = outR; D3[1] = outG; D3[2] = outB;
      DS.nx = nx; DS.ny = ny; DS.nz = nz; DS.vx = vx; DS.vy = vy; DS.vz = vz; DS.dr = dr; DS.dg = dg; DS.db = db;
      DS.a2 = a2; DS.f0r = f0r; DS.f0g = f0g; DS.f0b = f0b; DS.f90 = f90; DS.spec = spec; DS.toon = toon;
      const direct = directLight;
      for (let li = 0; li < L.dir.length; li++) { const d = L.dir[li]; const s = d.shadow ? shadowFactor(d.shadow, px, py, pz, nx, ny, nz) : 1; if (s > 0) direct(d.d[0], d.d[1], d.d[2], d.c[0] * s, d.c[1] * s, d.c[2] * s); }
      for (const p of L.point) {
        let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz; const dl = Math.hypot(lx, ly, lz) || 1; lx /= dl; ly /= dl; lz /= dl;
        let f = Math.pow(Math.max(dl, 0.01), -p.decay); if (p.dist > 0) { const q = dl / p.dist, s = Math.max(0, Math.min(1, 1 - q * q * q * q)); f *= s * s; }
        direct(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f);
      }
      for (const p of L.spot) {
        let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz; const dl = Math.hypot(lx, ly, lz) || 1; lx /= dl; ly /= dl; lz /= dl;
        const ca = lx * p.d[0] + ly * p.d[1] + lz * p.d[2]; if (ca <= p.co) continue;
        const t = Math.min(1, (ca - p.co) / Math.max(p.ci - p.co, 1e-4)), sc = t * t * (3 - 2 * t);
        let f = Math.pow(Math.max(dl, 0.01), -p.decay) * sc; if (p.dist > 0) { const q = dl / p.dist, s = Math.max(0, Math.min(1, 1 - q * q * q * q)); f *= s * s; }
        if (p.shadow) f *= shadowFactor(p.shadow, px, py, pz, nx, ny, nz);
        direct(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f);
      }
      outR = D3[0] + E3[0]; outG = D3[1] + E3[1]; outB = D3[2] + E3[2];
      // image-based lighting (scene.environment or material.envMap) with three's split-sum + multi-scattering
      const env = mat.envMap ? getEnvironment(mat.envMap) : ENV;
      if (env) {
        const ei = (mat.envMap ? 1 : ENVINT) * mat.envInt, rot = mat.envRot ?? ENVROT;
        envDir(nx, ny, nz, rot); env.irradiance(T3[0], T3[1], T3[2], C3);
        const iblR = C3[0] * ei, iblG = C3[1] * ei, iblB = C3[2] * ei;
        if (spec) {
          const nv = Math.max(nx * vx + ny * vy + nz * vz, 0);
          const c0r = -1, c0g = -0.0275, c0b = -0.572, c0a = 0.022, c1r = 1, c1g = 0.0425, c1b = 1.04, c1a = -0.04;
          const rr = rough * c0r + c1r, rg = rough * c0g + c1g, rb = rough * c0b + c1b, ra = rough * c0a + c1a;
          const a004 = Math.min(rr * rr, Math.pow(2, -9.28 * nv)) * rr + rg, fabx = -1.04 * a004 + rb, faby = 1.04 * a004 + ra;
          const ssR = f0r * fabx + f90 * faby, ssG = f0g * fabx + f90 * faby, ssB = f0b * fabx + f90 * faby;
          const Ess = fabx + faby, Ems = 1 - Ess;
          const favR = f0r + (1 - f0r) * 0.047619, favG = f0g + (1 - f0g) * 0.047619, favB = f0b + (1 - f0b) * 0.047619;
          const msR = ssR * favR / (1 - Ems * favR) * Ems, msG = ssG * favG / (1 - Ems * favG) * Ems, msB = ssB * favB / (1 - Ems * favB) * Ems;
          // reflection vector, bent toward the normal for rough surfaces (three's getIBLRadiance)
          let rx = -vx + 2 * (nx * vx + ny * vy + nz * vz) * nx, ry = -vy + 2 * (nx * vx + ny * vy + nz * vz) * ny, rz = -vz + 2 * (nx * vx + ny * vy + nz * vz) * nz;
          const bend = rough ** 4; rx += (nx - rx) * bend; ry += (ny - ry) * bend; rz += (nz - rz) * bend; const rl = Math.hypot(rx, ry, rz) || 1;
          envDir(rx / rl, ry / rl, rz / rl, rot); env.radiance(T3[0], T3[1], T3[2], rough, C3);
          const tot = Math.max(ssR + msR, ssG + msG, ssB + msB);
          const so = ao; // specular occlusion ~ ao (three computes a roughness-aware term; close enough)
          outR += (C3[0] * ei * ssR + msR * iblR * INV_PI) * so + dr * (1 - tot) * iblR * INV_PI * ao;
          outG += (C3[1] * ei * ssG + msG * iblG * INV_PI) * so + dg * (1 - tot) * iblG * INV_PI * ao;
          outB += (C3[2] * ei * ssB + msB * iblB * INV_PI) * so + db * (1 - tot) * iblB * INV_PI * ao;
        } else { outR += dr * iblR * INV_PI * ao; outG += dg * iblG * INV_PI * ao; outB += db * iblB * INV_PI * ao; }
      }
      // clearcoat: a second, colourless GGX layer on top (env + key light), attenuating the base by its Fresnel
      if (physical && mat.clearcoat > 0) {
        const cc = mat.clearcoat, ccr = Math.max(mat.ccRough, 0.0525), nv = Math.max(nx * vx + ny * vy + nz * vz, 1e-4);
        const Fcc = 0.04 + 0.96 * Math.pow(1 - nv, 5);
        outR *= 1 - cc * Fcc; outG *= 1 - cc * Fcc; outB *= 1 - cc * Fcc;
        if (env) {
          const k = 2 * (nx * vx + ny * vy + nz * vz); envDir(-vx + k * nx, -vy + k * ny, -vz + k * nz, mat.envRot ?? ENVROT); env.radiance(T3[0], T3[1], T3[2], ccr, C3);
          const ei = (mat.envMap ? 1 : ENVINT) * mat.envInt * cc * Fcc; outR += C3[0] * ei; outG += C3[1] * ei; outB += C3[2] * ei;
        }
        E3[0] = E3[1] = E3[2] = 0;
        for (const d of L.dir) { const nl = nx * d.d[0] + ny * d.d[1] + nz * d.d[2]; if (nl > 0) ggxDirect(nx, ny, nz, vx, vy, vz, d.d[0], d.d[1], d.d[2], ccr ** 4, 0.04, 0.04, 0.04, 1, E3, d.c[0], d.c[1], d.c[2], nl); }
        outR += E3[0] * cc; outG += E3[1] * cc; outB += E3[2] * cc;
      }
      C3[0] = outR; C3[1] = outG; C3[2] = outB;
    }
    C3[0] += SURF.er; C3[1] += SURF.eg; C3[2] += SURF.eb;
    if (fog && mat.fog) {
      const f = fog.isFogExp2 ? 1 - Math.exp(-((fog.density * vd) ** 2)) : Math.max(0, Math.min(1, (vd - fog.near) / (fog.far - fog.near)));
      C3[0] += (fog.color.r - C3[0]) * f; C3[1] += (fog.color.g - C3[1]) * f; C3[2] += (fog.color.b - C3[2]) * f;
    }
    return SURF.a;
  }
  let VIEW = null, PROBE_N = null, PROBE_C = null;

  // ---------------------------------------------------------------- background
  let INVVP = null;
  function background(scene) {
    const bg = scene.background;
    const bi = scene.backgroundIntensity ?? 1;
    if (!bg) { hdr.fill(0); return; }
    if (bg.isColor) { for (let i = 0; i < N; i++) { hdr[i * 3] = bg.r; hdr[i * 3 + 1] = bg.g; hdr[i * 3 + 2] = bg.b; } return; }
    const isEnv = bg.isCubeTexture || bg.mapping === 303 || bg.mapping === 304 || bg.mapping === 301 || bg.mapping === 302; // equirect refl/refr, cube refl/refr
    if (isEnv) {
      const env = getEnvironment(bg); if (!env) { hdr.fill(0); return; }
      const rot = rotFromEuler(scene.backgroundRotation), blur = scene.backgroundBlurriness ?? 0, m = INVVP;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x; if (depth[i] !== Infinity) continue;
        const nxp = (x + 0.5) / W * 2 - 1, nyp = 1 - (y + 0.5) / H * 2;
        const fx = m[0] * nxp + m[4] * nyp + m[8] + m[12], fy = m[1] * nxp + m[5] * nyp + m[9] + m[13], fz = m[2] * nxp + m[6] * nyp + m[10] + m[14], fw = m[3] * nxp + m[7] * nyp + m[11] + m[15];
        let dx = fx / fw - camPos[0], dy = fy / fw - camPos[1], dz = fz / fw - camPos[2]; const l = Math.hypot(dx, dy, dz) || 1;
        envDir(dx / l, dy / l, dz / l, rot); env.radiance(T3[0], T3[1], T3[2], blur, C3);
        hdr[i * 3] = C3[0] * bi; hdr[i * 3 + 1] = C3[1] * bi; hdr[i * 3 + 2] = C3[2] * bi;
      }
      return;
    }
    const s = getSampler(bg); // plain 2D texture: stretched over the screen
    if (!s) { hdr.fill(0); return; }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { s.sample((x + 0.5) / W, 1 - (y + 0.5) / H, 0, S4, 0); const i = y * W + x; hdr[i * 3] = S4[0] * bi; hdr[i * 3 + 1] = S4[1] * bi; hdr[i * 3 + 2] = S4[2] * bi; }
  }

  // ---------------------------------------------------------------- lines & points (forward, unlit)
  function drawLines(o, mat) {
    const geo = o.geometry, P = view(geo.attributes.position), Cv = mat.vcol ? view(geo.attributes.color) : null; if (!P) return;
    const n = geo.attributes.position.count, idx = geo.index ? geo.index.array : null, cnt = idx ? idx.length : n;
    const m = mul4(VP, o.matrixWorld.elements);
    const pt = (i, out) => { const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale; out[0] = m[0] * x + m[4] * y + m[8] * z + m[12]; out[1] = m[1] * x + m[5] * y + m[9] * z + m[13]; out[2] = m[2] * x + m[6] * y + m[10] * z + m[14]; out[3] = m[3] * x + m[7] * y + m[11] * z + m[15]; };
    const col = (i, out) => { if (Cv) { const j = i * Cv.stride + Cv.off; out[0] = mat.cr * Cv.arr[j] * Cv.scale; out[1] = mat.cg * Cv.arr[j + 1] * Cv.scale; out[2] = mat.cb * Cv.arr[j + 2] * Cv.scale; } else { out[0] = mat.cr; out[1] = mat.cg; out[2] = mat.cb; } };
    const a = new Float64Array(4), b = new Float64Array(4), ca = new Float64Array(3), cb2 = new Float64Array(3);
    const segs = [];
    if (o.isLineSegments) for (let k = 0; k + 1 < cnt; k += 2) segs.push([idx ? idx[k] : k, idx ? idx[k + 1] : k + 1]);
    else { for (let k = 0; k + 1 < cnt; k++) segs.push([idx ? idx[k] : k, idx ? idx[k + 1] : k + 1]); if (o.isLineLoop && cnt > 2) segs.push([idx ? idx[cnt - 1] : cnt - 1, idx ? idx[0] : 0]); }
    for (const [i0, i1] of segs) {
      pt(i0, a); pt(i1, b); col(i0, ca); col(i1, cb2);
      const da = a[2] - zMin * a[3], db = b[2] - zMin * b[3];
      if (da < 0 && db < 0) continue;
      if (da < 0 || db < 0) { const t = da / (da - db), tgt = da < 0 ? a : b, tc = da < 0 ? ca : cb2; for (let k = 0; k < 4; k++) tgt[k] = a[k] + (b[k] - a[k]) * t; for (let k = 0; k < 3; k++) tc[k] = ca[k] + (cb2[k] - ca[k]) * t; }
      const x0 = (a[0] / a[3] * 0.5 + 0.5) * W, y0 = (0.5 - a[1] / a[3] * 0.5) * H, z0 = a[2] / a[3], x1 = (b[0] / b[3] * 0.5 + 0.5) * W, y1 = (0.5 - b[1] / b[3] * 0.5) * H, z1 = b[2] / b[3];
      const steps = Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))) || 1;
      if (steps > 8 * (W + H)) continue;
      for (let s = 0; s <= steps; s++) {
        const t = s / steps, x = Math.floor(x0 + (x1 - x0) * t), y = Math.floor(y0 + (y1 - y0) * t);
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const z = z0 + (z1 - z0) * t, i = y * W + x;
        if (mat.depthTest && !(z <= depth[i] + 1e-5)) continue;
        if (z > 1) continue;
        const al = mat.opacity;
        for (let k = 0; k < 3; k++) { const c = ca[k] + (cb2[k] - ca[k]) * t; hdr[i * 3 + k] = al < 1 ? hdr[i * 3 + k] * (1 - al) + c * al : c; }
        if (mat.depthWrite && !mat.transparent) depth[i] = z;
      }
    }
  }
  function drawPoints(o, mat) {
    const geo = o.geometry, P = view(geo.attributes.position), Cv = mat.vcol ? view(geo.attributes.color) : null; if (!P) return;
    const n = geo.attributes.position.count, m = mul4(VP, o.matrixWorld.elements), webgpu = state.points === 'webgpu', size = webgpu ? 1 : mat.m.size ?? 1, atten = !webgpu && mat.m.sizeAttenuation !== false;
    for (let i = 0; i < n; i++) {
      const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale;
      const cw = m[3] * x + m[7] * y + m[11] * z + m[15]; if (cw <= 0) continue;
      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / cw * 0.5 + 0.5) * W, sy = (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / cw * 0.5) * H, sz = (m[2] * x + m[6] * y + m[10] * z + m[14]) / cw;
      if (sz < zMin || sz > 1) continue;
      const px = Math.max(1, atten ? size * H * 0.5 / cw : size), r = px / 2; // three: size * (height/2) / -viewZ
      let cr = mat.cr, cg = mat.cg, cb = mat.cb; if (Cv) { const k = i * Cv.stride + Cv.off; cr *= Cv.arr[k] * Cv.scale; cg *= Cv.arr[k + 1] * Cv.scale; cb *= Cv.arr[k + 2] * Cv.scale; }
      for (let yy = Math.max(0, Math.floor(sy - r)); yy < Math.min(H, Math.ceil(sy + r)); yy++) for (let xx = Math.max(0, Math.floor(sx - r)); xx < Math.min(W, Math.ceil(sx + r)); xx++) {
        const k = yy * W + xx; if (mat.depthTest && !(sz < depth[k])) continue;
        hdr[k * 3] = cr; hdr[k * 3 + 1] = cg; hdr[k * 3 + 2] = cb; if (mat.depthWrite) depth[k] = sz;
      }
    }
  }

  // ---------------------------------------------------------------- render
  function render(scene, camera) {
    const t0 = performance.now(), lap = (k, t) => { stats.passes[k] = Math.round((performance.now() - t) * 10) / 10; return performance.now(); };
    stats.meshes = stats.triangles = 0; stats.passes = {};
    mats = []; gE?.fill(0); pendingWire.length = 0;
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera.parent === null) camera.updateMatrixWorld();
    VP = mul4(camera.projectionMatrix.elements, camera.matrixWorldInverse.elements); INVVP = inv4(VP);
    VIEW = camera.matrixWorldInverse.elements;
    zMin = camera.coordinateSystem === WEBGPU_CS ? 0 : -1;
    const ce = camera.matrixWorld.elements; camPos = [ce[12], ce[13], ce[14]];
    fog = scene.fog ?? null;
    if (!PROBE_N) { const V3 = camera.position.constructor; PROBE_N = new V3(); PROBE_C = new V3(); }
    ENV = scene.environment ? getEnvironment(scene.environment) : null;
    ENVROT = rotFromEuler(scene.environmentRotation); ENVINT = scene.environmentIntensity ?? 1;
    lodScale = 1;

    // collect drawables
    const opaque = [], blended = [], lines = [], points = [];
    shadowCasters = [];
    scene.traverseVisible((o) => {
      if (o.layers && camera.layers && !o.layers.test(camera.layers)) return;
      if (o.isBatchedMesh) { if (!render.warnedBatched) { console.warn('[bare-three] BatchedMesh is not supported; skipped'); render.warnedBatched = true; } return; }
      if (o.isMesh && o.castShadow) shadowCasters.push({ o });
      const list = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of list) {
        if (!m || m.visible === false) continue;
        if (o.isLine) { lines.push({ o, m }); continue; }
        if (o.isSprite) { const e = o.matrixWorld.elements; blended.push({ o, m, z: VP[2] * e[12] + VP[6] * e[13] + VP[10] * e[14] + VP[14], ro: o.renderOrder || 0, sprite: true }); continue; }
        if (o.isPoints) { points.push({ o, m }); continue; }
        if (!o.isMesh) continue;
        const e = o.matrixWorld.elements;
        const z = VP[2] * e[12] + VP[6] * e[13] + VP[10] * e[14] + VP[14];
        if ((m.transmission ?? 0) > 0 || (m.transparent && (m.opacity < 1 || m.alphaMap || m.map || m.vertexColors))) blended.push({ o, m, z, ro: o.renderOrder || 0 });
        else opaque.push({ o, m });
      }
    });
    let t = performance.now();
    LIGHTS = gatherLights(scene);
    t = lap('shadows', t);

    // G-buffer
    depth.fill(Infinity); gM.fill(0xffff);
    for (const { o, m } of opaque) {
      stats.meshes++;
      const inst = o.isInstancedMesh ? instanceMatrices(o) : [o.matrixWorld.elements];
      const ic = o.isInstancedMesh && o.instanceColor ? o.instanceColor.array : null;
      for (let k = 0; k < inst.length; k++) {
        const w = inst[k];
        const mat = materialEntry(m, ic ? [ic[k * 3], ic[k * 3 + 1], ic[k * 3 + 2]] : null);
        o._bt_det = w[0] * (w[5] * w[10] - w[6] * w[9]) - w[1] * (w[4] * w[10] - w[6] * w[8]) + w[2] * (w[4] * w[9] - w[5] * w[8]);
        vertexStage(o, w, mat);
        if (mat.wireframe) { linesFromTriangles(o, mat); continue; }
        forEachTriangle(o, mat, gRaster);
      }
    }
    t = lap('gbuffer', t);

    // shade
    background(scene);
    for (let i = 0; i < N; i++) {
      const id = gM[i]; if (id === 0xffff) continue;
      const mat = mats[id];
      // reconstruct world position from depth
      const x = i % W, y = (i / W) | 0, nxp = (x + 0.5) / W * 2 - 1, nyp = 1 - (y + 0.5) / H * 2, z = depth[i], m = INVVP;
      const fw = m[3] * nxp + m[7] * nyp + m[11] * z + m[15];
      const px = (m[0] * nxp + m[4] * nyp + m[8] * z + m[12]) / fw, py = (m[1] * nxp + m[5] * nyp + m[9] * z + m[13]) / fw, pz = (m[2] * nxp + m[6] * nyp + m[10] * z + m[14]) / fw;
      SURF.nx = gN[i * 3]; SURF.ny = gN[i * 3 + 1]; SURF.nz = gN[i * 3 + 2];
      SURF.r = gA[i * 3]; SURF.g = gA[i * 3 + 1]; SURF.b = gA[i * 3 + 2]; SURF.a = 1;
      SURF.rough = gR[i * 3]; SURF.metal = gR[i * 3 + 1]; SURF.ao = gR[i * 3 + 2];
      if (gE) { SURF.er = gE[i * 3]; SURF.eg = gE[i * 3 + 1]; SURF.eb = gE[i * 3 + 2]; } else SURF.er = SURF.eg = SURF.eb = 0;
      shade(mat, px, py, pz);
      if (!mat.colorWrite) continue;
      hdr[i * 3] = C3[0]; hdr[i * 3 + 1] = C3[1]; hdr[i * 3 + 2] = C3[2];
    }
    t = lap('shade', t);

    // forward: lines/points, then transparent + transmissive back to front
    for (const { o, m } of lines) { const mat = materialEntry(m); drawLines(o, mat); }
    for (const { o, m } of points) { const mat = materialEntry(m); drawPoints(o, mat); }
    for (const { o, mat } of pendingWire) drawLines(o, mat);
    if (blended.length) {
      blended.sort((a, b) => a.ro - b.ro || b.z - a.z);
      const opaqueHDR = blended.some((b) => (b.m.transmission ?? 0) > 0) ? hdr.slice() : null;
      for (const { o, m, sprite } of blended) {
        stats.meshes++;
        if (sprite) { drawSprite(o, materialEntry(m), camera); continue; }
        const inst = o.isInstancedMesh ? instanceMatrices(o) : [o.matrixWorld.elements];
        for (const w of inst) {
          const mat = materialEntry(m);
          o._bt_det = w[0] * (w[5] * w[10] - w[6] * w[9]) - w[1] * (w[4] * w[10] - w[6] * w[8]) + w[2] * (w[4] * w[9] - w[5] * w[8]);
          vertexStage(o, w, mat);
          fwdSrc = opaqueHDR;
          forEachTriangle(o, mat, fwdRaster);
        }
      }
    }
    t = lap('forward', t);

    // output
    const tm = state.toneMapping, ex = state.exposure;
    for (let i = 0; i < N; i++) {
      tonemap(tm, ex, hdr[i * 3], hdr[i * 3 + 1], hdr[i * 3 + 2], C3);
      out8[i * 4] = enc(C3[0]); out8[i * 4 + 1] = enc(C3[1]); out8[i * 4 + 2] = enc(C3[2]); out8[i * 4 + 3] = 255;
    }
    lap('output', t);
    stats.ms = performance.now() - t0;
    return out8;
  }

  // G-buffer raster callback
  let curMat = null, curFront = true;
  function gPixel(idx, z) {
    const mat = curMat;
    evalSurface(mat, curFront);
    if (mat.alphaTest > 0 && SURF.a < mat.alphaTest) return;
    depth[idx] = z; // the G-buffer needs depth to reconstruct position even when depthWrite is off
    gM[idx] = mat.idx;
    gN[idx * 3] = SURF.nx; gN[idx * 3 + 1] = SURF.ny; gN[idx * 3 + 2] = SURF.nz;
    gA[idx * 3] = SURF.r; gA[idx * 3 + 1] = SURF.g; gA[idx * 3 + 2] = SURF.b;
    gR[idx * 3] = SURF.rough; gR[idx * 3 + 1] = SURF.metal; gR[idx * 3 + 2] = SURF.ao;
    if (gE) { gE[idx * 3] = SURF.er; gE[idx * 3 + 1] = SURF.eg; gE[idx * 3 + 2] = SURF.eb; }
  }
  // three flips the shading normal on back faces (DoubleSide and BackSide): faceDirection = gl_FrontFacing ? 1 : -1
  function gRaster(T, front, mat) { curMat = mat; curFront = front; rasterize(T, gPixel, mat.depthTest); }

  // forward raster callback (transparent / transmissive)
  let fwdSrc = null;
  function fPixel(idx, z) {
    const mat = curMat;
    evalSurface(mat, curFront);
    const px = A[11], py = A[12], pz = A[13];
    // transmission replaces diffuse (three: totalDiffuse = mix(totalDiffuse, transmitted, transmission))
    const albR = SURF.r, albG = SURF.g, albB = SURF.b, tr = mat.transmission;
    if (tr > 0) { SURF.r *= 1 - tr; SURF.g *= 1 - tr; SURF.b *= 1 - tr; }
    let a = shade(mat, px, py, pz);
    let r = C3[0], g = C3[1], b = C3[2];
    if (mat.transmission > 0 && fwdSrc) {
      // refract the view ray through the surface, march `thickness`, and sample the opaque image there
      let vx = px - camPos[0], vy = py - camPos[1], vz = pz - camPos[2]; const vl = Math.hypot(vx, vy, vz) || 1; vx /= vl; vy /= vl; vz /= vl;
      const nx = SURF.nx, ny = SURF.ny, nz = SURF.nz, eta = 1 / mat.ior, ci = -(nx * vx + ny * vy + nz * vz), k = 1 - eta * eta * (1 - ci * ci);
      let tx = vx, ty = vy, tz = vz;
      if (k > 0) { const s = eta * ci - Math.sqrt(k); tx = eta * vx + s * nx; ty = eta * vy + s * ny; tz = eta * vz + s * nz; }
      const th = Math.max(mat.thickness, 0.001), ex = px + tx * th, ey = py + ty * th, ez = pz + tz * th, m = VP;
      const cw = m[3] * ex + m[7] * ey + m[11] * ez + m[15];
      let sx = ((m[0] * ex + m[4] * ey + m[8] * ez + m[12]) / cw * 0.5 + 0.5) * W, sy = (0.5 - (m[1] * ex + m[5] * ey + m[9] * ez + m[13]) / cw * 0.5) * H;
      sx = Math.min(W - 1, Math.max(0, sx | 0)); sy = Math.min(H - 1, Math.max(0, sy | 0));
      const j = (sy * W + sx) * 3;
      // Beer-Lambert attenuation over the thickness, tinted by the base colour
      const att = (c) => (mat.attDist === Infinity ? 1 : Math.pow(c, th / mat.attDist));
      const nv = Math.max(ci, 0), F = 0.04 + 0.96 * Math.pow(1 - nv, 5), T = tr * (1 - F) * (1 - SURF.metal);
      r += fwdSrc[j] * albR * att(mat.attColor[0]) * T; g += fwdSrc[j + 1] * albG * att(mat.attColor[1]) * T; b += fwdSrc[j + 2] * albB * att(mat.attColor[2]) * T;
      a = 1;
    }
    if (!mat.colorWrite) return;
    const o = idx * 3;
    if (mat.transmission > 0) {
      // remove the diffuse that transmission replaced (three: diffuse *= 1 - transmission); approximate by mixing
      hdr[o] = r; hdr[o + 1] = g; hdr[o + 2] = b;
    } else { hdr[o] = hdr[o] * (1 - a) + r * a; hdr[o + 1] = hdr[o + 1] * (1 - a) + g * a; hdr[o + 2] = hdr[o + 2] * (1 - a) + b * a; }
    if (mat.depthWrite && !mat.transparent) depth[idx] = z;
    if (mat.transmission > 0 && mat.depthWrite) depth[idx] = z;
  }
  function fwdRaster(T, front, mat) {
    curMat = mat; curFront = mat.side === 1 ? false : front;
    // transmissive surfaces: only the front faces (three renders back faces first into the transmission pass)
    if (mat.transmission > 0 && !front) return;
    rasterize(T, fPixel, mat.depthTest);
  }
  function linesFromTriangles(o, mat) {
    // wireframe: three draws triangle edges as 1px lines
    const geo = o.geometry, idx = geo.index ? geo.index.array : null, n = geo.attributes.position.count, cnt = idx ? idx.length : n;
    const fake = { geometry: { attributes: { position: geo.attributes.position, color: geo.attributes.color }, index: { array: (() => { const a = new Uint32Array(cnt * 2); for (let t = 0; t + 2 < cnt; t += 3) { const v = idx ? [idx[t], idx[t + 1], idx[t + 2]] : [t, t + 1, t + 2]; a.set([v[0], v[1], v[1], v[2], v[2], v[0]], t * 2); } return a; })() } }, matrixWorld: o.matrixWorld, isLineSegments: true };
    pendingWire.push({ o: fake, mat });
  }
  const pendingWire = [];

  // Sprite: a camera-facing quad built like three's sprite vertex shader (center, rotation, sizeAttenuation)
  const SPRITE_IDX = { array: new Uint16Array([0, 1, 2, 0, 2, 3]), count: 6 };
  function drawSprite(o, mat, camera) {
    const mw = o.matrixWorld.elements, V = camera.matrixWorldInverse.elements, IV = camera.matrixWorld.elements;
    const mv = [V[0] * mw[12] + V[4] * mw[13] + V[8] * mw[14] + V[12], V[1] * mw[12] + V[5] * mw[13] + V[9] * mw[14] + V[13], V[2] * mw[12] + V[6] * mw[13] + V[10] * mw[14] + V[14]];
    let sx = Math.hypot(mw[0], mw[1], mw[2]), sy = Math.hypot(mw[4], mw[5], mw[6]);
    if (mat.m.sizeAttenuation === false && camera.isPerspectiveCamera) { sx *= -mv[2]; sy *= -mv[2]; }
    const rot = mat.m.rotation ?? 0, cr = Math.cos(rot), sr = Math.sin(rot), cx = o.center?.x ?? 0.5, cy = o.center?.y ?? 0.5;
    const corners = [[-0.5, -0.5, 0, 0], [0.5, -0.5, 1, 0], [0.5, 0.5, 1, 1], [-0.5, 0.5, 0, 1]];
    ensure(4);
    for (let k = 0; k < 4; k++) {
      const [px0, py0, u, v] = corners[k], ax = (px0 - (cx - 0.5)) * sx, ay = (py0 - (cy - 0.5)) * sy;
      const vx = mv[0] + cr * ax - sr * ay, vy = mv[1] + sr * ax + cr * ay, vz = mv[2];
      const wx = IV[0] * vx + IV[4] * vy + IV[8] * vz + IV[12], wy = IV[1] * vx + IV[5] * vy + IV[9] * vz + IV[13], wz = IV[2] * vx + IV[6] * vy + IV[10] * vz + IV[14];
      const b = k * VS, m = VP;
      VB[b] = m[0] * wx + m[4] * wy + m[8] * wz + m[12]; VB[b + 1] = m[1] * wx + m[5] * wy + m[9] * wz + m[13]; VB[b + 2] = m[2] * wx + m[6] * wy + m[10] * wz + m[14]; VB[b + 3] = m[3] * wx + m[7] * wy + m[11] * wz + m[15];
      VB[b + 4] = 0; VB[b + 5] = 0; VB[b + 6] = 1; VB[b + 7] = VB[b + 9] = u; VB[b + 8] = VB[b + 10] = v;
      VB[b + 11] = VB[b + 12] = VB[b + 13] = VB[b + 14] = 1; VB[b + 15] = wx; VB[b + 16] = wy; VB[b + 17] = wz;
    }
    mat.side = 2; mat.kind = 'unlit';
    o._bt_det = 1;
    const fake = { geometry: { attributes: { position: { count: 4 } }, index: SPRITE_IDX, groups: [], drawRange: { start: 0, count: Infinity } }, material: mat.m, _bt_det: 1 };
    fwdSrc = null;
    forEachTriangle(fake, mat, fwdRaster);
  }

  return { render, width: W, height: H, stats, state, get color() { return out8; }, depth };
}
