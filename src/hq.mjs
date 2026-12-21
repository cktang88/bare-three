// hq: a deferred, per-pixel CPU renderer for three.js scenes (plain JS, no deps).
//
// Pass 1  shadow maps: depth from each shadow-casting directional/spot light (light.shadow.camera), near-clipped,
//         honouring drawRange/groups and alphaTest (map alpha × alphaMap.g, as three's shadow pass)
// Pass 2  G-buffer: rasterize opaque meshes front to back with perspective-correct normals/uvs/vertex colours,
//         sample all material maps there (map, normalMap, roughnessMap, metalnessMap, aoMap, emissiveMap,
//         alphaMap + alphaTest), write depth + normal + albedo + roughness/metalness/ao + material id (+ emissive).
//         Meshes and instances are culled against the frustum by bounding sphere; skinned/morphed meshes are
//         deformed once per frame (positions and normals) and reused by every pass.
// Pass 3  shading: every covered pixel shaded once with three's physical model: direct lights (+ PCF shadows),
//         hemisphere/ambient lights (diffuse and, since three r188, specular), image-based lighting from
//         scene.environment (SH irradiance + prefiltered radiance, split-sum DFG + multi-scattering as in three),
//         multi-bounce AO, clearcoat, fog (view-space depth). opts.revision picks the model: r188+ (ambient/hemi
//         specular, multi-bounce AO, LightProbe ignored) or r186/r187 (LightProbe irradiance, single-bounce AO).
//         Empty pixels get the background (colour, equirect/cube texture with blurriness/intensity/rotation, or
//         2D texture).
// Pass 4  forward: transparent and transmissive meshes, shaded per pixel and blended in linear HDR, back to
//         front (transparent DoubleSide: back faces, then front faces, as three); transmission samples the opaque
//         HDR image through a refracted ray (three's screen-space approach). Lines, line segments, points and
//         wireframes are drawn here too (helpers!), clipped against the frustum and fogged.
// Output  tone mapping (none | linear | reinhard | cineon | aces | agx | neutral, three's formulas) + sRGB encode.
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
const EMPTY = 0xffffffff; // material id of an uncovered G-buffer pixel

// tone mapping: names, or three's constants (NoToneMapping 0 ... NeutralToneMapping 7)
const TM_NONE = 0, TM_LINEAR = 1, TM_REINHARD = 2, TM_CINEON = 3, TM_ACES = 4, TM_AGX = 6, TM_NEUTRAL = 7;
const TONE = new Map([['none', TM_NONE], ['linear', TM_LINEAR], ['reinhard', TM_REINHARD], ['cineon', TM_CINEON], ['aces', TM_ACES], ['agx', TM_AGX], ['neutral', TM_NEUTRAL],
  [0, TM_NONE], [1, TM_LINEAR], [2, TM_REINHARD], [3, TM_CINEON], [4, TM_ACES], [6, TM_AGX], [7, TM_NEUTRAL]]);
function toneId(name) {
  const t = TONE.get(name);
  if (t === undefined) throw new Error(`[bare-three] hq: unknown toneMapping ${JSON.stringify(name)} (use none, linear, reinhard, cineon, aces, agx or neutral)`);
  return t;
}

function tonemap(mode, exposure, r, g, b, out) {
  if (mode === TM_NONE) { out[0] = r; out[1] = g; out[2] = b; return; }
  r *= exposure; g *= exposure; b *= exposure;
  if (mode === TM_ACES) {
    const k = 1 / 0.6; r *= k; g *= k; b *= k;
    let x = 0.59719 * r + 0.35458 * g + 0.04823 * b, y = 0.07600 * r + 0.90834 * g + 0.01566 * b, z = 0.02840 * r + 0.13383 * g + 0.83777 * b;
    x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081);
    y = (y * (y + 0.0245786) - 0.000090537) / (y * (0.983729 * y + 0.4329510) + 0.238081);
    z = (z * (z + 0.0245786) - 0.000090537) / (z * (0.983729 * z + 0.4329510) + 0.238081);
    out[0] = 1.60475 * x - 0.53108 * y - 0.07367 * z; out[1] = -0.10208 * x + 1.10813 * y - 0.00605 * z; out[2] = -0.00327 * x - 0.07276 * y + 1.07602 * z; return;
  }
  if (mode === TM_AGX) { agx(r, g, b, out); return; }
  if (mode === TM_REINHARD) { out[0] = r / (1 + r); out[1] = g / (1 + g); out[2] = b / (1 + b); return; }
  if (mode === TM_CINEON) { // three's OptimizedCineonToneMapping (its result is already display-referred; we re-encode)
    const f = (c) => { c = Math.max(0, c - 0.004); return Math.pow((c * (6.2 * c + 0.5)) / (c * (6.2 * c + 1.7) + 0.06), 2.2); };
    out[0] = f(r); out[1] = f(g); out[2] = f(b); return;
  }
  if (mode === TM_NEUTRAL) { // three's NeutralToneMapping (Khronos PBR neutral)
    const startC = 0.8 - 0.04, desat = 0.15, x = Math.min(r, g, b), off = x < 0.08 ? x - 6.25 * x * x : 0.04;
    r -= off; g -= off; b -= off; const peak = Math.max(r, g, b);
    if (peak >= startC) { const d = 1 - startC, np = 1 - d * d / (peak + d - startC), s = np / peak; r *= s; g *= s; b *= s; const gg = 1 - 1 / (desat * (peak - np) + 1); r += (np - r) * gg; g += (np - g) * gg; b += (np - b) * gg; }
  }
  out[0] = r; out[1] = g; out[2] = b;
}
// three's agxToneMapping (src/nodes/display/ToneMappingFunctions.js); mat3(a, b, c) takes columns
const AGX_MIN = -12.47393, AGX_MAX = 4.026069;
const agxCurve = (x) => { x = x < 0 ? 0 : x > 1 ? 1 : x; const x2 = x * x, x4 = x2 * x2; return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232; };
const agxLog = (v) => (Math.log2(Math.max(v, 1e-10)) - AGX_MIN) / (AGX_MAX - AGX_MIN);
function agx(r, g, b, out) {
  // linear sRGB -> linear Rec.2020
  const x0 = 0.6274 * r + 0.3293 * g + 0.0433 * b, y0 = 0.0691 * r + 0.9195 * g + 0.0113 * b, z0 = 0.0164 * r + 0.0880 * g + 0.8956 * b;
  // inset
  let x = agxCurve(agxLog(0.856627153315983 * x0 + 0.0951212405381588 * y0 + 0.0482516061458583 * z0));
  let y = agxCurve(agxLog(0.137318972929847 * x0 + 0.761241990602591 * y0 + 0.101439036467562 * z0));
  let z = agxCurve(agxLog(0.11189821299995 * x0 + 0.0767994186031903 * y0 + 0.811302368396859 * z0));
  // outset, 2.2 power
  const xo = 1.1271005818144368 * x - 0.11060664309660323 * y - 0.016493938717834573 * z;
  const yo = -0.1413297634984383 * x + 1.157823702216272 * y - 0.016493938717834257 * z;
  const zo = -0.14132976349843826 * x - 0.11060664309660294 * y + 1.2519364065950405 * z;
  x = Math.pow(Math.max(0, xo), 2.2); y = Math.pow(Math.max(0, yo), 2.2); z = Math.pow(Math.max(0, zo), 2.2);
  // linear Rec.2020 -> linear sRGB, clamp
  const c = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
  out[0] = c(1.6605 * x - 0.5876 * y - 0.0728 * z); out[1] = c(-0.1246 * x + 1.1329 * y - 0.0083 * z); out[2] = c(-0.0182 * x - 0.1006 * y + 1.1187 * z);
}

function mul4(a, b, o = new Float64Array(16)) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b0 + a[4 + r] * b1 + a[8 + r] * b2 + a[12 + r] * b3;
  }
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
/** Inverse transpose of the upper 3x3 of m (column-major), into o. */
function normalMat(m, o) {
  const a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C || 1, k = 1 / det;
  o[0] = A * k; o[1] = B * k; o[2] = C * k; o[3] = -(b * i - c * h) * k; o[4] = (a * i - c * g) * k; o[5] = -(a * h - b * g) * k; o[6] = (b * f - c * e) * k; o[7] = -(a * f - c * d) * k; o[8] = (a * e - b * d) * k;
  return o;
}
const det3 = (w) => w[0] * (w[5] * w[10] - w[6] * w[9]) - w[1] * (w[4] * w[10] - w[6] * w[8]) + w[2] * (w[4] * w[9] - w[5] * w[8]);

/**
 * Environment lookup rotation for a three Euler (any order): three samples environments with
 * makeRotationFromEuler(rotation).transpose() (MaterialProperties / SceneProperties), so this returns that
 * transposed matrix, row-major 3x3. null for the identity.
 */
function envRotation(e) {
  if (!e || (e.x === 0 && e.y === 0 && e.z === 0)) return null;
  const a = Math.cos(e.x), b = Math.sin(e.x), c = Math.cos(e.y), d = Math.sin(e.y), ee = Math.cos(e.z), f = Math.sin(e.z);
  const te = new Float64Array(11); // Matrix4 column-major indices 0..10 (same formulas as Matrix4.makeRotationFromEuler)
  const order = e.order ?? 'XYZ';
  if (order === 'XYZ') {
    const ae = a * ee, af = a * f, be = b * ee, bf = b * f;
    te[0] = c * ee; te[4] = -c * f; te[8] = d; te[1] = af + be * d; te[5] = ae - bf * d; te[9] = -b * c; te[2] = bf - ae * d; te[6] = be + af * d; te[10] = a * c;
  } else if (order === 'YXZ') {
    const ce = c * ee, cf = c * f, de = d * ee, df = d * f;
    te[0] = ce + df * b; te[4] = de * b - cf; te[8] = a * d; te[1] = a * f; te[5] = a * ee; te[9] = -b; te[2] = cf * b - de; te[6] = df + ce * b; te[10] = a * c;
  } else if (order === 'ZXY') {
    const ce = c * ee, cf = c * f, de = d * ee, df = d * f;
    te[0] = ce - df * b; te[4] = -a * f; te[8] = de + cf * b; te[1] = cf + de * b; te[5] = a * ee; te[9] = df - ce * b; te[2] = -a * d; te[6] = b; te[10] = a * c;
  } else if (order === 'ZYX') {
    const ae = a * ee, af = a * f, be = b * ee, bf = b * f;
    te[0] = c * ee; te[4] = be * d - af; te[8] = ae * d + bf; te[1] = c * f; te[5] = bf * d + ae; te[9] = af * d - be; te[2] = -d; te[6] = b * c; te[10] = a * c;
  } else if (order === 'YZX') {
    const ac = a * c, ad = a * d, bc = b * c, bd = b * d;
    te[0] = c * ee; te[4] = bd - ac * f; te[8] = bc * f + ad; te[1] = f; te[5] = a * ee; te[9] = -b * ee; te[2] = -d * ee; te[6] = ad * f + bc; te[10] = ac - bd * f;
  } else if (order === 'XZY') {
    const ac = a * c, ad = a * d, bc = b * c, bd = b * d;
    te[0] = c * ee; te[4] = -f; te[8] = d * ee; te[1] = ac * f + bd; te[5] = a * ee; te[9] = ad * f - bc; te[2] = bc * f - ad; te[6] = b * ee; te[10] = bd * f + ac;
  } else return null;
  // transpose: row r of R^T is column r of R
  return [te[0], te[1], te[2], te[4], te[5], te[6], te[8], te[9], te[10]];
}

/** Six world-space frustum planes (a,b,c,d; inside when a·x + d >= 0) of a view-projection matrix. */
function frustumPlanes(m, zMin, out) {
  const set = (k, s0, r0, s1, r1) => { // plane = s0*row(r0) + s1*row(r1)
    let a = s0 * m[r0] + s1 * m[r1], b = s0 * m[4 + r0] + s1 * m[4 + r1], c = s0 * m[8 + r0] + s1 * m[8 + r1], d = s0 * m[12 + r0] + s1 * m[12 + r1];
    const l = Math.sqrt(a * a + b * b + c * c) || 1; out[k * 4] = a / l; out[k * 4 + 1] = b / l; out[k * 4 + 2] = c / l; out[k * 4 + 3] = d / l;
  };
  set(0, 1, 3, 1, 0); set(1, 1, 3, -1, 0); set(2, 1, 3, 1, 1); set(3, 1, 3, -1, 1); set(5, 1, 3, -1, 2);
  if (zMin === 0) set(4, 0, 3, 1, 2); else set(4, 1, 3, 1, 2);
  return out;
}
/** Bounding sphere s = [cx, cy, cz, r] (local) under world matrix w against planes PL. */
function sphereVisible(PL, w, s) {
  if (s[3] < 0) return false;
  const x = s[0], y = s[1], z = s[2];
  const cx = w[0] * x + w[4] * y + w[8] * z + w[12], cy = w[1] * x + w[5] * y + w[9] * z + w[13], cz = w[2] * x + w[6] * y + w[10] * z + w[14];
  const r = s[3] * Math.sqrt(Math.max(w[0] * w[0] + w[1] * w[1] + w[2] * w[2], w[4] * w[4] + w[5] * w[5] + w[6] * w[6], w[8] * w[8] + w[9] * w[9] + w[10] * w[10]));
  for (let k = 0; k < 24; k += 4) if (PL[k] * cx + PL[k + 1] * cy + PL[k + 2] * cz + PL[k + 3] < -r) return false;
  return true;
}

/** Attribute view: typed array + stride/offset/normalisation scale, for fast reads. */
function view(attr) {
  if (!attr) return null;
  const inter = attr.isInterleavedBufferAttribute, arr = inter ? attr.data.array : attr.array;
  let scale = 1;
  if (attr.normalized) scale = arr instanceof Uint8Array ? 1 / 255 : arr instanceof Uint16Array ? 1 / 65535 : arr instanceof Int8Array ? 1 / 127 : arr instanceof Int16Array ? 1 / 32767 : 1;
  return { arr, stride: inter ? attr.data.stride : attr.itemSize, off: inter ? attr.offset : 0, scale, size: attr.itemSize };
}

/** First/last vertex (or index) drawn for a geometry and an optional group, as three's renderer intersects them. */
function drawSpan(geo, group, out) {
  const n = geo.index ? geo.index.count : geo.attributes.position.count, dr = geo.drawRange;
  let s = Math.max(0, dr.start), e = dr.count === Infinity ? n : Math.min(n, dr.start + dr.count);
  if (group) { s = Math.max(s, group.start); e = Math.min(e, group.start + group.count); }
  out[0] = s; out[1] = Math.min(e, n);
  return out[1] > out[0];
}

// per-vertex attribute layout for raster (perspective-divided by w at setup):
// 0 sx 1 sy 2 z 3 1/w | 4 nx 5 ny 6 nz | 7 u 8 v | 9 u1 10 v1 | 11 r 12 g 13 b 14 a | 15 wx 16 wy 17 wz
// The interpolated block A (attributes 4..17) is: 0-2 normal, 3-4 uv, 5-6 uv1, 7-10 colour, 11-13 world position.
const VS = 18, NATTR = 14;

export function createHQRenderer(opts) {
  const W = opts.width | 0, H = opts.height | 0, N = W * H;
  // which three lighting model to match: the scene's three revision (runJob passes THREE.REVISION); default: latest
  const R188 = (parseInt(opts.revision ?? 188, 10) || 188) >= 188;
  // points: 'webgpu' draws 1px points like three's WebGPURenderer (PointsMaterial.size is ignored there);
  // 'webgl' honours size / sizeAttenuation like WebGLRenderer.
  const state = { toneMapping: opts.toneMapping ?? 'none', exposure: opts.exposure ?? 1, shadows: opts.shadows ?? true, shadowMax: opts.shadowMax ?? 1024, points: opts.points ?? 'webgpu' };
  toneId(state.toneMapping);
  // G-buffer
  const depth = new Float32Array(N), gN = new Float32Array(N * 3), gA = new Float32Array(N * 3), gR = new Float32Array(N * 3), gM = new Uint32Array(N);
  let gE = null; // emissive, allocated when a material emits
  const hdr = new Float32Array(N * 3); // shaded linear HDR
  const out8 = new Uint8ClampedArray(N * 4);
  const stats = { meshes: 0, triangles: 0, culled: 0, ms: 0, passes: {} };

  // ---------------------------------------------------------------- material table
  // One entry per (material, receiveShadow) per frame; instance colour is a per-draw albedo multiplier (IC*).
  let mats = [], ENTRY = new Map();
  let ICR = 1, ICG = 1, ICB = 1;
  function entry(m, variant) { // variant: 0 no receiveShadow, 1 receiveShadow, 2 sprite
    let v = ENTRY.get(m); if (!v) ENTRY.set(m, v = [null, null, null]);
    return v[variant] ?? (v[variant] = materialEntry(m, variant));
  }
  function materialEntry(m, variant) {
    const c = m.color ?? { r: 1, g: 1, b: 1 };
    const tex = (t) => { const s = getSampler(t); return s ? { s, m: uvTransform(t), ch: t.channel ?? 0 } : null; };
    const metal = m.metalness ?? 0;
    const e = {
      m, idx: mats.length, recv: variant === 1,
      kind: m.isMeshBasicMaterial || m.isMeshBasicNodeMaterial || m.isLineBasicMaterial || m.isPointsMaterial || m.isSpriteMaterial ? 'unlit'
        : m.isMeshNormalMaterial ? 'normal' : m.isMeshMatcapMaterial ? 'matcap' : m.isMeshLambertMaterial || m.isMeshLambertNodeMaterial ? 'lambert'
        : m.isMeshPhongMaterial || m.isMeshPhongNodeMaterial ? 'phong' : m.isMeshToonMaterial || m.isMeshToonNodeMaterial ? 'toon'
        : m.isMeshDepthMaterial ? 'depth' : 'physical',
      cr: c.r, cg: c.g, cb: c.b,
      opacity: m.opacity ?? 1, alphaTest: m.alphaTest ?? 0, transparent: !!m.transparent,
      rough: m.roughness ?? (m.shininess !== undefined ? Math.sqrt(2 / (m.shininess + 2)) : 1), metal,
      em: m.emissive ? [m.emissive.r * (m.emissiveIntensity ?? 1), m.emissive.g * (m.emissiveIntensity ?? 1), m.emissive.b * (m.emissiveIntensity ?? 1)] : null,
      map: tex(m.map), normalMap: tex(m.normalMap), roughMap: tex(m.roughnessMap), metalMap: tex(m.metalnessMap), aoMap: tex(m.aoMap), emMap: tex(m.emissiveMap), alphaMap: tex(m.alphaMap),
      matcap: tex(m.matcap), aoInt: m.aoMapIntensity ?? 1, normalScale: m.normalScale ? [m.normalScale.x, m.normalScale.y] : [1, 1],
      vcol: !!m.vertexColors, side: variant === 2 ? 2 : m.side ?? 0, flat: !!m.flatShading, fog: m.fog !== false && !m.isMeshDepthMaterial,
      depthTest: m.depthTest !== false, depthWrite: m.depthWrite !== false, colorWrite: m.colorWrite !== false,
      // environment: material.envMap (with envMapRotation) or, when null, scene.environment (environmentRotation)
      hasEnvMap: !!m.envMap, env: m.envMap ? getEnvironment(m.envMap) : null, envInt: m.envMapIntensity ?? 1, envRot: m.envMap ? envRotation(m.envMapRotation) : null,
      // physical extras
      ior: m.ior ?? 1.5, specInt: m.specularIntensity ?? 1, specColor: m.specularColor ? [m.specularColor.r, m.specularColor.g, m.specularColor.b] : [1, 1, 1],
      specularPhong: m.specular ? [m.specular.r, m.specular.g, m.specular.b] : null,
      clearcoat: m.clearcoat ?? 0, ccRough: m.clearcoatRoughness ?? 0,
      transmission: m.transmission ?? 0, thickness: m.thickness ?? 0, attColor: m.attenuationColor ? [m.attenuationColor.r, m.attenuationColor.g, m.attenuationColor.b] : [1, 1, 1], attDist: m.attenuationDistance ?? Infinity,
      wireframe: !!m.wireframe,
    };
    if (variant === 2) e.kind = 'unlit';
    // which interpolated attributes (indices into A) the pixel stage reads, and which need screen derivatives
    const texs = [e.map, e.normalMap, e.roughMap, e.metalMap, e.aoMap, e.emMap, e.alphaMap].filter(Boolean);
    const uv0 = texs.some((t) => t.ch !== 1), uv1 = texs.some((t) => t.ch === 1);
    const base = [0, 1, 2], ders = [];
    if (uv0) { base.push(3, 4); ders.push(3, 4); }
    if (uv1) { base.push(5, 6); ders.push(5, 6); }
    if (e.vcol) base.push(7, 8, 9, 10);
    const wp = [11, 12, 13];
    e.attrsG = Int8Array.from(e.normalMap ? base.concat(wp) : base); e.dersG = Int8Array.from(e.normalMap ? ders.concat(wp) : ders);
    e.attrsF = Int8Array.from(base.concat(wp)); e.dersF = e.dersG;
    if (e.em && (e.em[0] || e.em[1] || e.em[2]) || e.emMap) { if (!gE) gE = new Float32Array(N * 3); }
    mats.push(e);
    return e;
  }

  // ---------------------------------------------------------------- per-object prep (views, deformation, bounds)
  // Static geometry data (attribute views, index, bounding sphere) is cached per geometry across frames and
  // revalidated by attribute identity and version; skinned/morphed meshes get a per-frame deformed copy.
  const GEO = new WeakMap(); let geoUid = 0;
  const ver = (a) => (a ? (a.isInterleavedBufferAttribute ? a.data.version : a.version) : -1);
  const arrOf = (a) => (a ? (a.isInterleavedBufferAttribute ? a.data.array : a.array) : null);
  function geoStatic(geo, wantSphere) {
    const at = geo.attributes, pos = at.position, nor = at.normal, uv = at.uv, uv1 = at.uv1 ?? at.uv2, col = at.color, idx = geo.index;
    let s = GEO.get(geo);
    if (!s || s.pos !== pos || s.posV !== ver(pos) || s.posA !== arrOf(pos) || s.nor !== nor || s.norV !== ver(nor) || s.uv !== uv || s.uvV !== ver(uv) || s.uv1 !== uv1 || s.uv1V !== ver(uv1)
      || s.col !== col || s.colV !== ver(col) || s.idx !== idx || s.idxV !== ver(idx) || s.idxA !== arrOf(idx)) {
      s = { pos, posV: ver(pos), posA: arrOf(pos), nor, norV: ver(nor), uv, uvV: ver(uv), uv1, uv1V: ver(uv1), col, colV: ver(col), idx, idxV: ver(idx), idxA: arrOf(idx),
        n: pos.count, P: view(pos), N: view(nor), U0: view(uv), U1: view(uv1), C: view(col), index: idx ? idx.array : null, sphere: null, bs: null, uid: ++geoUid };
      GEO.set(geo, s);
    }
    if (wantSphere) {
      if (!geo.boundingSphere) geo.computeBoundingSphere();
      const b = geo.boundingSphere;
      if (b !== s.bs || !s.sphere || s.sphere[0] !== b.center.x || s.sphere[1] !== b.center.y || s.sphere[2] !== b.center.z || s.sphere[3] !== b.radius) { s.bs = b; s.sphere = b ? [b.center.x, b.center.y, b.center.z, b.radius] : null; }
    }
    return s;
  }
  let PREP = new Map();
  function prepare(o) {
    const geo = o.geometry;
    const morph = geo.morphAttributes?.position && o.morphTargetInfluences?.some((x) => x);
    if (!(o.isSkinnedMesh && o.skeleton) && !morph) return geoStatic(geo, !o.isBatchedMesh);
    let p = PREP.get(o); if (p) return p;
    const s = geoStatic(geo, false);
    p = { n: s.n, P: s.P, N: s.N, U0: s.U0, U1: s.U1, C: s.C, index: s.index, sphere: null };
    deform(o, p);
    PREP.set(o, p);
    return p;
  }
  /** Morph targets then skinning (three's order and formulas), for positions and normals; once per frame. */
  function deform(o, p) {
    const geo = o.geometry, n = p.n, P = p.P, Nv = p.N;
    const pos = new Float32Array(n * 3), nor = Nv ? new Float32Array(n * 3) : null;
    const read = (V, out) => { for (let i = 0; i < n; i++) { const j = i * V.stride + V.off; out[i * 3] = V.arr[j] * V.scale; out[i * 3 + 1] = V.arr[j + 1] * V.scale; out[i * 3 + 2] = V.arr[j + 2] * V.scale; } };
    read(P, pos); if (nor) read(Nv, nor);
    const infl = o.morphTargetInfluences, rel = geo.morphTargetsRelative, mp = geo.morphAttributes?.position, mn = geo.morphAttributes?.normal;
    const addMorph = (out, M, B, f) => {
      for (let i = 0; i < n; i++) {
        const j = i * M.stride + M.off, k = i * B.stride + B.off;
        for (let c = 0; c < 3; c++) out[i * 3 + c] += f * (rel ? M.arr[j + c] * M.scale : M.arr[j + c] * M.scale - B.arr[k + c] * B.scale);
      }
    };
    if (infl) for (let t = 0; t < infl.length; t++) {
      const f = infl[t]; if (!f) continue;
      if (mp?.[t]) addMorph(pos, view(mp[t]), P, f);
      if (nor && mn?.[t]) addMorph(nor, view(mn[t]), Nv, f);
    }
    const SI = view(geo.attributes.skinIndex), SW = view(geo.attributes.skinWeight);
    if (o.isSkinnedMesh && o.skeleton && SI && SW) {
      // skinMatrix_b = bindMatrixInverse · bone.matrixWorld · boneInverse · bindMatrix; normals use its 3x3 (w = 0)
      const sk = o.skeleton, nb = sk.bones.length, bm = o.bindMatrix.elements, bmi = o.bindMatrixInverse.elements;
      const BM = new Float64Array(nb * 16), t1 = new Float64Array(16), t2 = new Float64Array(16), t3 = new Float64Array(16);
      for (let b = 0; b < nb; b++) {
        const bone = sk.bones[b]; if (!bone) continue;
        mul4(bone.matrixWorld.elements, sk.boneInverses[b].elements, t1); mul4(bmi, t1, t2); mul4(t2, bm, t3); BM.set(t3, b * 16);
      }
      for (let i = 0; i < n; i++) {
        const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
        const nx = nor ? nor[i * 3] : 0, ny = nor ? nor[i * 3 + 1] : 0, nz = nor ? nor[i * 3 + 2] : 0;
        let ox = 0, oy = 0, oz = 0, mx = 0, my = 0, mz = 0;
        const si = i * SI.stride + SI.off, sw = i * SW.stride + SW.off;
        for (let k = 0; k < 4; k++) {
          const wgt = SW.arr[sw + k] * SW.scale; if (!wgt) continue;
          const bi = SI.arr[si + k]; if (!(bi < nb)) continue;
          const b = bi * 16;
          ox += wgt * (BM[b] * x + BM[b + 4] * y + BM[b + 8] * z + BM[b + 12]); oy += wgt * (BM[b + 1] * x + BM[b + 5] * y + BM[b + 9] * z + BM[b + 13]); oz += wgt * (BM[b + 2] * x + BM[b + 6] * y + BM[b + 10] * z + BM[b + 14]);
          mx += wgt * (BM[b] * nx + BM[b + 4] * ny + BM[b + 8] * nz); my += wgt * (BM[b + 1] * nx + BM[b + 5] * ny + BM[b + 9] * nz); mz += wgt * (BM[b + 2] * nx + BM[b + 6] * ny + BM[b + 10] * nz);
        }
        pos[i * 3] = ox; pos[i * 3 + 1] = oy; pos[i * 3 + 2] = oz;
        if (nor) { nor[i * 3] = mx; nor[i * 3 + 1] = my; nor[i * 3 + 2] = mz; }
      }
    }
    p.P = { arr: pos, stride: 3, off: 0, scale: 1, size: 3 };
    if (nor) p.N = { arr: nor, stride: 3, off: 0, scale: 1, size: 3 };
    // bounds of the deformed vertices
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let i = 0; i < n * 3; i += 3) { const x = pos[i], y = pos[i + 1], z = pos[i + 2]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z; }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2; let r2 = 0;
    for (let i = 0; i < n * 3; i += 3) { const dx = pos[i] - cx, dy = pos[i + 1] - cy, dz = pos[i + 2] - cz, d = dx * dx + dy * dy + dz * dz; if (d > r2) r2 = d; }
    p.sphere = n ? [cx, cy, cz, Math.sqrt(r2)] : [0, 0, 0, -1];
  }
  const IW = new Float64Array(16), IT = new Float64Array(16), BSPH = [0, 0, 0, 0], SINK = { copy() { return this; } };
  /** World matrix of instance k (16 floats at k*16 of array im), into IW. */
  function instanceWorld(o, im, k) {
    for (let j = 0; j < 16; j++) IT[j] = im[k * 16 + j];
    return mul4(o.matrixWorld.elements, IT, IW);
  }
  /**
   * Visit each drawn copy of a mesh draw: plain meshes once, InstancedMesh per instance, BatchedMesh per visible
   * instance with its own geometry range. Culls each copy's bounding sphere against the planes PL, sets DET and
   * the instance colour (ICR/G/B), then calls fn(w, vs, ve, v0, v1): world matrix, index (or vertex) span to draw,
   * and the vertex range it reads. Returns the number of copies culled.
   */
  function forDraws(o, p, PL, vs, ve, fn) {
    let culled = 0;
    if (o.isBatchedMesh) {
      const info = o._instanceInfo, gis = o._geometryInfo, M = o._matricesTexture?.image?.data, C = o._colorsTexture?.image?.data;
      if (!info || !gis || !M) return 0;
      const cull = o.frustumCulled !== false && o.perObjectFrustumCulled !== false;
      for (let k = 0; k < info.length; k++) {
        const ii = info[k]; if (!ii || ii.active === false || ii.visible === false) continue;
        const gi = gis[ii.geometryIndex]; if (!gi || gi.active === false || !(gi.count > 0)) continue;
        const w = instanceWorld(o, M, k);
        if (cull) {
          let b = gi.boundingSphere; if (!b) { o.getBoundingSphereAt(ii.geometryIndex, SINK); b = gi.boundingSphere; } // computes and caches it on the geometry info
          if (b) { BSPH[0] = b.center.x; BSPH[1] = b.center.y; BSPH[2] = b.center.z; BSPH[3] = b.radius; if (!sphereVisible(PL, w, BSPH)) { culled++; continue; } }
        }
        DET = det3(w);
        if (C) { ICR = C[k * 4]; ICG = C[k * 4 + 1]; ICB = C[k * 4 + 2]; } else ICR = ICG = ICB = 1;
        fn(w, gi.start, gi.start + gi.count, gi.vertexStart, gi.vertexStart + gi.vertexCount);
      }
    } else {
      const inst = o.isInstancedMesh, count = inst ? o.count : 1, im = inst ? o.instanceMatrix.array : null, ic = inst && o.instanceColor ? o.instanceColor.array : null;
      const cull = o.frustumCulled !== false && !!p.sphere;
      for (let k = 0; k < count; k++) {
        const w = inst ? instanceWorld(o, im, k) : o.matrixWorld.elements;
        if (cull && !sphereVisible(PL, w, p.sphere)) { culled++; continue; }
        DET = det3(w);
        if (ic) { ICR = ic[k * 3]; ICG = ic[k * 3 + 1]; ICB = ic[k * 3 + 2]; } else ICR = ICG = ICB = 1;
        fn(w, vs, ve, 0, p.n);
      }
    }
    ICR = ICG = ICB = 1; DET = 1;
    return culled;
  }

  // ---------------------------------------------------------------- lights & shadows
  function gatherLights(scene) {
    const L = { amb: [0, 0, 0], hemi: [], dir: [], point: [], spot: [], probes: [] };
    const unit = (x, y, z) => { const l = Math.sqrt(x * x + y * y + z * z) || 1; return [x / l, y / l, z / l]; };
    scene.traverseVisible((o) => {
      if (!o.isLight) return;
      const c = o.color, I = o.intensity, e = o.matrixWorld.elements;
      if (o.isAmbientLight) { L.amb[0] += c.r * I; L.amb[1] += c.g * I; L.amb[2] += c.b * I; }
      else if (o.isLightProbe) { if (!R188) L.probes.push(o); } // r188 deprecated LightProbe: it contributes nothing
      else if (o.isHemisphereLight) L.hemi.push({ d: unit(e[12], e[13], e[14]), sky: [c.r * I, c.g * I, c.b * I], gnd: [o.groundColor.r * I, o.groundColor.g * I, o.groundColor.b * I] });
      else if (o.isDirectionalLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; L.dir.push({ d: unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), c: [c.r * I, c.g * I, c.b * I], shadow: shadowFor(o) }); }
      else if (o.isSpotLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; L.spot.push({ p: [e[12], e[13], e[14]], c: [c.r * I, c.g * I, c.b * I], dist: o.distance, decay: o.decay, d: unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), co: Math.cos(o.angle), ci: Math.cos(o.angle * (1 - o.penumbra)), shadow: shadowFor(o) }); }
      else if (o.isPointLight) L.point.push({ p: [e[12], e[13], e[14]], c: [c.r * I, c.g * I, c.b * I], dist: o.distance, decay: o.decay });
      else if (o.isRectAreaLight) { const k = o.width * o.height; L.point.push({ p: [e[12], e[13], e[14]], c: [c.r * I * k, c.g * I * k, c.b * I * k], dist: 0, decay: 2 }); }
    });
    return L;
  }

  let shadowCasters = [];
  const SHADOW_MAPS = new WeakMap(); // light -> { size, map }, reused across frames
  const SPL = new Float64Array(24), SM = new Float64Array(16), SPAN = [0, 0];
  function shadowFor(light) {
    if (!state.shadows || !light.castShadow || !light.shadow) return null;
    const sh = light.shadow;
    if (sh.updateMatrices) sh.updateMatrices(light); else { sh.camera.updateMatrixWorld(); }
    const cam = sh.camera; cam.updateProjectionMatrix?.();
    const size = Math.max(1, Math.min(state.shadowMax, sh.mapSize?.x ?? 512) | 0);
    let cached = SHADOW_MAPS.get(light);
    if (!cached || cached.size !== size) { cached = { size, map: new Float32Array(size * size) }; SHADOW_MAPS.set(light, cached); }
    const map = cached.map;
    const vp = mul4(cam.projectionMatrix.elements, cam.matrixWorldInverse.elements);
    const zMinS = cam.coordinateSystem === WEBGPU_CS ? 0 : -1;
    // three's shadow pass sees the shadow camera's layers, or the view camera's when it only has layer 0
    const mask = (cam.layers.mask & 0xfffffffe) === 0 ? CAMERA.layers.mask : cam.layers.mask;
    // Reuse last frame's map when nothing it depends on changed (exact signature: light, casters, their
    // transforms, geometry and instance data versions); skinned/morphed casters never match.
    const sig = shadowSignature(vp, size, zMinS, mask);
    if (!cached.sig || cached.sig.length !== sig.length || !sameSig(cached.sig, sig)) {
      map.fill(Infinity);
      frustumPlanes(vp, zMinS, SPL);
      for (const c of shadowCasters) if (c.o.layers.mask & mask) shadowDraw(c, vp, map, size, zMinS);
      cached.sig = sig.slice();
      stats.shadowMaps = (stats.shadowMaps ?? 0) + 1;
    }
    // world-space size of one shadow texel (ortho: constant; perspective: per unit distance), for normal-offset bias
    const texelWorld = cam.isOrthographicCamera ? (cam.right - cam.left) / cam.zoom / size : 2 * Math.tan((cam.fov ?? 50) * Math.PI / 360) / size;
    const e = light.matrixWorld.elements;
    // three adds shadow.bias to a [0,1] depth: WebGPU-convention shadow cameras already have NDC z in [0,1]; WebGL's
    // [-1,1] range spans twice as much, so the bias doubles there
    return { vp, map, size, bias: (sh.bias ?? 0) * (zMinS === 0 ? 1 : 2), normalBias: sh.normalBias ?? 0, texelWorld, persp: !cam.isOrthographicCamera, radius: Math.max(0, sh.radius ?? 1), lp: [e[12], e[13], e[14]] };
  }

  let SIG = new Float64Array(1024), sigN = 0;
  const sp = (v) => { if (sigN === SIG.length) { const t = new Float64Array(SIG.length * 2); t.set(SIG); SIG = t; } SIG[sigN++] = v; };
  const spm = (e) => { for (let k = 0; k < 16; k++) sp(e[k]); };
  const texSig = (t) => { if (!t) { sp(-1); return; } sp(t.id); sp(t.version); spm9(uvTransform(t)); sp(t.flipY ? 1 : 0); sp(t.channel ?? 0); };
  const spm9 = (e) => { for (let k = 0; k < 9; k++) sp(e[k]); };
  function shadowSignature(vp, size, zMinS, mask) {
    sigN = 0; sp(size); sp(zMinS); sp(mask); spm(vp);
    for (const { o, m, g } of shadowCasters) {
      if (!(o.layers.mask & mask)) continue;
      const p = prepare(o), geo = o.geometry;
      sp(o.id); sp(m.id); sp(p.uid ?? NaN); sp(g ? g.start : -1); sp(g ? g.count : -1); sp(geo.drawRange.start); sp(geo.drawRange.count);
      sp(o.frustumCulled === false ? 0 : 1); spm(o.matrixWorld.elements);
      if (p.sphere) for (let k = 0; k < 4; k++) sp(p.sphere[k]);
      const at = m.alphaTest ?? 0; sp(at);
      if (at > 0) { texSig(m.map); texSig(m.alphaMap); }
      if (o.isInstancedMesh) { sp(o.count); sp(o.instanceMatrix.version); }
      if (o.isBatchedMesh) {
        sp(o._matricesTexture?.version ?? NaN); sp(o.perObjectFrustumCulled === false ? 0 : 1);
        const info = o._instanceInfo ?? [], gis = o._geometryInfo ?? [];
        sp(info.length);
        for (let k = 0; k < info.length; k++) { const ii = info[k]; sp(ii && ii.active !== false && ii.visible !== false ? ii.geometryIndex : -1); }
        sp(gis.length);
        for (let k = 0; k < gis.length; k++) { const gi = gis[k]; if (!gi) { sp(-1); continue; } sp(gi.active === false ? 0 : 1); sp(gi.start); sp(gi.count); sp(gi.vertexStart); sp(gi.vertexCount); }
      }
    }
    return SIG.subarray(0, sigN);
  }
  const sameSig = (a, b) => { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; };

  // shadow vertex buffer: clip x y z w, u0 v0 u1 v1 per vertex; polygon scratch for near clipping
  const SVS = 8;
  let scap = 0, SB = null;
  const SPA = new Float64Array(3 * SVS), SPB = new Float64Array(9 * SVS);
  const SALPHA = { at: 0, map: null, amap: null };
  function shadowDraw({ o, m, g }, vp, map, S, zMinS) {
    const geo = o.geometry, p = prepare(o);
    if (!drawSpan(geo, g, SPAN)) return;
    const vs = SPAN[0], ve = SPAN[1], n = p.n, idx = p.index;
    // cut-outs: three's shadow pass discards with alphaTest on map.a × alphaMap.g
    const at = m.alphaTest ?? 0;
    const smap = at > 0 && m.map ? getSampler(m.map) : null, samap = at > 0 && m.alphaMap ? getSampler(m.alphaMap) : null;
    const alpha = (smap || samap) ? SALPHA : null;
    if (alpha) {
      alpha.at = at;
      alpha.map = smap ? { s: smap, m: uvTransform(m.map), ch: m.map.channel ?? 0 } : null;
      alpha.amap = samap ? { s: samap, m: uvTransform(m.alphaMap), ch: m.alphaMap.channel ?? 0 } : null;
    }
    if (n > scap) { scap = Math.max(n, scap * 2, 4096); SB = new Float64Array(scap * SVS); }
    SH_ARGS.p = p; SH_ARGS.vp = vp; SH_ARGS.map = map; SH_ARGS.S = S; SH_ARGS.zMinS = zMinS; SH_ARGS.alpha = alpha; SH_ARGS.idx = idx;
    forDraws(o, p, SPL, vs, ve, shadowCopy);
  }
  const SH_ARGS = { p: null, vp: null, map: null, S: 0, zMinS: 0, alpha: null, idx: null };
  /** Shadow depth for one drawn copy (world matrix w) of the caster in SH_ARGS. */
  function shadowCopy(w, vs, ve, v0, v1) {
    const { p, vp, map, S, zMinS, alpha, idx } = SH_ARGS, P = p.P;
    const mm = mul4(vp, w, SM);
    for (let i = v0; i < v1; i++) {
      const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale, b = i * SVS;
      SB[b] = mm[0] * x + mm[4] * y + mm[8] * z + mm[12]; SB[b + 1] = mm[1] * x + mm[5] * y + mm[9] * z + mm[13];
      SB[b + 2] = mm[2] * x + mm[6] * y + mm[10] * z + mm[14]; SB[b + 3] = mm[3] * x + mm[7] * y + mm[11] * z + mm[15];
    }
    if (alpha) for (let i = v0; i < v1; i++) {
      const b = i * SVS, U0 = p.U0, U1 = p.U1;
      if (U0) { const j = i * U0.stride + U0.off; SB[b + 4] = U0.arr[j] * U0.scale; SB[b + 5] = U0.arr[j + 1] * U0.scale; } else SB[b + 4] = SB[b + 5] = 0;
      if (U1) { const j = i * U1.stride + U1.off; SB[b + 6] = U1.arr[j] * U1.scale; SB[b + 7] = U1.arr[j + 1] * U1.scale; } else { SB[b + 6] = SB[b + 4]; SB[b + 7] = SB[b + 5]; }
    }
    for (let v = vs; v + 3 <= ve; v += 3) {
      const a = idx ? idx[v] : v, b = idx ? idx[v + 1] : v + 1, c = idx ? idx[v + 2] : v + 2;
      let oc = 0x3f, near = false;
      for (let q = 0; q < 3; q++) {
        const s = (q === 0 ? a : q === 1 ? b : c) * SVS, x = SB[s], y = SB[s + 1], z = SB[s + 2], wq = SB[s + 3];
        const below = z < zMinS * wq; if (below) near = true;
        oc &= (x < -wq ? 1 : 0) | (x > wq ? 2 : 0) | (y < -wq ? 4 : 0) | (y > wq ? 8 : 0) | (below ? 16 : 0) | (z > wq ? 32 : 0);
      }
      if (oc) continue;
      if (!near && !alpha) { // fast path: project the three vertices straight into the scratch triangle
        for (let q = 0; q < 3; q++) {
          const s = (q === 0 ? a : q === 1 ? b : c) * SVS, o = q * SVS, iw = 1 / SB[s + 3];
          SPA[o] = (SB[s] * iw * 0.5 + 0.5) * S; SPA[o + 1] = (SB[s + 1] * iw * 0.5 + 0.5) * S; SPA[o + 2] = SB[s + 2] * iw; SPA[o + 3] = iw;
        }
        triDepth(SPA, 0, SVS, 2 * SVS, map, S, null);
        continue;
      }
      for (let q = 0; q < 3; q++) { const s = (q === 0 ? a : q === 1 ? b : c) * SVS; for (let j = 0; j < SVS; j++) SPA[q * SVS + j] = SB[s + j]; }
      let poly = SPA, pn = 3;
      if (near) { pn = clipNearPoly(SPA, 3, SPB, SVS, zMinS); poly = SPB; if (pn < 3) continue; }
      for (let q = 0; q < pn; q++) { // project: screen x y, depth, 1/w, attributes / w
        const s = q * SVS, iw = 1 / poly[s + 3];
        poly[s] = (poly[s] * iw * 0.5 + 0.5) * S; poly[s + 1] = (poly[s + 1] * iw * 0.5 + 0.5) * S; poly[s + 2] *= iw; poly[s + 3] = iw;
        if (alpha) for (let j = 4; j < SVS; j++) poly[s + j] *= iw;
      }
      for (let q = 1; q + 1 < pn; q++) triDepth(poly, 0, q * SVS, (q + 1) * SVS, map, S, alpha);
    }
  }
  const SS4 = new Float32Array(4);
  function triDepth(T, ia, ib, ic, map, S, alpha) {
    let ax = T[ia], ay = T[ia + 1], bx = T[ib], by = T[ib + 1], cx = T[ic], cy = T[ic + 1];
    let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if (!area || area !== area) return;
    if (area < 0) { let t = ib; ib = ic; ic = t; t = bx; bx = cx; cx = t; t = by; by = cy; cy = t; area = -area; }
    const az = T[ia + 2], bz = T[ib + 2], cz = T[ic + 2];
    const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5)), x1 = Math.min(S - 1, Math.floor(Math.max(ax, bx, cx) - 0.5));
    const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5)), y1 = Math.min(S - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
    if (x0 > x1 || y0 > y1) return;
    const inv = 1 / area;
    // depth plane and edge functions (w0: edge b-c, w1: edge c-a), as in rasterize
    const zdx = ((bz - az) * (cy - ay) - (cz - az) * (by - ay)) * inv, zdy = ((cz - az) * (bx - ax) - (bz - az) * (cx - ax)) * inv;
    const e0x = -(cy - by), e0y = cx - bx, e0c = (cy - by) * bx - (cx - bx) * by;
    const e1x = -(ay - cy), e1y = ax - cx, e1c = (ay - cy) * cx - (ax - cx) * cy;
    const e2x = -(by - ay), e2y = bx - ax, e2c = (by - ay) * ax - (bx - ax) * ay;
    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5; let lo = x0, hi = x1, c, t;
      c = e0y * py + e0c; if (e0x > 0) { t = Math.ceil(-c / e0x - 0.5); if (t > lo) lo = t; } else if (e0x < 0) { t = Math.floor(-c / e0x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e1y * py + e1c; if (e1x > 0) { t = Math.ceil(-c / e1x - 0.5); if (t > lo) lo = t; } else if (e1x < 0) { t = Math.floor(-c / e1x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e2y * py + e2c; if (e2x > 0) { t = Math.ceil(-c / e2x - 0.5); if (t > lo) lo = t; } else if (e2x < 0) { t = Math.floor(-c / e2x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      const row = y * S, zr = az + zdy * (py - ay);
      for (let x = lo; x <= hi; x++) {
        const px = x + 0.5, z = zr + zdx * (px - ax), i = row + x;
        if (!(z < map[i])) continue;
        if (alpha) {
          const w0 = (e0x * px + e0y * py + e0c) * inv, w1 = (e1x * px + e1y * py + e1c) * inv, w2 = 1 - w0 - w1;
          const q = 1 / (T[ia + 3] * w0 + T[ib + 3] * w1 + T[ic + 3] * w2);
          let al = 1;
          for (let k = 0; k < 2; k++) {
            const tx = k === 0 ? alpha.map : alpha.amap; if (!tx) continue;
            const o = tx.ch === 1 ? 6 : 4, u0 = (T[ia + o] * w0 + T[ib + o] * w1 + T[ic + o] * w2) * q, v0 = (T[ia + o + 1] * w0 + T[ib + o + 1] * w1 + T[ic + o + 1] * w2) * q;
            const mt = tx.m; tx.s.sample(mt[0] * u0 + mt[3] * v0 + mt[6], mt[1] * u0 + mt[4] * v0 + mt[7], 0, SS4, 0);
            al *= k === 0 ? SS4[3] : SS4[1];
          }
          if (al < alpha.at) continue;
        }
        map[i] = z;
      }
    }
  }
  /** 0 = fully shadowed, 1 = lit. PCF over a 3x3 kernel spaced shadow.radius texels apart. */
  function shadowFactor(s, px, py, pz, nx, ny, nz) {
    // normal offset: 1.5 shadow texels (plus three's normalBias, in world units) along the surface normal
    let texel = s.texelWorld;
    if (s.persp) { const dx = px - s.lp[0], dy = py - s.lp[1], dz = pz - s.lp[2]; texel *= Math.sqrt(dx * dx + dy * dy + dz * dz); }
    const nb = 1.5 * texel + s.normalBias;
    const x = px + nx * nb, y = py + ny * nb, z = pz + nz * nb, m = s.vp;
    const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (cw <= 0) return 1;
    const u = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / cw * 0.5 + 0.5) * s.size, v = ((m[1] * x + m[5] * y + m[9] * z + m[13]) / cw * 0.5 + 0.5) * s.size;
    const d = (m[2] * x + m[6] * y + m[10] * z + m[14]) / cw + s.bias;
    if (u < 0 || v < 0 || u >= s.size || v >= s.size || d > 1) return 1;
    const S = s.size, r = s.radius, ui = u | 0, vi = v | 0, map = s.map;
    let lit = 0;
    for (let j = -1; j <= 1; j++) {
      const yi = Math.min(S - 1, Math.max(0, Math.round(vi + j * r))) * S;
      for (let i = -1; i <= 1; i++) { const xi = Math.min(S - 1, Math.max(0, Math.round(ui + i * r))); if (d <= map[yi + xi]) lit++; }
    }
    return lit / 9;
  }

  // ---------------------------------------------------------------- geometry stage
  let vcap = 0, VB = null;
  let SV = null; // per-vertex screen x, y, depth, 1/w (valid when w > 0), so shared vertices are projected once
  const ensure = (n) => { if (n > vcap) { vcap = Math.max(n, vcap * 2, 4096); VB = new Float32Array(vcap * VS); SV = new Float64Array(vcap * 4); STAMP = new Int32Array(vcap); } };
  let VP, VIEW, zMin, camPos, camDir, ortho, fog, DET = 1, CAMERA = null;
  const NM = new Float64Array(9), MVP = new Float64Array(16), FPL = new Float64Array(24);

  /** Transform one mesh (or instance) with world matrix w into VB (clip space + world attributes). */
  // Vertex stage: positions are transformed for every vertex of the copy (clip space + screen projection, for
  // culling); the other attributes (normal, uvs, colour, world position) only for vertices of triangles that get
  // rasterized, on first use (vattr), tracked by a per-copy stamp.
  let STAMP = null, stampId = 0;
  const VSRC = { P: null, N: null, U0: null, U1: null, C: null, w: null };
  function vertexStage(p, w, mat, v0 = 0, v1 = p.n) {
    const n = p.n; ensure(n);
    const P = p.P, m = mul4(VP, w, MVP);
    normalMat(w, NM);
    stampId++; VSRC.P = P; VSRC.N = p.N; VSRC.U0 = p.U0; VSRC.U1 = p.U1; VSRC.C = mat.vcol ? p.C : null; VSRC.w = w;
    for (let i = v0; i < v1; i++) {
      const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale;
      const b = i * VS;
      const cx = m[0] * x + m[4] * y + m[8] * z + m[12], cy = m[1] * x + m[5] * y + m[9] * z + m[13], cz = m[2] * x + m[6] * y + m[10] * z + m[14], cw = m[3] * x + m[7] * y + m[11] * z + m[15];
      VB[b] = cx; VB[b + 1] = cy; VB[b + 2] = cz; VB[b + 3] = cw; // clip space
      const iw = 1 / cw, sv = i * 4; SV[sv] = (cx * iw * 0.5 + 0.5) * W; SV[sv + 1] = (0.5 - cy * iw * 0.5) * H; SV[sv + 2] = cz * iw; SV[sv + 3] = iw;
    }
    return n;
  }
  /** Fill VB attributes 4..17 of vertex i for the current copy (once). */
  function vattr(i) {
    if (STAMP[i] === stampId) return;
    STAMP[i] = stampId;
    const { P, N: Nv, U0, U1, C: Cv, w } = VSRC, nm = NM, b = i * VS;
    const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale;
    VB[b + 15] = w[0] * x + w[4] * y + w[8] * z + w[12]; VB[b + 16] = w[1] * x + w[5] * y + w[9] * z + w[13]; VB[b + 17] = w[2] * x + w[6] * y + w[10] * z + w[14];
    if (Nv) {
      const j = i * Nv.stride + Nv.off, a = Nv.arr, k = Nv.scale, nx = a[j] * k, ny = a[j + 1] * k, nz = a[j + 2] * k;
      const tx = nm[0] * nx + nm[3] * ny + nm[6] * nz, ty = nm[1] * nx + nm[4] * ny + nm[7] * nz, tz = nm[2] * nx + nm[5] * ny + nm[8] * nz;
      const l = 1 / (Math.sqrt(tx * tx + ty * ty + tz * tz) || 1); VB[b + 4] = tx * l; VB[b + 5] = ty * l; VB[b + 6] = tz * l;
    } else { VB[b + 4] = 0; VB[b + 5] = 1; VB[b + 6] = 0; }
    if (U0) { const j = i * U0.stride + U0.off; VB[b + 7] = U0.arr[j] * U0.scale; VB[b + 8] = U0.arr[j + 1] * U0.scale; } else { VB[b + 7] = VB[b + 8] = 0; }
    if (U1) { const j = i * U1.stride + U1.off; VB[b + 9] = U1.arr[j] * U1.scale; VB[b + 10] = U1.arr[j + 1] * U1.scale; } else { VB[b + 9] = VB[b + 7]; VB[b + 10] = VB[b + 8]; }
    if (Cv) { const j = i * Cv.stride + Cv.off, a = Cv.arr, k = Cv.scale; VB[b + 11] = a[j] * k; VB[b + 12] = a[j + 1] * k; VB[b + 13] = a[j + 2] * k; VB[b + 14] = Cv.size === 4 ? a[j + 3] * k : 1; }
    else { VB[b + 11] = VB[b + 12] = VB[b + 13] = VB[b + 14] = 1; }
  }

  // triangle scratch (3 verts, then up to 9 after near clipping)
  const TA = new Float64Array(9 * VS), TB = new Float64Array(9 * VS), TV = new Float64Array(3 * VS);
  /** Sutherland-Hodgman against the near plane z >= zm*w; vertices of `stride` floats, clip xyzw first. */
  function clipNearPoly(inp, n, out, stride, zm) {
    let m = 0;
    for (let i = 0; i < n; i++) {
      const a = i * stride, b = ((i + 1) % n) * stride;
      const da = inp[a + 2] - zm * inp[a + 3], db = inp[b + 2] - zm * inp[b + 3];
      if (da >= 0) { for (let k = 0; k < stride; k++) out[m * stride + k] = inp[a + k]; m++; }
      if ((da >= 0) !== (db >= 0)) { const t = da / (da - db); for (let k = 0; k < stride; k++) out[m * stride + k] = inp[a + k] + (inp[b + k] - inp[a + k]) * t; m++; }
    }
    return m;
  }

  /**
   * Assemble the triangles of VB between vertex/index positions vs..ve: cull/clip, then call `raster(TV, front,
   * mat)` with screen-space vertices whose attributes 4..17 are pre-multiplied by 1/w. SIDE overrides mat.side
   * (for three's two-pass transparent DoubleSide) when >= 0.
   */
  let SIDE = -1;
  function forEachTriangle(index, vs, ve, mat, raster) {
    let drawn = 0;
    const side = SIDE >= 0 ? SIDE : mat.side;
    for (let v = vs; v + 3 <= ve; v += 3) {
      const i0 = index ? index[v] : v, i1 = index ? index[v + 1] : v + 1, i2 = index ? index[v + 2] : v + 2;
      // trivial reject on clip planes
      let oc = 0x3f;
      for (let k = 0; k < 3; k++) {
        const b2 = (k === 0 ? i0 : k === 1 ? i1 : i2) * VS, x = VB[b2], y = VB[b2 + 1], z = VB[b2 + 2], w = VB[b2 + 3];
        oc &= (x < -w ? 1 : 0) | (x > w ? 2 : 0) | (y < -w ? 4 : 0) | (y > w ? 8 : 0) | (z < zMin * w ? 16 : 0) | (z > w ? 32 : 0);
      }
      if (oc) continue;
      const b0 = i0 * VS, b1 = i1 * VS, b2 = i2 * VS;
      if (VB[b0 + 3] > 0 && VB[b1 + 3] > 0 && VB[b2 + 3] > 0 && VB[b0 + 2] >= zMin * VB[b0 + 3] && VB[b1 + 2] >= zMin * VB[b1 + 3] && VB[b2 + 2] >= zMin * VB[b2 + 3]) {
        // fast path (no near clipping): cull back faces and triangles that cover no pixel centre before any setup
        const s0 = i0 * 4, s1 = i1 * 4, s2 = i2 * 4, ax = SV[s0], ay = SV[s0 + 1], bx = SV[s1], by = SV[s1 + 1], cx = SV[s2], cy = SV[s2 + 1];
        const area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (!area || area !== area) continue;
        const front = (area < 0) !== (DET < 0);
        if ((side === 0 && !front) || (side === 1 && front)) continue;
        if (Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5)) > Math.min(W - 1, Math.floor(Math.max(ax, bx, cx) - 0.5))) continue;
        if (Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5)) > Math.min(H - 1, Math.floor(Math.max(ay, by, cy) - 0.5))) continue;
        vattr(i0); vattr(i1); vattr(i2);
        for (let k = 0; k < 3; k++) {
          const s = k === 0 ? b0 : k === 1 ? b1 : b2, sv = (k === 0 ? s0 : k === 1 ? s1 : s2), o = k * VS, iw = SV[sv + 3];
          TV[o] = SV[sv]; TV[o + 1] = SV[sv + 1]; TV[o + 2] = SV[sv + 2]; TV[o + 3] = iw;
          for (let j = 4; j < VS; j++) TV[o + j] = VB[s + j] * iw;
        }
        if (mat.flat) {
          const ux = VB[b1 + 15] - VB[b0 + 15], uy = VB[b1 + 16] - VB[b0 + 16], uz = VB[b1 + 17] - VB[b0 + 17], vx = VB[b2 + 15] - VB[b0 + 15], vy = VB[b2 + 16] - VB[b0 + 16], vz = VB[b2 + 17] - VB[b0 + 17];
          let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1; nx /= l; ny /= l; nz /= l;
          for (let k = 0; k < 3; k++) { const iw = TV[k * VS + 3]; TV[k * VS + 4] = nx * iw; TV[k * VS + 5] = ny * iw; TV[k * VS + 6] = nz * iw; }
        }
        raster(TV, front, mat);
        drawn++;
        continue;
      }
      vattr(i0); vattr(i1); vattr(i2);
      for (let k = 0; k < 3; k++) { const s = (k === 0 ? i0 : k === 1 ? i1 : i2) * VS; for (let j = 0; j < VS; j++) TA[k * VS + j] = VB[s + j]; }
      if (mat.flat) { // face normal from world positions
        const ux = TA[VS + 15] - TA[15], uy = TA[VS + 16] - TA[16], uz = TA[VS + 17] - TA[17], vx = TA[2 * VS + 15] - TA[15], vy = TA[2 * VS + 16] - TA[16], vz = TA[2 * VS + 17] - TA[17];
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1; nx /= l; ny /= l; nz /= l;
        for (let k = 0; k < 3; k++) { TA[k * VS + 4] = nx; TA[k * VS + 5] = ny; TA[k * VS + 6] = nz; }
      }
      let poly = TA, pn = 3;
      if (TA[2] < zMin * TA[3] || TA[VS + 2] < zMin * TA[VS + 3] || TA[2 * VS + 2] < zMin * TA[2 * VS + 3]) { pn = clipNearPoly(TA, 3, TB, VS, zMin); poly = TB; if (pn < 3) continue; }
      for (let k = 0; k < pn; k++) {
        const b2 = k * VS, iw = 1 / poly[b2 + 3];
        poly[b2] = (poly[b2] * iw * 0.5 + 0.5) * W; poly[b2 + 1] = (0.5 - poly[b2 + 1] * iw * 0.5) * H; poly[b2 + 2] *= iw; poly[b2 + 3] = iw;
        for (let j = 4; j < VS; j++) poly[b2 + j] *= iw;
      }
      for (let k = 1; k + 1 < pn; k++) {
        for (let j = 0; j < VS; j++) { TV[j] = poly[j]; TV[VS + j] = poly[k * VS + j]; TV[2 * VS + j] = poly[(k + 1) * VS + j]; }
        const area = (TV[VS] - TV[0]) * (TV[2 * VS + 1] - TV[1]) - (TV[2 * VS] - TV[0]) * (TV[VS + 1] - TV[1]);
        const front = (area < 0) !== (DET < 0);
        if (side === 0 && !front) continue;
        if (side === 1 && front) continue;
        raster(TV, front, mat);
        drawn++;
      }
    }
    stats.triangles += drawn;
  }

  // Generic perspective-correct span rasterizer. Calls pixel(idx, z) with A holding the perspective-corrected
  // attributes listed in `attrs` (indices into A, i.e. VB 4..17) at the pixel centre, and DX/DY holding the screen
  // gradients of those listed in `ders` (texture LOD, normal-map tangent frame). No per-triangle allocation.
  const A = new Float64Array(NATTR), DX = new Float64Array(NATTR), DY = new Float64Array(NATTR);
  const P0 = new Float64Array(NATTR), PX = new Float64Array(NATTR), PY = new Float64Array(NATTR);
  function rasterize(T, pixel, depthTest, attrs, ders) {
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
    let d1 = T[B + 2] - T[2], d2 = T[C + 2] - T[2];
    const z0 = T[2], zdx = d1 * l1dx + d2 * l2dx, zdy = d1 * l1dy + d2 * l2dy;
    d1 = T[B + 3] - T[3]; d2 = T[C + 3] - T[3];
    const q0 = T[3], qdx = d1 * l1dx + d2 * l2dx, qdy = d1 * l1dy + d2 * l2dy;
    const na = attrs.length, nd = ders.length;
    for (let j = 0; j < na; j++) {
      const k = attrs[j], t = 4 + k; d1 = T[B + t] - T[t]; d2 = T[C + t] - T[t];
      P0[k] = T[t]; PX[k] = d1 * l1dx + d2 * l2dx; PY[k] = d1 * l1dy + d2 * l2dy;
    }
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
        const w = 1 / (q0 + qdx * dx + qdy * dy);
        for (let j = 0; j < na; j++) { const k = attrs[j]; A[k] = (P0[k] + PX[k] * dx + PY[k] * dy) * w; }
        for (let j = 0; j < nd; j++) { const k = ders[j], v = A[k]; DX[k] = (PX[k] - v * qdx) * w; DY[k] = (PY[k] - v * qdy) * w; }
        pixel(idx, z);
      }
    }
  }

  // ---------------------------------------------------------------- material evaluation at a pixel
  const S4 = new Float32Array(4);
  const SURF = { r: 0, g: 0, b: 0, a: 1, rough: 1, metal: 0, ao: 1, er: 0, eg: 0, eb: 0, nx: 0, ny: 1, nz: 0 };
  const UVL = new Float64Array(3);
  function uvFor(t, which) { // transformed uv and its gradient length in texels -> lod
    const u0 = which === 1 ? A[5] : A[3], v0 = which === 1 ? A[6] : A[4];
    const m = t.m, u = m[0] * u0 + m[3] * v0 + m[6], v = m[1] * u0 + m[4] * v0 + m[7];
    const dux = which === 1 ? DX[5] : DX[3], dvx = which === 1 ? DX[6] : DX[4], duy = which === 1 ? DY[5] : DY[3], dvy = which === 1 ? DY[6] : DY[4];
    const tw = t.s.width, th = t.s.height;
    const ax = (m[0] * dux + m[3] * dvx) * tw, ay = (m[1] * dux + m[4] * dvx) * th, bx = (m[0] * duy + m[3] * dvy) * tw, by = (m[1] * duy + m[4] * dvy) * th;
    const rho2 = Math.max(ax * ax + ay * ay, bx * bx + by * by);
    UVL[0] = u; UVL[1] = v; UVL[2] = rho2 > 1 ? 0.5 * Math.log2(rho2) : 0;
  }
  function sampleTex(t, out) { uvFor(t, t.ch); t.s.sample(UVL[0], UVL[1], UVL[2], out, 0); }

  function evalSurface(mat, front) {
    // A: 0 nx 1 ny 2 nz 3 u 4 v 5 u1 6 v1 7 r 8 g 9 b 10 a 11 wx 12 wy 13 wz
    let r = mat.cr * ICR, g = mat.cg * ICG, b = mat.cb * ICB, a = mat.opacity;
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
    let nx = A[0], ny = A[1], nz = A[2]; const l = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1); nx *= l; ny *= l; nz *= l;
    if (!front) { nx = -nx; ny = -ny; nz = -nz; } // back face of a double-sided (or BackSide) material
    if (mat.normalMap) {
      // tangent frame from screen derivatives of world position and uv (three's perturbNormal2Arb)
      // screen y grows downward here; GL's dFdy grows upward, so negate the y derivatives
      const uo = mat.normalMap.ch === 1 ? 5 : 3;
      const q0x = DX[11], q0y = DX[12], q0z = DX[13], q1x = -DY[11], q1y = -DY[12], q1z = -DY[13];
      const s0 = DX[uo], t0 = DX[uo + 1], s1 = -DY[uo], t1 = -DY[uo + 1];
      // N x q1, q0 x N
      const q1px = q1y * nz - q1z * ny, q1py = q1z * nx - q1x * nz, q1pz = q1x * ny - q1y * nx;
      const q0px = ny * q0z - nz * q0y, q0py = nz * q0x - nx * q0z, q0pz = nx * q0y - ny * q0x;
      let Tx = q1px * s0 + q0px * s1, Ty = q1py * s0 + q0py * s1, Tz = q1pz * s0 + q0pz * s1;
      let Bx = q1px * t0 + q0px * t1, By = q1py * t0 + q0py * t1, Bz = q1pz * t0 + q0pz * t1;
      const det = Math.max(Tx * Tx + Ty * Ty + Tz * Tz, Bx * Bx + By * By + Bz * Bz), sc = det === 0 ? 0 : 1 / Math.sqrt(det);
      // sampled as stored: a normal map tagged sRGB is decoded like three's GPU path would (it should be NoColorSpace)
      sampleTex(mat.normalMap, S4);
      let mx = (S4[0] * 2 - 1) * mat.normalScale[0], my = (S4[1] * 2 - 1) * mat.normalScale[1]; const mz = S4[2] * 2 - 1;
      Tx *= sc; Ty *= sc; Tz *= sc; Bx *= sc; By *= sc; Bz *= sc;
      if (!front) { mx = -mx; my = -my; }
      nx = Tx * mx + Bx * my + nx * mz; ny = Ty * mx + By * my + ny * mz; nz = Tz * mx + Bz * my + nz * mz;
      const l2 = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1); nx *= l2; ny *= l2; nz *= l2;
    }
    SURF.nx = nx; SURF.ny = ny; SURF.nz = nz;
  }

  // ---------------------------------------------------------------- shading (three's physical model)
  const C3 = new Float64Array(3), E3 = new Float64Array(3), T3 = new Float64Array(3), D3 = new Float64Array(3), CC3 = new Float64Array(3);
  let LIGHTS = null, ENV = null, ENVROT = null, ENVINT = 1;
  function ggxDirect(nx, ny, nz, vx, vy, vz, lx, ly, lz, a2, f0r, f0g, f0b, f90, out, cr, cg, cb, nl) {
    let hx = lx + vx, hy = ly + vy, hz = lz + vz; const hl = 1 / (Math.sqrt(hx * hx + hy * hy + hz * hz) || 1); hx *= hl; hy *= hl; hz *= hl;
    const nh = Math.max(nx * hx + ny * hy + nz * hz, 0), vh = Math.max(vx * hx + vy * hy + vz * hz, 0), nv = Math.max(nx * vx + ny * vy + nz * vz, 1e-4);
    const dd = nh * nh * (a2 - 1) + 1, D = a2 * INV_PI / (dd * dd);
    const V = 0.5 / Math.max(nl * Math.sqrt(nv * nv * (1 - a2) + a2) + nv * Math.sqrt(nl * nl * (1 - a2) + a2), 1e-6);
    const t = 1 - vh, fw = t * t * t * t * t, k = nl * D * V;
    out[0] += cr * k * (f0r + (f90 - f0r) * fw); out[1] += cg * k * (f0g + (f90 - f0g) * fw); out[2] += cb * k * (f0b + (f90 - f0b) * fw);
  }
  function envDir(dx, dy, dz, rot) {
    if (!rot) { T3[0] = dx; T3[1] = dy; T3[2] = dz; return; }
    T3[0] = rot[0] * dx + rot[1] * dy + rot[2] * dz; T3[1] = rot[3] * dx + rot[4] * dy + rot[5] * dz; T3[2] = rot[6] * dx + rot[7] * dy + rot[8] * dz;
  }
  // three's DFGApprox (Karis' analytic fit): writes the scale/bias pair to DFG
  const DFG = new Float64Array(2);
  function dfgApprox(rough, nv) {
    const rr = rough * -1 + 1, rg = rough * -0.0275 + 0.0425, rb = rough * -0.572 + 1.04, ra = rough * 0.022 - 0.04;
    const a004 = Math.min(rr * rr, Math.pow(2, -9.28 * nv)) * rr + rg;
    DFG[0] = -1.04 * a004 + rb; DFG[1] = 1.04 * a004 + ra;
  }
  // three r188 multiBounceOcclusion (Jimenez et al. 2016): light surfaces bounce light back into their crevices
  const multiBounce = (v, a) => { const x = ((v * (2.0404 * a - 0.3324) + 0.6417 - 4.7951 * a) * v + 2.7552 * a + 0.6903) * v; return x > v ? x : v; };
  // three's computeSpecularOcclusion: ao - (1 - (n·v + ao)^(2^(-1 - 16·roughness))), clamped
  const specularOcclusion = (nv, ao, rough) => { if (ao >= 1) return 1; const s = ao - 1 + Math.pow(nv + ao, Math.pow(2, -1 - 16 * rough)); return s < 0 ? 0 : s > 1 ? 1 : s; };
  // EnvironmentBRDF_MultiScattering: FssEss + Fms·Ems for one F0 channel, given the DFG pair and Ems = 1 - (x + y)
  const msBRDF = (f0, f90, x, y, Ems) => { const fss = f0 * x + f90 * y, fav = f0 + (1 - f0) * 0.047619; return fss + fss * fav / (1 - Ems * fav) * Ems; };
  /** Radiance (÷π) of the ambient and hemisphere lights along world direction d at a GGX roughness, as three r188's
   * AmbientLightNode/HemisphereLightNode feed indirectRadiance (without the hemisphere's pixel-footprint box filter). */
  const R3 = new Float64Array(3);
  function lightRadiance(dx, dy, dz, rough, out) {
    const L = LIGHTS;
    out[0] = L.amb[0] * INV_PI; out[1] = L.amb[1] * INV_PI; out[2] = L.amb[2] * INV_PI;
    if (!L.hemi.length) return;
    const a = rough * rough, t = 2 * a / (a + 1), t2 = t * t;
    for (let hi = 0; hi < L.hemi.length; hi++) {
      const h = L.hemi[hi], d = dx * h.d[0] + dy * h.d[1] + dz * h.d[2], s = Math.sqrt(d * d + t2 * (1 - d * d));
      let w = d / Math.max(2 * s, 2e-4) + 0.5; w = w < 0 ? 0 : w > 1 ? 1 : w;
      out[0] += (h.gnd[0] + (h.sky[0] - h.gnd[0]) * w) * INV_PI; out[1] += (h.gnd[1] + (h.sky[1] - h.gnd[1]) * w) * INV_PI; out[2] += (h.gnd[2] + (h.sky[2] - h.gnd[2]) * w) * INV_PI;
    }
  }

  const DS = { nx: 0, ny: 0, nz: 0, vx: 0, vy: 0, vz: 0, dr: 0, dg: 0, db: 0, a2: 0, f0r: 0, f0g: 0, f0b: 0, f90: 1, spec: true, toon: false, cc: 0, cca2: 0 };
  /** One direct light with N·L = nl > 0 (tested by the caller, before any shadow lookup). */
  function directLight(lx, ly, lz, cr, cg, cb, nl) {
    if (DS.cc > 0) ggxDirect(DS.nx, DS.ny, DS.nz, DS.vx, DS.vy, DS.vz, lx, ly, lz, DS.cca2, 0.04, 0.04, 0.04, 1, CC3, cr, cg, cb, nl);
    if (DS.spec) ggxDirect(DS.nx, DS.ny, DS.nz, DS.vx, DS.vy, DS.vz, lx, ly, lz, DS.a2, DS.f0r, DS.f0g, DS.f0b, DS.f90, E3, cr, cg, cb, nl);
    if (DS.toon) nl = nl > 0.5 ? 1 : 0.35; // two-step gradient (three's default without gradientMap is 2 tones)
    D3[0] += nl * cr * DS.dr * INV_PI; D3[1] += nl * cg * DS.dg * INV_PI; D3[2] += nl * cb * DS.db * INV_PI;
  }
  // three's getDistanceAttenuation: 1 / max(d^decay, 0.01), windowed by the cutoff distance
  function distanceAtt(d, cutoff, decay) {
    let f = 1 / Math.max(Math.pow(d, decay), 0.01);
    if (cutoff > 0) { const q = d / cutoff, q2 = q * q, s = Math.max(0, Math.min(1, 1 - q2 * q2)); f *= s * s; }
    return f;
  }

  /** Shade the surface in SURF at world position p for material `mat`; writes linear HDR to C3. Returns alpha. */
  function shade(mat, px, py, pz) {
    let vx, vy, vz;
    if (ortho) { vx = camDir[0]; vy = camDir[1]; vz = camDir[2]; } // three: positionViewDirection = (0,0,1) for ortho cameras
    else { vx = camPos[0] - px; vy = camPos[1] - py; vz = camPos[2] - pz; const vd = 1 / (Math.sqrt(vx * vx + vy * vy + vz * vz) || 1); vx *= vd; vy *= vd; vz *= vd; }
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
    } else if (kind === 'depth') { // MeshDepthMaterial, BasicDepthPacking: 1 - window depth (near white, far black)
      const m = VP, cw = m[3] * px + m[7] * py + m[11] * pz + m[15], nd = (m[2] * px + m[6] * py + m[10] * pz + m[14]) / cw;
      const z = Math.max(0, Math.min(1, 1 - (zMin === 0 ? nd : nd * 0.5 + 0.5))); C3[0] = C3[1] = C3[2] = z;
    } else {
      const physical = kind === 'physical', lambert = kind === 'lambert', toon = kind === 'toon';
      const metal = physical ? SURF.metal : 0, rough = Math.max(physical ? SURF.rough : kind === 'phong' ? mat.rough : 1, 0.0525);
      const a2 = rough ** 4;
      const dr = r * (1 - metal), dg = g * (1 - metal), db = b * (1 - metal);
      // F0 / F90 (MeshPhysicalMaterial ior + specularColor/Intensity; standard: ior 1.5 -> 0.04)
      let f0r, f0g, f0b, f90 = 1, sr = 0.04, sg = 0.04, sb = 0.04; // s*: dielectric F0 (three's specularColor), f0*: blended with metal
      if (kind === 'phong' && mat.specularPhong) { f0r = mat.specularPhong[0]; f0g = mat.specularPhong[1]; f0b = mat.specularPhong[2]; }
      else {
        const f0 = ((mat.ior - 1) / (mat.ior + 1)) ** 2;
        sr = Math.min(f0 * mat.specColor[0], 1) * mat.specInt; sg = Math.min(f0 * mat.specColor[1], 1) * mat.specInt; sb = Math.min(f0 * mat.specColor[2], 1) * mat.specInt;
        f0r = sr + (r - sr) * metal; f0g = sg + (g - sg) * metal; f0b = sb + (b - sb) * metal; f90 = metal + (1 - metal) * mat.specInt;
      }
      const spec = !lambert && !toon;
      const cc = physical ? mat.clearcoat : 0, ccr = Math.max(mat.ccRough, 0.0525);
      const L = LIGHTS;
      // indirect diffuse irradiance from ambient and hemisphere lights (three r188 no longer evaluates LightProbe)
      let ir = L.amb[0], ig = L.amb[1], ib = L.amb[2];
      for (let hi = 0; hi < L.hemi.length; hi++) { const h = L.hemi[hi]; const w = 0.5 * (nx * h.d[0] + ny * h.d[1] + nz * h.d[2]) + 0.5; ir += h.gnd[0] + (h.sky[0] - h.gnd[0]) * w; ig += h.gnd[1] + (h.sky[1] - h.gnd[1]) * w; ib += h.gnd[2] + (h.sky[2] - h.gnd[2]) * w; }
      for (let k = 0; k < L.probes.length; k++) { const p = L.probes[k]; p.sh.getIrradianceAt(PROBE_N.set(nx, ny, nz), PROBE_C); ir += PROBE_C.x * p.intensity; ig += PROBE_C.y * p.intensity; ib += PROBE_C.z * p.intensity; }
      const modern = physical && R188; // three r188's physical indirect model, else r186/r187's
      const ao = SURF.ao;
      // direct (accumulates diffuse into D3, specular into E3 and clearcoat into CC3 via shared state); the physical
      // model adds its indirect diffuse below, with the environment's irradiance
      E3[0] = E3[1] = E3[2] = 0; CC3[0] = CC3[1] = CC3[2] = 0;
      if (modern) D3[0] = D3[1] = D3[2] = 0;
      else { D3[0] = ir * dr * INV_PI * ao; D3[1] = ig * dg * INV_PI * ao; D3[2] = ib * db * INV_PI * ao; }
      DS.nx = nx; DS.ny = ny; DS.nz = nz; DS.vx = vx; DS.vy = vy; DS.vz = vz; DS.dr = dr; DS.dg = dg; DS.db = db;
      DS.a2 = a2; DS.f0r = f0r; DS.f0g = f0g; DS.f0b = f0b; DS.f90 = f90; DS.spec = spec; DS.toon = toon; DS.cc = cc; DS.cca2 = ccr ** 4;
      const recv = mat.recv;
      for (let li = 0; li < L.dir.length; li++) {
        const d = L.dir[li], nl = nx * d.d[0] + ny * d.d[1] + nz * d.d[2]; if (nl <= 0) continue;
        const s = d.shadow && recv ? shadowFactor(d.shadow, px, py, pz, nx, ny, nz) : 1;
        if (s > 0) directLight(d.d[0], d.d[1], d.d[2], d.c[0] * s, d.c[1] * s, d.c[2] * s, nl);
      }
      for (let li = 0; li < L.point.length; li++) {
        const p = L.point[li];
        let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz;
        const d2 = lx * lx + ly * ly + lz * lz; if (p.dist > 0 && d2 >= p.dist * p.dist) continue; // beyond the cutoff: no light
        if (nx * lx + ny * ly + nz * lz <= 0) continue;
        const dl = Math.sqrt(d2) || 1; lx /= dl; ly /= dl; lz /= dl;
        const nl = nx * lx + ny * ly + nz * lz;
        const f = distanceAtt(dl, p.dist, p.decay);
        directLight(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f, nl);
      }
      for (let li = 0; li < L.spot.length; li++) {
        const p = L.spot[li];
        let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz;
        const d2 = lx * lx + ly * ly + lz * lz; if (p.dist > 0 && d2 >= p.dist * p.dist) continue;
        const dl = Math.sqrt(d2) || 1; lx /= dl; ly /= dl; lz /= dl;
        const ca = lx * p.d[0] + ly * p.d[1] + lz * p.d[2]; if (ca <= p.co) continue;
        const nl = nx * lx + ny * ly + nz * lz; if (nl <= 0) continue;
        const t = Math.min(1, (ca - p.co) / Math.max(p.ci - p.co, 1e-4)), sc = t * t * (3 - 2 * t);
        let f = distanceAtt(dl, p.dist, p.decay) * sc;
        if (p.shadow && recv) { f *= shadowFactor(p.shadow, px, py, pz, nx, ny, nz); if (f <= 0) continue; }
        directLight(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f, nl);
      }
      let outR = D3[0] + E3[0], outG = D3[1] + E3[1], outB = D3[2] + E3[2];
      // image-based lighting (scene.environment or material.envMap) with three's split-sum + multi-scattering
      const env = mat.hasEnvMap ? mat.env : ENV;
      const nvDot = nx * vx + ny * vy + nz * vz;
      let ccEnvR = 0, ccEnvG = 0, ccEnvB = 0;
      if (modern) {
        // three r188 PhysicalLightingModel.indirect*: ambient and hemisphere lights reflect as a distant environment
        // (indirectRadiance), the multi-scattering lobe scales the radiance, AO is multi-bounce on both diffuse and
        // (roughness-aware) specular occlusion
        const ei = env ? (mat.hasEnvMap ? 1 : ENVINT) * mat.envInt : 0, rot = mat.hasEnvMap ? mat.envRot : ENVROT;
        if (env) { envDir(nx, ny, nz, rot); env.irradiance(T3[0], T3[1], T3[2], C3); ir += C3[0] * ei; ig += C3[1] * ei; ib += C3[2] * ei; }
        const nv = Math.max(nvDot, 0);
        dfgApprox(rough, nv); const fabx = DFG[0], faby = DFG[1], Ems = 1 - fabx - faby;
        // EnvironmentBRDF_MultiScattering (FssEss + Fms·Ems) for the dielectric F0 and for the metal F0, mixed by metalness
        const tdR = msBRDF(sr, f90, fabx, faby, Ems), tdG = msBRDF(sg, f90, fabx, faby, Ems), tdB = msBRDF(sb, f90, fabx, faby, Ems);
        let tR = tdR, tG = tdG, tB = tdB;
        if (metal > 0) { tR += (msBRDF(r, f90, fabx, faby, Ems) - tdR) * metal; tG += (msBRDF(g, f90, fabx, faby, Ems) - tdG) * metal; tB += (msBRDF(b, f90, fabx, faby, Ems) - tdB) * metal; }
        // radiance along the reflection bent toward the normal for rough surfaces (createRadianceContext)
        let rx = -vx + 2 * nvDot * nx, ry = -vy + 2 * nvDot * ny, rz = -vz + 2 * nvDot * nz;
        const bend = rough ** 4; rx += (nx - rx) * bend; ry += (ny - ry) * bend; rz += (nz - rz) * bend; const rl = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1;
        lightRadiance(rx / rl, ry / rl, rz / rl, rough, R3);
        if (env) { envDir(rx / rl, ry / rl, rz / rl, rot); env.radiance(T3[0], T3[1], T3[2], rough, C3); R3[0] += C3[0] * ei; R3[1] += C3[1] * ei; R3[2] += C3[2] * ei; }
        const so = specularOcclusion(nv, ao, rough);
        outR += ir * multiBounce(ao, dr) * dr * INV_PI * (1 - tdR) + R3[0] * tR * multiBounce(so, f0r);
        outG += ig * multiBounce(ao, dg) * dg * INV_PI * (1 - tdG) + R3[1] * tG * multiBounce(so, f0g);
        outB += ib * multiBounce(ao, db) * db * INV_PI * (1 - tdB) + R3[2] * tB * multiBounce(so, f0b);
        if (cc > 0) { // clearcoat indirect: radiance × EnvironmentBRDF(0.04, 1, clearcoatRoughness) × specular occlusion
          let rx = -vx + 2 * nvDot * nx, ry = -vy + 2 * nvDot * ny, rz = -vz + 2 * nvDot * nz;
          const bend = ccr ** 4; rx += (nx - rx) * bend; ry += (ny - ry) * bend; rz += (nz - rz) * bend; const rl = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1;
          lightRadiance(rx / rl, ry / rl, rz / rl, ccr, R3);
          if (env) { envDir(rx / rl, ry / rl, rz / rl, rot); env.radiance(T3[0], T3[1], T3[2], ccr, C3); R3[0] += C3[0] * ei; R3[1] += C3[1] * ei; R3[2] += C3[2] * ei; }
          dfgApprox(ccr, Math.max(nvDot, 1e-4)); const k = (0.04 * DFG[0] + DFG[1]) * specularOcclusion(nv, ao, ccr);
          ccEnvR = R3[0] * k; ccEnvG = R3[1] * k; ccEnvB = R3[2] * k;
        }
      } else if (env) { // three <= r187, and non-physical materials (phong/lambert/toon) on r188
        const ei = (mat.hasEnvMap ? 1 : ENVINT) * mat.envInt, rot = mat.hasEnvMap ? mat.envRot : ENVROT;
        envDir(nx, ny, nz, rot); env.irradiance(T3[0], T3[1], T3[2], C3);
        const iblR = C3[0] * ei, iblG = C3[1] * ei, iblB = C3[2] * ei;
        if (spec) {
          const nv = Math.max(nvDot, 0);
          dfgApprox(rough, nv); const fabx = DFG[0], faby = DFG[1];
          const ssR = f0r * fabx + f90 * faby, ssG = f0g * fabx + f90 * faby, ssB = f0b * fabx + f90 * faby;
          const Ess = fabx + faby, Ems = 1 - Ess;
          const favR = f0r + (1 - f0r) * 0.047619, favG = f0g + (1 - f0g) * 0.047619, favB = f0b + (1 - f0b) * 0.047619;
          const msR = ssR * favR / (1 - Ems * favR) * Ems, msG = ssG * favG / (1 - Ems * favG) * Ems, msB = ssB * favB / (1 - Ems * favB) * Ems;
          // reflection vector, bent toward the normal for rough surfaces (three's getIBLRadiance)
          let rx = -vx + 2 * nvDot * nx, ry = -vy + 2 * nvDot * ny, rz = -vz + 2 * nvDot * nz;
          const bend = rough ** 4; rx += (nx - rx) * bend; ry += (ny - ry) * bend; rz += (nz - rz) * bend; const rl = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1;
          envDir(rx / rl, ry / rl, rz / rl, rot); env.radiance(T3[0], T3[1], T3[2], rough, C3);
          const tot = Math.max(ssR + msR, ssG + msG, ssB + msB);
          const so = ao; // specular occlusion ~ ao (three computes a roughness-aware term; close enough)
          outR += (C3[0] * ei * ssR + msR * iblR * INV_PI) * so + dr * (1 - tot) * iblR * INV_PI * ao;
          outG += (C3[1] * ei * ssG + msG * iblG * INV_PI) * so + dg * (1 - tot) * iblG * INV_PI * ao;
          outB += (C3[2] * ei * ssB + msB * iblB * INV_PI) * so + db * (1 - tot) * iblB * INV_PI * ao;
        } else { outR += dr * iblR * INV_PI * ao; outG += dg * iblG * INV_PI * ao; outB += db * iblB * INV_PI * ao; }
        if (cc > 0) { // clearcoat indirect (<= r187): radiance × EnvironmentBRDF(0.04, 1, clearcoatRoughness)
          const nv = Math.max(nvDot, 1e-4);
          let rx = -vx + 2 * nvDot * nx, ry = -vy + 2 * nvDot * ny, rz = -vz + 2 * nvDot * nz;
          const bend = ccr ** 4; rx += (nx - rx) * bend; ry += (ny - ry) * bend; rz += (nz - rz) * bend; const rl = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1;
          envDir(rx / rl, ry / rl, rz / rl, rot); env.radiance(T3[0], T3[1], T3[2], ccr, C3);
          dfgApprox(ccr, nv); const k = (0.04 * DFG[0] + DFG[1]) * ei;
          ccEnvR = C3[0] * k; ccEnvG = C3[1] * k; ccEnvB = C3[2] * k;
        }
      }
      // clearcoat: a colourless GGX layer on top; three: out · (1 - cc·Fcc) + (direct + indirect clearcoat) · cc
      if (cc > 0) {
        const nv = Math.max(nvDot, 1e-4), t = 1 - nv, Fcc = 0.04 + 0.96 * t * t * t * t * t, keep = 1 - cc * Fcc;
        outR = outR * keep + (CC3[0] + ccEnvR) * cc; outG = outG * keep + (CC3[1] + ccEnvG) * cc; outB = outB * keep + (CC3[2] + ccEnvB) * cc;
      }
      C3[0] = outR; C3[1] = outG; C3[2] = outB;
    }
    C3[0] += SURF.er; C3[1] += SURF.eg; C3[2] += SURF.eb;
    if (fog && mat.fog) {
      const f = fogFactor(-(VIEW[2] * px + VIEW[6] * py + VIEW[10] * pz + VIEW[14]));
      C3[0] += (fog.color.r - C3[0]) * f; C3[1] += (fog.color.g - C3[1]) * f; C3[2] += (fog.color.b - C3[2]) * f;
    }
    return SURF.a;
  }
  /** three's Fog / FogExp2 on view-space depth: smoothstep(near, far, depth) or 1 - exp(-(density·depth)²). */
  function fogFactor(vz) {
    if (fog.isFogExp2) { const d = fog.density * vz; return 1 - Math.exp(-d * d); }
    const t = Math.max(0, Math.min(1, (vz - fog.near) / (fog.far - fog.near))); return t * t * (3 - 2 * t);
  }
  let PROBE_N = null, PROBE_C = null;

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
      const rot = envRotation(scene.backgroundRotation), blur = scene.backgroundBlurriness ?? 0, m = INVVP;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x; if (depth[i] !== Infinity) continue;
        const nxp = (x + 0.5) / W * 2 - 1, nyp = 1 - (y + 0.5) / H * 2;
        const fx = m[0] * nxp + m[4] * nyp + m[8] + m[12], fy = m[1] * nxp + m[5] * nyp + m[9] + m[13], fz = m[2] * nxp + m[6] * nyp + m[10] + m[14], fw = m[3] * nxp + m[7] * nyp + m[11] + m[15];
        const dx = fx / fw - camPos[0], dy = fy / fw - camPos[1], dz = fz / fw - camPos[2]; const l = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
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
  let SEG = new Uint32Array(1024);
  /** Segment vertex pairs of a Line / LineSegments / LineLoop within its drawRange, into SEG; returns the pair count. */
  function lineSegments(o) {
    const geo = o.geometry; if (!drawSpan(geo, null, SPAN)) return 0;
    const s = SPAN[0], e = SPAN[1], idx = geo.index ? geo.index.array : null, at = (k) => (idx ? idx[k] : k);
    const max = (e - s) * 2 + 2; if (SEG.length < max) SEG = new Uint32Array(max * 2);
    let n = 0;
    if (o.isLineSegments) for (let k = s; k + 1 < e; k += 2) { SEG[n * 2] = at(k); SEG[n * 2 + 1] = at(k + 1); n++; }
    else {
      for (let k = s; k + 1 < e; k++) { SEG[n * 2] = at(k); SEG[n * 2 + 1] = at(k + 1); n++; }
      if (o.isLineLoop && e - s > 2) { SEG[n * 2] = at(e - 1); SEG[n * 2 + 1] = at(s); n++; }
    }
    return n;
  }
  /** Wireframe edges (a-b, b-c, c-a per triangle, as three) of a mesh draw span; cached per geometry across frames. */
  const WIRE = new WeakMap();
  function wireEdges(o, p, s, e) {
    const geo = o.geometry, key = s + ':' + e, iv = geo.index ? geo.index.version : -1;
    let byKey = WIRE.get(geo); if (!byKey) WIRE.set(geo, byKey = new Map());
    const hit = byKey.get(key); if (hit && hit.iv === iv && hit.idx === p.index) return hit.ed;
    const idx = p.index, nt = ((e - s) / 3) | 0, ed = new Uint32Array(nt * 6);
    for (let t = 0; t < nt; t++) {
      const v = s + t * 3, a = idx ? idx[v] : v, b = idx ? idx[v + 1] : v + 1, c = idx ? idx[v + 2] : v + 2;
      ed[t * 6] = a; ed[t * 6 + 1] = b; ed[t * 6 + 2] = b; ed[t * 6 + 3] = c; ed[t * 6 + 4] = c; ed[t * 6 + 5] = a;
    }
    byKey.set(key, { iv, idx, ed });
    return ed;
  }
  const LA = new Float64Array(9), LB = new Float64Array(9), LMV = new Float64Array(16), LM = new Float64Array(16);
  /**
   * Draw nSeg segments (vertex pairs in segs) of positions P (+ vertex colours Cv) under world matrix w. Each
   * segment is clipped against all six clip planes (Liang-Barsky, homogeneous) before projection, then stepped
   * one pixel at a time with perspective-correct colour and fog depth.
   */
  function drawSegs(P, Cv, segs, nSeg, w, mat, icr, icg, icb) {
    const m = mul4(VP, w, LM), mv = mul4(VIEW, w, LMV);
    const al = mat.transparent ? mat.opacity : 1, useFog = fog && mat.fog;
    const cr0 = mat.cr * icr, cg0 = mat.cg * icg, cb0 = mat.cb * icb;
    // vertex record: clip x y z w, r g b, view depth
    const load = (i, out) => {
      const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale;
      out[0] = m[0] * x + m[4] * y + m[8] * z + m[12]; out[1] = m[1] * x + m[5] * y + m[9] * z + m[13]; out[2] = m[2] * x + m[6] * y + m[10] * z + m[14]; out[3] = m[3] * x + m[7] * y + m[11] * z + m[15];
      out[7] = -(mv[2] * x + mv[6] * y + mv[10] * z + mv[14]);
      if (Cv) { const k = i * Cv.stride + Cv.off; out[4] = cr0 * Cv.arr[k] * Cv.scale; out[5] = cg0 * Cv.arr[k + 1] * Cv.scale; out[6] = cb0 * Cv.arr[k + 2] * Cv.scale; }
      else { out[4] = cr0; out[5] = cg0; out[6] = cb0; }
    };
    for (let s = 0; s < nSeg; s++) {
      load(segs[s * 2], LA); load(segs[s * 2 + 1], LB);
      let t0 = 0, t1 = 1, out = false;
      for (let pl = 0; pl < 6 && !out; pl++) {
        const fa = pl === 0 ? LA[3] + LA[0] : pl === 1 ? LA[3] - LA[0] : pl === 2 ? LA[3] + LA[1] : pl === 3 ? LA[3] - LA[1] : pl === 4 ? LA[2] - zMin * LA[3] : LA[3] - LA[2];
        const fb = pl === 0 ? LB[3] + LB[0] : pl === 1 ? LB[3] - LB[0] : pl === 2 ? LB[3] + LB[1] : pl === 3 ? LB[3] - LB[1] : pl === 4 ? LB[2] - zMin * LB[3] : LB[3] - LB[2];
        if (fa < 0 && fb < 0) out = true;
        else if (fa < 0) t0 = Math.max(t0, fa / (fa - fb));
        else if (fb < 0) t1 = Math.min(t1, fa / (fa - fb));
        if (t0 > t1) out = true;
      }
      if (out) continue;
      if (t1 < 1) for (let k = 0; k < 8; k++) LB[k] = LA[k] + (LB[k] - LA[k]) * t1;
      if (t0 > 0) for (let k = 0; k < 8; k++) LA[k] = LA[k] + (LB[k] - LA[k]) * (t0 / t1);
      const iwa = 1 / LA[3], iwb = 1 / LB[3];
      const x0 = (LA[0] * iwa * 0.5 + 0.5) * W, y0 = (0.5 - LA[1] * iwa * 0.5) * H, z0 = LA[2] * iwa, x1 = (LB[0] * iwb * 0.5 + 0.5) * W, y1 = (0.5 - LB[1] * iwb * 0.5) * H, z1 = LB[2] * iwb;
      const steps = Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))) || 1;
      for (let st = 0; st <= steps; st++) {
        const t = st / steps, x = Math.floor(x0 + (x1 - x0) * t), y = Math.floor(y0 + (y1 - y0) * t);
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const z = z0 + (z1 - z0) * t, i = y * W + x;
        if (mat.depthTest && !(z <= depth[i] + 1e-5)) continue;
        if (z > 1 || z < zMin) continue;
        // perspective-correct: interpolate attribute/w and 1/w linearly in screen space
        const qa = iwa * (1 - t), qb = iwb * t, iq = 1 / (qa + qb);
        let cr = (LA[4] * qa + LB[4] * qb) * iq, cg = (LA[5] * qa + LB[5] * qb) * iq, cb = (LA[6] * qa + LB[6] * qb) * iq;
        if (useFog) { const f = fogFactor((LA[7] * qa + LB[7] * qb) * iq); cr += (fog.color.r - cr) * f; cg += (fog.color.g - cg) * f; cb += (fog.color.b - cb) * f; }
        if (mat.colorWrite) {
          if (al < 1) { hdr[i * 3] = hdr[i * 3] * (1 - al) + cr * al; hdr[i * 3 + 1] = hdr[i * 3 + 1] * (1 - al) + cg * al; hdr[i * 3 + 2] = hdr[i * 3 + 2] * (1 - al) + cb * al; }
          else { hdr[i * 3] = cr; hdr[i * 3 + 1] = cg; hdr[i * 3 + 2] = cb; }
        }
        if (mat.depthWrite && !mat.transparent) depth[i] = z;
      }
    }
  }
  function drawPoints(o, mat) {
    const geo = o.geometry, P = view(geo.attributes.position), Cv = mat.vcol ? view(geo.attributes.color) : null; if (!P) return;
    if (!drawSpan(geo, null, SPAN)) return;
    const m = mul4(VP, o.matrixWorld.elements, LM), mv = mul4(VIEW, o.matrixWorld.elements, LMV), webgpu = state.points === 'webgpu', size = webgpu ? 1 : mat.m.size ?? 1, atten = !webgpu && mat.m.sizeAttenuation !== false;
    const idx = geo.index ? geo.index.array : null, useFog = fog && mat.fog;
    for (let v = SPAN[0]; v < SPAN[1]; v++) {
      const i = idx ? idx[v] : v;
      const j = i * P.stride + P.off, x = P.arr[j] * P.scale, y = P.arr[j + 1] * P.scale, z = P.arr[j + 2] * P.scale;
      const cw = m[3] * x + m[7] * y + m[11] * z + m[15]; if (cw <= 0) continue;
      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / cw * 0.5 + 0.5) * W, sy = (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / cw * 0.5) * H, sz = (m[2] * x + m[6] * y + m[10] * z + m[14]) / cw;
      if (sz < zMin || sz > 1) continue;
      const px = Math.max(1, atten ? size * H * 0.5 / cw : size), r = px / 2; // three: size * (height/2) / -viewZ
      let cr = mat.cr, cg = mat.cg, cb = mat.cb; if (Cv) { const k = i * Cv.stride + Cv.off; cr *= Cv.arr[k] * Cv.scale; cg *= Cv.arr[k + 1] * Cv.scale; cb *= Cv.arr[k + 2] * Cv.scale; }
      if (useFog) { const f = fogFactor(-(mv[2] * x + mv[6] * y + mv[10] * z + mv[14])); cr += (fog.color.r - cr) * f; cg += (fog.color.g - cg) * f; cb += (fog.color.b - cb) * f; }
      for (let yy = Math.max(0, Math.floor(sy - r)); yy < Math.min(H, Math.ceil(sy + r)); yy++) for (let xx = Math.max(0, Math.floor(sx - r)); xx < Math.min(W, Math.ceil(sx + r)); xx++) {
        const k = yy * W + xx; if (mat.depthTest && !(sz < depth[k])) continue;
        if (mat.colorWrite) { hdr[k * 3] = cr; hdr[k * 3 + 1] = cg; hdr[k * 3 + 2] = cb; }
        if (mat.depthWrite) depth[k] = sz;
      }
    }
  }

  // ---------------------------------------------------------------- render
  function render(scene, camera) {
    const t0 = performance.now(), lap = (k, t) => { stats.passes[k] = Math.round((performance.now() - t) * 10) / 10; return performance.now(); };
    const tm = toneId(state.toneMapping);
    stats.meshes = stats.triangles = stats.culled = stats.shadowMaps = 0; stats.passes = {};
    mats = []; ENTRY = new Map(); PREP = new Map(); gE?.fill(0); pendingWire.length = 0;
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera.parent === null) camera.updateMatrixWorld();
    VP = mul4(camera.projectionMatrix.elements, camera.matrixWorldInverse.elements); INVVP = inv4(VP);
    VIEW = camera.matrixWorldInverse.elements; CAMERA = camera;
    zMin = camera.coordinateSystem === WEBGPU_CS ? 0 : -1;
    frustumPlanes(VP, zMin, FPL);
    const ce = camera.matrixWorld.elements; camPos = [ce[12], ce[13], ce[14]];
    { const l = Math.sqrt(ce[8] * ce[8] + ce[9] * ce[9] + ce[10] * ce[10]) || 1; camDir = [ce[8] / l, ce[9] / l, ce[10] / l]; }
    ortho = !!camera.isOrthographicCamera;
    fog = scene.fog ?? null;
    if (!PROBE_N) { const V3 = camera.position.constructor; PROBE_N = new V3(); PROBE_C = new V3(); }
    ENV = scene.environment ? getEnvironment(scene.environment) : null;
    ENVROT = envRotation(scene.environmentRotation); ENVINT = scene.environmentIntensity ?? 1;

    // collect drawables: one per (mesh, material) or per (mesh, group) for array materials, as three
    const opaque = [], blended = [], lines = [], points = [];
    shadowCasters = [];
    const sortZ = (o) => {
      const e = o.matrixWorld.elements, s = o.geometry?.boundingSphere, x = s ? s.center.x : 0, y = s ? s.center.y : 0, z = s ? s.center.z : 0;
      const wx = e[0] * x + e[4] * y + e[8] * z + e[12], wy = e[1] * x + e[5] * y + e[9] * z + e[13], wz = e[2] * x + e[6] * y + e[10] * z + e[14];
      return (VP[2] * wx + VP[6] * wy + VP[10] * wz + VP[14]) / (VP[3] * wx + VP[7] * wy + VP[11] * wz + VP[15]);
    };
    scene.traverseVisible((o) => {
      const camVisible = !(o.layers && camera.layers && !o.layers.test(camera.layers)); // hidden objects may still cast shadows
      const multi = Array.isArray(o.material);
      if (o.isLine || o.isPoints || o.isSprite) {
        if (!camVisible) return;
        for (const m of multi ? o.material : [o.material]) {
          if (!m || m.visible === false) continue;
          if (o.isLine) lines.push({ o, m });
          else if (o.isPoints) points.push({ o, m });
          else { const e = o.matrixWorld.elements; blended.push({ o, m, z: (VP[2] * e[12] + VP[6] * e[13] + VP[10] * e[14] + VP[14]) / (VP[3] * e[12] + VP[7] * e[13] + VP[11] * e[14] + VP[15]), ro: o.renderOrder || 0, sprite: true }); }
        }
        return;
      }
      if (!o.isMesh || !o.geometry?.attributes?.position) return;
      // array materials draw per geometry group (none: nothing, like three)
      const draws = multi ? o.geometry.groups.map((g) => ({ m: o.material[g.materialIndex], g })) : [{ m: o.material, g: null }];
      if (!draws.length) return;
      const p = prepare(o);
      // whole-object cull (instanced and batched meshes are culled per instance later)
      const visible = camVisible && (o.isInstancedMesh || o.isBatchedMesh || o.frustumCulled === false || !p.sphere || sphereVisible(FPL, o.matrixWorld.elements, p.sphere));
      if (camVisible && !visible) stats.culled++;
      let z = null;
      for (const { m, g } of draws) {
        if (!m || m.visible === false) continue;
        if (o.castShadow) shadowCasters.push({ o, m, g });
        if (!visible) continue;
        z ??= sortZ(o);
        const d = { o, m, g, z, ro: o.renderOrder || 0 };
        if ((m.transmission ?? 0) > 0 || (m.transparent && (m.opacity < 1 || m.alphaMap || m.map || m.vertexColors))) blended.push(d);
        else opaque.push(d);
      }
    });
    let t = performance.now();
    LIGHTS = gatherLights(scene);
    t = lap('shadows', t);

    // G-buffer, front to back (as three sorts opaque objects) so overdraw skips texture sampling
    opaque.sort((a, b) => a.ro - b.ro || a.z - b.z);
    depth.fill(Infinity); gM.fill(EMPTY);
    for (const { o, m, g } of opaque) {
      stats.meshes++;
      const p = prepare(o), mat = entry(m, o.receiveShadow ? 1 : 0);
      if (!drawSpan(o.geometry, g, SPAN)) continue;
      const vs = SPAN[0], ve = SPAN[1];
      if (mat.wireframe) { stats.culled += forDraws(o, p, FPL, vs, ve, (w, a, b) => pendingWire.push({ p, ed: wireEdges(o, p, a, b), w: Float64Array.from(w), mat, ic: [ICR, ICG, ICB] })); continue; }
      G_MAT = mat; G_P = p;
      stats.culled += forDraws(o, p, FPL, vs, ve, gCopy);
    }
    t = lap('gbuffer', t);

    // shade
    background(scene);
    for (let i = 0; i < N; i++) {
      const id = gM[i]; if (id === EMPTY) continue;
      const mat = mats[id];
      // reconstruct world position from depth
      const x = i % W, y = (i / W) | 0, nxp = (x + 0.5) / W * 2 - 1, nyp = 1 - (y + 0.5) / H * 2, z = depth[i], m = INVVP;
      const fw = m[3] * nxp + m[7] * nyp + m[11] * z + m[15];
      const px = (m[0] * nxp + m[4] * nyp + m[8] * z + m[12]) / fw, py = (m[1] * nxp + m[5] * nyp + m[9] * z + m[13]) / fw, pz = (m[2] * nxp + m[6] * nyp + m[10] * z + m[14]) / fw;
      SURF.nx = gN[i * 3]; SURF.ny = gN[i * 3 + 1]; SURF.nz = gN[i * 3 + 2];
      SURF.r = gA[i * 3]; SURF.g = gA[i * 3 + 1]; SURF.b = gA[i * 3 + 2]; SURF.a = 1;
      SURF.rough = gR[i * 3]; SURF.metal = gR[i * 3 + 1]; SURF.ao = gR[i * 3 + 2];
      if (gE) { SURF.er = gE[i * 3]; SURF.eg = gE[i * 3 + 1]; SURF.eb = gE[i * 3 + 2]; } else SURF.er = SURF.eg = SURF.eb = 0;
      if (!mat.colorWrite) continue;
      shade(mat, px, py, pz);
      hdr[i * 3] = C3[0]; hdr[i * 3 + 1] = C3[1]; hdr[i * 3 + 2] = C3[2];
    }
    t = lap('shade', t);

    // forward: lines/points, then transparent + transmissive back to front
    for (const { o, m } of lines) {
      const P = view(o.geometry?.attributes?.position); if (!P) continue;
      const mat = entry(m, 0), n = lineSegments(o);
      drawSegs(P, mat.vcol ? view(o.geometry.attributes.color) : null, SEG, n, o.matrixWorld.elements, mat, 1, 1, 1);
    }
    for (const { o, m } of points) drawPoints(o, entry(m, 0));
    for (const { p, ed, w, mat, ic } of pendingWire) drawSegs(p.P, mat.vcol ? p.C : null, ed, ed.length / 2, w, mat, ic[0], ic[1], ic[2]);
    if (blended.length) {
      blended.sort((a, b) => a.ro - b.ro || b.z - a.z);
      const opaqueHDR = blended.some((b) => (b.m.transmission ?? 0) > 0) ? hdr.slice() : null;
      for (const { o, m, g, sprite } of blended) {
        stats.meshes++;
        if (sprite) { drawSprite(o, entry(m, 2), camera); continue; }
        const p = prepare(o), mat = entry(m, o.receiveShadow ? 1 : 0);
        if (!drawSpan(o.geometry, g, SPAN)) continue;
        const vs = SPAN[0], ve = SPAN[1];
        fwdSrc = opaqueHDR;
        if (mat.wireframe) { forDraws(o, p, FPL, vs, ve, (w, a, b) => { const ed = wireEdges(o, p, a, b); drawSegs(p.P, mat.vcol ? p.C : null, ed, ed.length / 2, w, mat, ICR, ICG, ICB); }); continue; }
        // three: transparent DoubleSide draws the back faces, then the front faces (unless forceSinglePass)
        const twoPass = mat.transparent && mat.side === 2 && !m.forceSinglePass && !(mat.transmission > 0);
        for (let pass = twoPass ? 0 : 1; pass < 2; pass++) {
          SIDE = twoPass ? (pass === 0 ? 1 : 0) : -1;
          G_MAT = mat; G_P = p;
          forDraws(o, p, FPL, vs, ve, fCopy);
        }
        SIDE = -1;
      }
    }
    t = lap('forward', t);

    // output
    const ex = state.exposure;
    for (let i = 0; i < N; i++) {
      tonemap(tm, ex, hdr[i * 3], hdr[i * 3 + 1], hdr[i * 3 + 2], C3);
      out8[i * 4] = enc(C3[0]); out8[i * 4 + 1] = enc(C3[1]); out8[i * 4 + 2] = enc(C3[2]); out8[i * 4 + 3] = 255;
    }
    lap('output', t);
    stats.ms = performance.now() - t0;
    return out8;
  }

  // per-copy callbacks for forDraws: vertex stage over the copy's vertex range, then its triangles
  let G_MAT = null, G_P = null;
  function gCopy(w, vs, ve, v0, v1) { vertexStage(G_P, w, G_MAT, v0, v1); forEachTriangle(G_P.index, vs, ve, G_MAT, gRaster); }
  function fCopy(w, vs, ve, v0, v1) { vertexStage(G_P, w, G_MAT, v0, v1); forEachTriangle(G_P.index, vs, ve, G_MAT, fwdRaster); }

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
  function gRaster(T, front, mat) { curMat = mat; curFront = front; rasterize(T, gPixel, mat.depthTest, mat.attrsG, mat.dersG); }

  // forward raster callback (transparent / transmissive)
  let fwdSrc = null;
  function fPixel(idx, z) {
    const mat = curMat;
    evalSurface(mat, curFront);
    if (mat.alphaTest > 0 && SURF.a < mat.alphaTest) return;
    const px = A[11], py = A[12], pz = A[13];
    // transmission replaces diffuse (three: totalDiffuse = mix(totalDiffuse, transmitted, transmission))
    const albR = SURF.r, albG = SURF.g, albB = SURF.b, tr = mat.transmission;
    if (tr > 0) { SURF.r *= 1 - tr; SURF.g *= 1 - tr; SURF.b *= 1 - tr; }
    let a = shade(mat, px, py, pz);
    let r = C3[0], g = C3[1], b = C3[2];
    if (tr > 0 && fwdSrc) {
      // refract the view ray through the surface, march `thickness`, and sample the opaque image there
      let vx, vy, vz;
      if (ortho) { vx = -camDir[0]; vy = -camDir[1]; vz = -camDir[2]; }
      else { vx = px - camPos[0]; vy = py - camPos[1]; vz = pz - camPos[2]; const vl = 1 / (Math.sqrt(vx * vx + vy * vy + vz * vz) || 1); vx *= vl; vy *= vl; vz *= vl; }
      const nx = SURF.nx, ny = SURF.ny, nz = SURF.nz, eta = 1 / mat.ior, ci = -(nx * vx + ny * vy + nz * vz), k = 1 - eta * eta * (1 - ci * ci);
      let tx = vx, ty = vy, tz = vz;
      if (k > 0) { const s = eta * ci - Math.sqrt(k); tx = eta * vx + s * nx; ty = eta * vy + s * ny; tz = eta * vz + s * nz; }
      const th = Math.max(mat.thickness, 0.001), ex = px + tx * th, ey = py + ty * th, ez = pz + tz * th, m = VP;
      const cw = m[3] * ex + m[7] * ey + m[11] * ez + m[15];
      let sx = ((m[0] * ex + m[4] * ey + m[8] * ez + m[12]) / cw * 0.5 + 0.5) * W, sy = (0.5 - (m[1] * ex + m[5] * ey + m[9] * ez + m[13]) / cw * 0.5) * H;
      sx = Math.min(W - 1, Math.max(0, sx | 0)); sy = Math.min(H - 1, Math.max(0, sy | 0));
      const j = (sy * W + sx) * 3;
      // Beer-Lambert attenuation over the thickness, tinted by the base colour
      const inf = mat.attDist === Infinity, ar = inf ? 1 : Math.pow(mat.attColor[0], th / mat.attDist), ag = inf ? 1 : Math.pow(mat.attColor[1], th / mat.attDist), ab = inf ? 1 : Math.pow(mat.attColor[2], th / mat.attDist);
      const nv = Math.max(ci, 0), F = 0.04 + 0.96 * Math.pow(1 - nv, 5), T = tr * (1 - F) * (1 - SURF.metal);
      r += fwdSrc[j] * albR * ar * T; g += fwdSrc[j + 1] * albG * ag * T; b += fwdSrc[j + 2] * albB * ab * T;
      a = 1;
    }
    if (!mat.colorWrite) return;
    const o = idx * 3;
    if (tr > 0) { hdr[o] = r; hdr[o + 1] = g; hdr[o + 2] = b; } // diffuse already scaled by 1 - transmission above
    else { hdr[o] = hdr[o] * (1 - a) + r * a; hdr[o + 1] = hdr[o + 1] * (1 - a) + g * a; hdr[o + 2] = hdr[o + 2] * (1 - a) + b * a; }
    if (mat.depthWrite && (!mat.transparent || tr > 0)) depth[idx] = z;
  }
  function fwdRaster(T, front, mat) {
    curMat = mat; curFront = mat.side === 1 ? false : front;
    // transmissive surfaces: only the front faces (three renders back faces first into the transmission pass)
    if (mat.transmission > 0 && !front) return;
    rasterize(T, fPixel, mat.depthTest, mat.attrsF, mat.dersF);
  }
  const pendingWire = [];

  // Sprite: a camera-facing quad built like three's sprite vertex shader (center, rotation, sizeAttenuation)
  const SPRITE_IDX = new Uint16Array([0, 1, 2, 0, 2, 3]);
  const CORNERS = [-0.5, -0.5, 0, 0, 0.5, -0.5, 1, 0, 0.5, 0.5, 1, 1, -0.5, 0.5, 0, 1];
  function drawSprite(o, mat, camera) {
    const mw = o.matrixWorld.elements, V = camera.matrixWorldInverse.elements, IV = camera.matrixWorld.elements;
    const mvx = V[0] * mw[12] + V[4] * mw[13] + V[8] * mw[14] + V[12], mvy = V[1] * mw[12] + V[5] * mw[13] + V[9] * mw[14] + V[13], mvz = V[2] * mw[12] + V[6] * mw[13] + V[10] * mw[14] + V[14];
    let sx = Math.sqrt(mw[0] * mw[0] + mw[1] * mw[1] + mw[2] * mw[2]), sy = Math.sqrt(mw[4] * mw[4] + mw[5] * mw[5] + mw[6] * mw[6]);
    if (mat.m.sizeAttenuation === false && camera.isPerspectiveCamera) { sx *= -mvz; sy *= -mvz; }
    const rot = mat.m.rotation ?? 0, cr = Math.cos(rot), sr = Math.sin(rot), cx = o.center?.x ?? 0.5, cy = o.center?.y ?? 0.5;
    ensure(4); stampId++;
    for (let k = 0; k < 4; k++) {
      STAMP[k] = stampId;
      const px0 = CORNERS[k * 4], py0 = CORNERS[k * 4 + 1], u = CORNERS[k * 4 + 2], v = CORNERS[k * 4 + 3], ax = (px0 - (cx - 0.5)) * sx, ay = (py0 - (cy - 0.5)) * sy;
      const vx = mvx + cr * ax - sr * ay, vy = mvy + sr * ax + cr * ay, vz = mvz;
      const wx = IV[0] * vx + IV[4] * vy + IV[8] * vz + IV[12], wy = IV[1] * vx + IV[5] * vy + IV[9] * vz + IV[13], wz = IV[2] * vx + IV[6] * vy + IV[10] * vz + IV[14];
      const b = k * VS, m = VP;
      VB[b] = m[0] * wx + m[4] * wy + m[8] * wz + m[12]; VB[b + 1] = m[1] * wx + m[5] * wy + m[9] * wz + m[13]; VB[b + 2] = m[2] * wx + m[6] * wy + m[10] * wz + m[14]; VB[b + 3] = m[3] * wx + m[7] * wy + m[11] * wz + m[15];
      VB[b + 4] = 0; VB[b + 5] = 0; VB[b + 6] = 1; VB[b + 7] = VB[b + 9] = u; VB[b + 8] = VB[b + 10] = v;
      VB[b + 11] = VB[b + 12] = VB[b + 13] = VB[b + 14] = 1; VB[b + 15] = wx; VB[b + 16] = wy; VB[b + 17] = wz;
      const iw = 1 / VB[b + 3], sv = k * 4; SV[sv] = (VB[b] * iw * 0.5 + 0.5) * W; SV[sv + 1] = (0.5 - VB[b + 1] * iw * 0.5) * H; SV[sv + 2] = VB[b + 2] * iw; SV[sv + 3] = iw;
    }
    DET = 1; fwdSrc = null;
    forEachTriangle(SPRITE_IDX, 0, 6, mat, fwdRaster);
  }

  return { render, width: W, height: H, stats, state, get color() { return out8; }, depth };
}
