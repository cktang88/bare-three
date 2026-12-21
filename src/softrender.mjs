// softrender: a tiny CPU rasterizer that draws a three.js scene graph. Plain JS, zero deps beyond the
// `three` objects you hand it, so it runs in Node, Bun, Deno, workers and browsers alike.
//
// Model: per-vertex lighting (Gouraud) with three's physical light units (Lambert /π + GGX specular),
// hemisphere/ambient/directional/point/spot lights, vertex colours, emissive, flat shading, exp/linear
// fog, ACES or no tone mapping, sRGB output. Per-pixel: depth test, perspective-correct texture
// sampling (DataTexture-style `image.data`), alpha blending for transparent materials.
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

const PI = Math.PI, INV_PI = 1 / Math.PI;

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

/**
 * @param {{ width: number, height: number, toneMapping?: 'aces'|'none', exposure?: number }} opts
 */
export function createSoftRenderer(opts) {
  const W = opts.width | 0, H = opts.height | 0, N = W * H;
  const color = new Uint8ClampedArray(N * 4);
  const color32 = new Uint32Array(color.buffer);
  const depth = new Float32Array(N);
  const state = { toneMapping: opts.toneMapping ?? 'aces', exposure: opts.exposure ?? 1 };

  // per-vertex scratch, grown on demand: clip xyzw, out colour rgb (0..1 display, or linear light for
  // textured meshes), alpha, uv
  let cap = 0, clip, scr, outc, wpos, vcr, vcol, valpha, vuv, vfog;
  function ensure(n) {
    if (n <= cap) return;
    cap = Math.max(n, cap * 2, 1024);
    clip = new Float32Array(cap * 4); scr = new Float32Array(cap * 4); outc = new Uint8Array(cap); wpos = new Float32Array(cap * 3);
    vcr = new Float32Array(cap * 3); vcol = new Float32Array(cap * 3); valpha = new Float32Array(cap);
    vuv = new Float32Array(cap * 2); vfog = new Float32Array(cap);
  }
  const tmp3 = new Float32Array(3);

  // polygon clip scratch: up to 9 verts after the near plane, each x y z w r g b a u v f
  const STRIDE = 11;
  const polyA = new Float32Array(9 * STRIDE), polyB = new Float32Array(9 * STRIDE);
  const sv = new Float32Array(3 * STRIDE); // screen-space triangle

  /** Collect lights once per frame into flat arrays (world space). */
  function gatherLights(scene) {
    const L = { amb: [0, 0, 0], hemi: [], dir: [], point: [], spot: [] };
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
          L.spot.push(p);
        } else L.point.push(p);
      }
    });
    return L;
  }

  function distAtten(d, cutoff, decay) {
    let f = Math.pow(Math.max(d, 0.01), -decay);
    if (cutoff > 0) { const r = d / cutoff; const s = Math.max(0, Math.min(1, 1 - r * r * r * r)); f *= s * s; }
    return f;
  }

  // light accumulator for the current vertex (avoids closures and allocation in the hot path)
  const acc = new Float64Array(3);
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
    acc[0] += cr * k * (M.sr + (1 - M.sr) * fw); acc[1] += cg * k * (M.sg + (1 - M.sg) * fw); acc[2] += cb * k * (M.sb + (1 - M.sb) * fw);
  }

  /**
   * Shade one vertex with three's physical model: diffuse = albedo/π · E, spec = GGX(D·V·F) · E.
   * Writes linear outgoing radiance (before tone mapping) to tmp3.
   */
  function shade(L, px, py, pz, nx, ny, nz, vx, vy, vz, M) {
    if (M.unlit) { tmp3[0] = M.dr + M.emr; tmp3[1] = M.dg + M.emg; tmp3[2] = M.db + M.emb; return; }
    let er = L.amb[0], eg = L.amb[1], eb = L.amb[2]; // indirect irradiance
    const hemi = L.hemi;
    for (let i = 0; i < hemi.length; i++) {
      const h = hemi[i], w = 0.5 * (nx * h.d[0] + ny * h.d[1] + nz * h.d[2]) + 0.5;
      er += h.gnd[0] + (h.sky[0] - h.gnd[0]) * w; eg += h.gnd[1] + (h.sky[1] - h.gnd[1]) * w; eb += h.gnd[2] + (h.sky[2] - h.gnd[2]) * w;
    }
    acc[0] = er * M.dr * INV_PI; acc[1] = eg * M.dg * INV_PI; acc[2] = eb * M.db * INV_PI;
    gnx = nx; gny = ny; gnz = nz; gvx = vx; gvy = vy; gvz = vz; gM = M;
    gnv = Math.max(nx * vx + ny * vy + nz * vz, 1e-4);
    const dir = L.dir;
    for (let i = 0; i < dir.length; i++) { const d = dir[i]; direct(d.d[0], d.d[1], d.d[2], d.c[0], d.c[1], d.c[2]); }
    for (let i = 0; i < L.point.length; i++) {
      const p = L.point[i];
      let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz; const dl = Math.sqrt(lx * lx + ly * ly + lz * lz) || 1; lx /= dl; ly /= dl; lz /= dl;
      const f = distAtten(dl, p.dist, p.decay); direct(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f);
    }
    for (let i = 0; i < L.spot.length; i++) {
      const p = L.spot[i];
      let lx = p.p[0] - px, ly = p.p[1] - py, lz = p.p[2] - pz; const dl = Math.sqrt(lx * lx + ly * ly + lz * lz) || 1; lx /= dl; ly /= dl; lz /= dl;
      const cosA = lx * p.d[0] + ly * p.d[1] + lz * p.d[2];
      if (cosA <= p.cosOuter) continue;
      const t = Math.min(1, (cosA - p.cosOuter) / Math.max(p.cosInner - p.cosOuter, 1e-4)), sc = t * t * (3 - 2 * t);
      const f = distAtten(dl, p.dist, p.decay) * sc; direct(lx, ly, lz, p.c[0] * f, p.c[1] * f, p.c[2] * f);
    }
    tmp3[0] = acc[0] + M.emr; tmp3[1] = acc[1] + M.emg; tmp3[2] = acc[2] + M.emb;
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
    const tex = m.map && m.map.image && m.map.image.data && m.map.image.width ? m.map : null;
    return {
      cr: c.r, cg: c.g, cb: c.b, k: 1 - metal, dr: 0, dg: 0, db: 0,
      emr: em ? em.r * ei : 0, emg: em ? em.g * ei : 0, emb: em ? em.b * ei : 0,
      alpha2: rough ** 4, sr, sg, sb, spec, unlit,
      opacity: m.opacity ?? 1, transparent: !!m.transparent, side: m.side ?? 0, flat: !!m.flatShading,
      vertexColors: !!m.vertexColors, tex, depthTest: m.depthTest !== false, depthWrite: m.depthWrite !== false,
      fog: m.fog !== false,
    };
  }

  function fogFactor(fog, viewDist) {
    if (!fog) return 0;
    if (fog.isFogExp2) { const d = fog.density * viewDist; return 1 - Math.exp(-d * d); }
    return Math.max(0, Math.min(1, (viewDist - fog.near) / (fog.far - fog.near)));
  }

  /** Clip polygon (in `inp`, n verts) against w + z >= 0 (near). Returns vertex count in `out`. */
  function clipNear(inp, n, out) {
    let m = 0;
    for (let i = 0; i < n; i++) {
      const a = i * STRIDE, b = ((i + 1) % n) * STRIDE;
      const da = inp[a + 3] + inp[a + 2], db = inp[b + 3] + inp[b + 2];
      if (da >= 0) { for (let k = 0; k < STRIDE; k++) out[m * STRIDE + k] = inp[a + k]; m++; }
      if ((da >= 0) !== (db >= 0)) {
        const t = da / (da - db);
        for (let k = 0; k < STRIDE; k++) out[m * STRIDE + k] = inp[a + k] + (inp[b + k] - inp[a + k]) * t;
        m++;
      }
    }
    return m;
  }

  /** Rasterize one screen-space triangle from `sv` (x y z(ndc) 1/w r g b a u/w v/w f). No allocation. */
  function rasterTri(M, blend, cullMode) {
    let area = (sv[STRIDE] - sv[0]) * (sv[2 * STRIDE + 1] - sv[1]) - (sv[2 * STRIDE] - sv[0]) * (sv[STRIDE + 1] - sv[1]);
    if (area === 0 || area !== area) return;
    // screen y points down, so a CCW (front) triangle in NDC has negative area here
    const front = area < 0;
    if ((cullMode === 0 && !front) || (cullMode === 1 && front)) return;
    let B = STRIDE, C = 2 * STRIDE; // swap to positive orientation
    if (area < 0) { B = 2 * STRIDE; C = STRIDE; area = -area; }
    const ax = sv[0], ay = sv[1], bx = sv[B], by = sv[B + 1], cx = sv[C], cy = sv[C + 1];
    // pixel centres at +0.5: covered pixels lie in [ceil(min-0.5), floor(max-0.5)]
    let minX = Math.ceil(Math.min(ax, bx, cx) - 0.5), maxX = Math.floor(Math.max(ax, bx, cx) - 0.5);
    let minY = Math.ceil(Math.min(ay, by, cy) - 0.5), maxY = Math.floor(Math.max(ay, by, cy) - 0.5);
    if (minX < 0) minX = 0; if (maxX > W - 1) maxX = W - 1; if (minY < 0) minY = 0; if (maxY > H - 1) maxY = H - 1;
    if (minX > maxX || minY > maxY) return;
    const inv = 1 / area;
    const ex1 = bx - ax, ey1 = by - ay, ex2 = cx - ax, ey2 = cy - ay;
    const l1dx = ey2 * inv, l1dy = -ex2 * inv, l2dx = -ey1 * inv, l2dy = ex1 * inv;
    // attribute planes: value(p) = v0 + dx*(px-ax) + dy*(py-ay)
    let d1 = sv[B + 2] - sv[2], d2 = sv[C + 2] - sv[2];
    const z0 = sv[2], zdx = d1 * l1dx + d2 * l2dx, zdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 4] - sv[4]; d2 = sv[C + 4] - sv[4]; const r0 = sv[4], rdx = d1 * l1dx + d2 * l2dx, rdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 5] - sv[5]; d2 = sv[C + 5] - sv[5]; const g0 = sv[5], gdx = d1 * l1dx + d2 * l2dx, gdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 6] - sv[6]; d2 = sv[C + 6] - sv[6]; const b0 = sv[6], bdx = d1 * l1dx + d2 * l2dx, bdy = d1 * l1dy + d2 * l2dy;
    d1 = sv[B + 7] - sv[7]; d2 = sv[C + 7] - sv[7]; const a0 = sv[7], adx = d1 * l1dx + d2 * l2dx, ady = d1 * l1dy + d2 * l2dy;
    // edge functions E(p) = ex*px + ey*py + ec, inside when all three >= 0
    const e0x = -(cy - by), e0y = cx - bx, e0c = (cy - by) * bx - (cx - bx) * by;
    const e1x = -(ay - cy), e1y = ax - cx, e1c = (ay - cy) * cx - (ax - cx) * cy;
    const e2x = -(by - ay), e2y = bx - ax, e2c = (by - ay) * ax - (bx - ax) * ay;
    const depthTest = M.depthTest, depthWrite = M.depthWrite && !blend;
    if (M.tex) { rasterTex(M, blend, B, C, minY, maxY, minX, maxX, l1dx, l1dy, l2dx, l2dy, e0x, e0y, e0c, e1x, e1y, e1c, e2x, e2y, e2c, z0, zdx, zdy, r0, rdx, rdy, g0, gdx, gdy, b0, bdx, bdy, a0, adx, ady); return; }
    // opaque untextured: constant-colour fast path for flat-coloured triangles
    for (let y = minY; y <= maxY; y++) {
      const py = y + 0.5;
      let lo = minX, hi = maxX, c, t;
      c = e0y * py + e0c; if (e0x > 0) { t = Math.ceil(-c / e0x - 0.5); if (t > lo) lo = t; } else if (e0x < 0) { t = Math.floor(-c / e0x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e1y * py + e1c; if (e1x > 0) { t = Math.ceil(-c / e1x - 0.5); if (t > lo) lo = t; } else if (e1x < 0) { t = Math.floor(-c / e1x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e2y * py + e2c; if (e2x > 0) { t = Math.ceil(-c / e2x - 0.5); if (t > lo) lo = t; } else if (e2x < 0) { t = Math.floor(-c / e2x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      if (lo > hi) continue;
      const dy = py - ay, dx0 = lo + 0.5 - ax;
      let z = z0 + zdx * dx0 + zdy * dy, r = r0 + rdx * dx0 + rdy * dy, g = g0 + gdx * dx0 + gdy * dy, b = b0 + bdx * dx0 + bdy * dy;
      let idx = y * W + lo;
      if (!blend) {
        for (let x = lo; x <= hi; x++, idx++) {
          if (!depthTest || (z < depth[idx] && z >= -1)) {
            color32[idx] = 0xff000000 | (((b * 255 + 0.5) | 0) << 16) | (((g * 255 + 0.5) | 0) << 8) | ((r * 255 + 0.5) | 0);
            if (depthWrite) depth[idx] = z;
          }
          z += zdx; r += rdx; g += gdx; b += bdx;
        }
      } else {
        let a = a0 + adx * dx0 + ady * dy;
        for (let x = lo; x <= hi; x++, idx++) {
          if (!depthTest || (z < depth[idx] && z >= -1)) {
            const o = idx * 4, ia = 1 - a;
            color[o] = r * a * 255 + color[o] * ia; color[o + 1] = g * a * 255 + color[o + 1] * ia; color[o + 2] = b * a * 255 + color[o + 2] * ia;
          }
          z += zdx; r += rdx; g += gdx; b += bdx; a += adx;
        }
      }
    }
  }

  /** Textured variant: perspective-correct uv, nearest texel, per-pixel fog + tone map + encode. */
  function rasterTex(M, blend, B, C, minY, maxY, minX, maxX, l1dx, l1dy, l2dx, l2dy, e0x, e0y, e0c, e1x, e1y, e1c, e2x, e2y, e2c, z0, zdx, zdy, r0, rdx, rdy, g0, gdx, gdy, b0, bdx, bdy, a0, adx, ady) {
    const ax = sv[0], ay = sv[1];
    const pl = (k) => { const d1 = sv[B + k] - sv[k], d2 = sv[C + k] - sv[k]; P[0] = sv[k]; P[1] = d1 * l1dx + d2 * l2dx; P[2] = d1 * l1dy + d2 * l2dy; };
    pl(3); const q0 = P[0], qdx = P[1], qdy = P[2];
    pl(8); const u0 = P[0], udx = P[1], udy = P[2];
    pl(9); const v0 = P[0], vdx = P[1], vdy = P[2];
    pl(10); const f0 = P[0], fdx = P[1], fdy = P[2];
    const tex = M.tex, tw = tex.image.width, th = tex.image.height, td = tex.image.data;
    const tsrgb = tex.colorSpace === 'srgb', tstride = (td.length / (tw * th)) | 0;
    const rs = tex.wrapS === 1000, rt = tex.wrapT === 1000, tflip = !!tex.flipY;
    const fogC = curFogColor, tm = state.toneMapping === 'aces', expo = state.exposure;
    const depthTest = M.depthTest, depthWrite = M.depthWrite && !blend;
    for (let y = minY; y <= maxY; y++) {
      const py = y + 0.5;
      let lo = minX, hi = maxX, c, t;
      c = e0y * py + e0c; if (e0x > 0) { t = Math.ceil(-c / e0x - 0.5); if (t > lo) lo = t; } else if (e0x < 0) { t = Math.floor(-c / e0x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e1y * py + e1c; if (e1x > 0) { t = Math.ceil(-c / e1x - 0.5); if (t > lo) lo = t; } else if (e1x < 0) { t = Math.floor(-c / e1x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      c = e2y * py + e2c; if (e2x > 0) { t = Math.ceil(-c / e2x - 0.5); if (t > lo) lo = t; } else if (e2x < 0) { t = Math.floor(-c / e2x - 0.5); if (t < hi) hi = t; } else if (c < 0) continue;
      if (lo > hi) continue;
      const dy = py - ay, dx0 = lo + 0.5 - ax;
      let z = z0 + zdx * dx0 + zdy * dy, r = r0 + rdx * dx0 + rdy * dy, g = g0 + gdx * dx0 + gdy * dy, b = b0 + bdx * dx0 + bdy * dy;
      let a = a0 + adx * dx0 + ady * dy, q = q0 + qdx * dx0 + qdy * dy, u = u0 + udx * dx0 + udy * dy, v = v0 + vdx * dx0 + vdy * dy, f = f0 + fdx * dx0 + fdy * dy;
      let idx = y * W + lo;
      for (let x = lo; x <= hi; x++, idx++) {
        if (!depthTest || (z < depth[idx] && z >= -1)) {
          const w = 1 / q; let s = u * w, tt = v * w;
          s = rs ? s - Math.floor(s) : s < 0 ? 0 : s > 1 ? 1 : s;
          tt = rt ? tt - Math.floor(tt) : tt < 0 ? 0 : tt > 1 ? 1 : tt;
          if (tflip) tt = 1 - tt;
          let ty = (tt * th) | 0; if (ty >= th) ty = th - 1; let tx = (s * tw) | 0; if (tx >= tw) tx = tw - 1;
          const ti = (ty * tw + tx) * tstride;
          let R = r * (tsrgb ? SRGB_DEC[td[ti]] : td[ti] / 255), G = g * (tsrgb ? SRGB_DEC[td[ti + 1]] : td[ti + 1] / 255), Bc = b * (tsrgb ? SRGB_DEC[td[ti + 2]] : td[ti + 2] / 255);
          const Al = tstride === 4 ? a * td[ti + 3] / 255 : a;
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
        z += zdx; r += rdx; g += gdx; b += bdx; a += adx; q += qdx; u += udx; v += vdx; f += fdx;
      }
    }
  }
  const P = new Float64Array(3);

  let curFogColor = null;
  const stats = { meshes: 0, vertices: 0, triangles: 0, ms: 0 };

  /** Flatten an attribute to (array, stride, offset, scale) so the hot loop reads typed arrays directly. */
  function view(attr) {
    if (!attr) return null;
    const inter = attr.isInterleavedBufferAttribute;
    const arr = inter ? attr.data.array : attr.array, stride = inter ? attr.data.stride : attr.itemSize, off = inter ? attr.offset : 0;
    let scale = 1;
    if (attr.normalized) scale = arr instanceof Uint8Array ? 1 / 255 : arr instanceof Uint16Array ? 1 / 65535 : arr instanceof Int8Array ? 1 / 127 : arr instanceof Int16Array ? 1 / 32767 : 1;
    return { arr, stride, off, scale, size: attr.itemSize };
  }

  /** Transform + shade every vertex of one (mesh, instance), then rasterize its triangles. */
  function drawMesh(mesh, M, mat, L, vp, cam, fog, blend, instanceMatrix, instanceColor) {
    const geo = mesh.geometry, posA = geo.attributes.position;
    if (!posA) return;
    const nrmA = geo.attributes.normal;
    const P = view(posA), Nv = view(nrmA), Cv = M.vertexColors ? view(geo.attributes.color) : null, Uv = M.tex ? view(geo.attributes.uv) : null;
    const n = posA.count; ensure(n);
    let w = mesh.matrixWorld.elements;
    if (instanceMatrix) w = mul4(w, instanceMatrix);
    const nm = normalMat(w);
    const det = w[0] * (w[5] * w[10] - w[6] * w[9]) - w[1] * (w[4] * w[10] - w[6] * w[8]) + w[2] * (w[4] * w[9] - w[5] * w[8]);
    const e = vp, cpx = cam[0], cpy = cam[1], cpz = cam[2];
    const skinned = mesh.isSkinnedMesh || !!(geo.morphAttributes && geo.morphAttributes.position && mesh.morphTargetInfluences && mesh.morphTargetInfluences.some((x) => x));
    const sp = skinned ? new mesh.position.constructor() : null; // a Vector3 from the same three build
    const flat = M.flat || !nrmA;
    let cr = M.cr, cg = M.cg, cb = M.cb;
    if (instanceColor) { cr *= instanceColor[0]; cg *= instanceColor[1]; cb *= instanceColor[2]; }
    const op = M.opacity, textured = !!M.tex, tm = state.toneMapping === 'aces', expo = state.exposure;
    const pa = P.arr, ps = P.stride, po = P.off, pk = P.scale;
    const useFog = M.fog && fog;
    let allIn = true;
    for (let i = 0; i < n; i++) {
      let lx, ly, lz;
      if (skinned) { mesh.getVertexPosition(i, sp); lx = sp.x; ly = sp.y; lz = sp.z; }
      else { const j = i * ps + po; lx = pa[j] * pk; ly = pa[j + 1] * pk; lz = pa[j + 2] * pk; }
      const wx = w[0] * lx + w[4] * ly + w[8] * lz + w[12], wy = w[1] * lx + w[5] * ly + w[9] * lz + w[13], wz = w[2] * lx + w[6] * ly + w[10] * lz + w[14];
      const i3 = i * 3; wpos[i3] = wx; wpos[i3 + 1] = wy; wpos[i3 + 2] = wz;
      const cx = e[0] * wx + e[4] * wy + e[8] * wz + e[12], cy = e[1] * wx + e[5] * wy + e[9] * wz + e[13];
      const cz = e[2] * wx + e[6] * wy + e[10] * wz + e[14], cw = e[3] * wx + e[7] * wy + e[11] * wz + e[15];
      const o4 = i * 4;
      clip[o4] = cx; clip[o4 + 1] = cy; clip[o4 + 2] = cz; clip[o4 + 3] = cw;
      outc[i] = (cx < -cw ? 1 : 0) | (cx > cw ? 2 : 0) | (cy < -cw ? 4 : 0) | (cy > cw ? 8 : 0) | (cz < -cw ? 16 : 0) | (cz > cw ? 32 : 0);
      if (cz + cw < 0) allIn = false;
      else { const iw = 1 / cw; scr[o4] = (cx * iw * 0.5 + 0.5) * W; scr[o4 + 1] = (0.5 - cy * iw * 0.5) * H; scr[o4 + 2] = cz * iw; scr[o4 + 3] = iw; }
      const vx0 = cpx - wx, vy0 = cpy - wy, vz0 = cpz - wz, vd = Math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0) || 1;
      vfog[i] = useFog ? fogFactor(fog, vd) : 0;
      let ar = 1, ag = 1, ab = 1, aa = 1;
      if (Cv) { const j = i * Cv.stride + Cv.off, k = Cv.scale, a = Cv.arr; ar = a[j] * k; ag = a[j + 1] * k; ab = a[j + 2] * k; if (Cv.size === 4) aa = a[j + 3] * k; }
      valpha[i] = op * aa;
      if (Uv) { const j = i * Uv.stride + Uv.off; vuv[i * 2] = Uv.arr[j] * Uv.scale; vuv[i * 2 + 1] = Uv.arr[j + 1] * Uv.scale; }
      if (flat) { vcr[i3] = cr * ar; vcr[i3 + 1] = cg * ag; vcr[i3 + 2] = cb * ab; continue; } // shaded per face below
      const j = i * Nv.stride + Nv.off, na = Nv.arr, nk = Nv.scale;
      const nx = na[j] * nk, ny = na[j + 1] * nk, nz = na[j + 2] * nk;
      let tx = nm[0] * nx + nm[3] * ny + nm[6] * nz, ty = nm[1] * nx + nm[4] * ny + nm[7] * nz, tz = nm[2] * nx + nm[5] * ny + nm[8] * nz;
      const nl = Math.sqrt(tx * tx + ty * ty + tz * tz) || 1; tx /= nl; ty /= nl; tz /= nl;
      // DoubleSide: light the side facing the camera (per-vertex approximation of gl_FrontFacing)
      if (M.side === 2 && tx * vx0 + ty * vy0 + tz * vz0 < 0) { tx = -tx; ty = -ty; tz = -tz; }
      shadeVertex(L, M, i, wx, wy, wz, tx, ty, tz, vx0 / vd, vy0 / vd, vz0 / vd, cr * ar, cg * ag, cb * ab, textured, tm, expo, fog);
    }
    const index = geo.index ? geo.index.array : null;
    const triCount = index ? (index.length / 3) | 0 : (n / 3) | 0;
    const groups = geo.groups.length && Array.isArray(mesh.material) ? geo.groups : null;
    // DoubleSide: no culling; FrontSide: cull back; BackSide: cull front. Mirrored transforms flip winding.
    let cull = M.side === 2 ? 2 : M.side === 1 ? 1 : 0;
    if (det < 0 && cull !== 2) cull = 1 - cull;
    const dr = geo.drawRange, first = (dr.start / 3) | 0;
    const last = dr.count === Infinity ? triCount : Math.min(triCount, ((dr.start + dr.count) / 3) | 0);
    let drawn = 0;
    for (let t = first; t < last; t++) {
      if (groups && !inGroup(groups, t * 3, mesh.material, mat)) continue;
      const i0 = index ? index[t * 3] : t * 3, i1 = index ? index[t * 3 + 1] : t * 3 + 1, i2 = index ? index[t * 3 + 2] : t * 3 + 2;
      if (outc[i0] & outc[i1] & outc[i2]) continue; // all outside one clip plane
      drawn++;
      if (flat) shadeFace(L, M, cam, fog, i0, i1, i2, textured, tm, expo);
      const near = allIn || (clip[i0 * 4 + 2] + clip[i0 * 4 + 3] >= 0 && clip[i1 * 4 + 2] + clip[i1 * 4 + 3] >= 0 && clip[i2 * 4 + 2] + clip[i2 * 4 + 3] >= 0);
      if (near) {
        // fast path: screen coords precomputed per vertex
        loadScreen(0, i0, flat ? 0 : -1, textured); loadScreen(STRIDE, i1, flat ? 1 : -1, textured); loadScreen(2 * STRIDE, i2, flat ? 2 : -1, textured);
        rasterTri(M, blend, cull);
      } else clipAndRaster(M, blend, cull, i0, i1, i2, flat, textured);
    }
    stats.vertices += n; stats.triangles += drawn;
  }

  // per-face colours for flat shading (3 corners)
  const faceCol = new Float32Array(9);
  function loadScreen(o, i, fc, textured) {
    const i4 = i * 4;
    sv[o] = scr[i4]; sv[o + 1] = scr[i4 + 1]; sv[o + 2] = scr[i4 + 2]; sv[o + 3] = scr[i4 + 3];
    if (fc >= 0) { sv[o + 4] = faceCol[fc * 3]; sv[o + 5] = faceCol[fc * 3 + 1]; sv[o + 6] = faceCol[fc * 3 + 2]; }
    else { sv[o + 4] = vcol[i * 3]; sv[o + 5] = vcol[i * 3 + 1]; sv[o + 6] = vcol[i * 3 + 2]; }
    sv[o + 7] = valpha[i];
    if (textured) { const iw = scr[i4 + 3]; sv[o + 8] = vuv[i * 2] * iw; sv[o + 9] = vuv[i * 2 + 1] * iw; sv[o + 10] = vfog[i] * iw; }
  }

  function shadeFace(L, M, cam, fog, i0, i1, i2, textured, tm, expo) {
    const a = i0 * 3, b = i1 * 3, c = i2 * 3;
    const ux = wpos[b] - wpos[a], uy = wpos[b + 1] - wpos[a + 1], uz = wpos[b + 2] - wpos[a + 2];
    const vx = wpos[c] - wpos[a], vy = wpos[c + 1] - wpos[a + 1], vz = wpos[c + 2] - wpos[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1; nx /= nl; ny /= nl; nz /= nl;
    for (let k = 0; k < 3; k++) {
      const i = k === 0 ? i0 : k === 1 ? i1 : i2, o = i * 3;
      const vx0 = cam[0] - wpos[o], vy0 = cam[1] - wpos[o + 1], vz0 = cam[2] - wpos[o + 2], vd = Math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0) || 1;
      const s = (nx * vx0 + ny * vy0 + nz * vz0) < 0 && M.side === 2 ? -1 : 1;
      shadeVertex(L, M, i, wpos[o], wpos[o + 1], wpos[o + 2], nx * s, ny * s, nz * s, vx0 / vd, vy0 / vd, vz0 / vd, vcr[o], vcr[o + 1], vcr[o + 2], textured, tm, expo, fog);
      faceCol[k * 3] = vcol[o]; faceCol[k * 3 + 1] = vcol[o + 1]; faceCol[k * 3 + 2] = vcol[o + 2];
    }
  }

  /** Slow path for triangles crossing the near plane: clip in homogeneous space, fan, project. */
  function clipAndRaster(M, blend, cull, i0, i1, i2, flat, textured) {
    for (let k = 0; k < 3; k++) {
      const i = k === 0 ? i0 : k === 1 ? i1 : i2, o = k * STRIDE, i4 = i * 4;
      polyA[o] = clip[i4]; polyA[o + 1] = clip[i4 + 1]; polyA[o + 2] = clip[i4 + 2]; polyA[o + 3] = clip[i4 + 3];
      const src = flat ? faceCol : vcol, si = flat ? k * 3 : i * 3;
      polyA[o + 4] = src[si]; polyA[o + 5] = src[si + 1]; polyA[o + 6] = src[si + 2]; polyA[o + 7] = valpha[i];
      polyA[o + 8] = vuv[i * 2]; polyA[o + 9] = vuv[i * 2 + 1]; polyA[o + 10] = vfog[i];
    }
    const n = clipNear(polyA, 3, polyB); if (n < 3) return;
    for (let k = 0; k < n; k++) {
      const o = k * STRIDE, iw = 1 / polyB[o + 3];
      polyB[o] = (polyB[o] * iw * 0.5 + 0.5) * W; polyB[o + 1] = (0.5 - polyB[o + 1] * iw * 0.5) * H; polyB[o + 2] *= iw; polyB[o + 3] = iw;
      if (textured) { polyB[o + 8] *= iw; polyB[o + 9] *= iw; polyB[o + 10] *= iw; }
    }
    for (let k = 1; k + 1 < n; k++) {
      for (let j = 0; j < STRIDE; j++) { sv[j] = polyB[j]; sv[STRIDE + j] = polyB[k * STRIDE + j]; sv[2 * STRIDE + j] = polyB[(k + 1) * STRIDE + j]; }
      rasterTri(M, blend, cull);
    }
  }

  function shadeVertex(L, M, i, wx, wy, wz, nx, ny, nz, vx, vy, vz, cr, cg, cb, textured, tm, expo, fog) {
    // textured: shade with white albedo, multiply the texel per pixel (fog/tone map per pixel too)
    const k = M.k;
    M.dr = textured ? k : cr * k; M.dg = textured ? k : cg * k; M.db = textured ? k : cb * k;
    if (M.unlit) { M.dr = textured ? 1 : cr; M.dg = textured ? 1 : cg; M.db = textured ? 1 : cb; }
    shade(L, wx, wy, wz, nx, ny, nz, vx, vy, vz, M);
    let r = tmp3[0], g = tmp3[1], b = tmp3[2];
    const o = i * 3;
    if (textured) { vcol[o] = r; vcol[o + 1] = g; vcol[o + 2] = b; return; }
    const f = vfog[i];
    if (fog && f > 0) { r += (fog.color.r - r) * f; g += (fog.color.g - g) * f; b += (fog.color.b - b) * f; }
    if (tm) { aces(r, g, b, expo, tmp3, 0); r = tmp3[0]; g = tmp3[1]; b = tmp3[2]; }
    vcol[o] = enc(r) / 255; vcol[o + 1] = enc(g) / 255; vcol[o + 2] = enc(b) / 255;
  }

  function inGroup(groups, idx, mats, mat) {
    for (const g of groups) if (idx >= g.start && idx < g.start + g.count) return mats[g.materialIndex] === mat;
    return false;
  }

  /**
   * Render `scene` from `camera`. Returns the RGBA8 sRGB buffer (row 0 = top).
   * @returns {Uint8ClampedArray}
   */
  function render(scene, camera) {
    const t0 = performance.now();
    stats.meshes = stats.vertices = stats.triangles = 0;
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera.parent === null && camera.matrixWorldAutoUpdate !== false) camera.updateMatrixWorld();
    const vp = mul4(camera.projectionMatrix.elements, camera.matrixWorldInverse.elements);
    const ce = camera.matrixWorld.elements, cam = [ce[12], ce[13], ce[14]];
    // background
    const bg = scene.background && scene.background.isColor ? scene.background : null;
    let bgPx = 0xff000000;
    if (bg) {
      let r = bg.r, g = bg.g, b = bg.b;
      // three applies tone mapping to a colour background only via the output pass; render targets skip it
      bgPx = 0xff000000 | (enc(b) << 16) | (enc(g) << 8) | enc(r);
    }
    color32.fill(bgPx); depth.fill(Infinity);
    const fog = scene.fog || null;
    curFogColor = fog ? fog.color : null;
    const L = gatherLights(scene);
    const frustum = makeFrustum(vp);
    const opaque = [], transparent = [];
    scene.traverseVisible((o) => {
      if (!o.isMesh) return;
      if (o.layers && camera.layers && !o.layers.test(camera.layers)) return;
      if (o.frustumCulled && !o.isInstancedMesh && !o.isSkinnedMesh && !sphereVisible(o, frustum)) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mats) {
        if (!m || m.visible === false) continue;
        const item = { o, m, z: 0 };
        if (m.transparent) {
          const e = o.matrixWorld.elements; item.z = -(vp[2] * e[12] + vp[6] * e[13] + vp[10] * e[14] + vp[14]);
          transparent.push(item);
        } else opaque.push(item);
      }
    });
    transparent.sort((a, b) => a.z - b.z);
    for (const pass of [opaque, transparent]) {
      for (const { o, m } of pass) {
        const M = matParams(m); stats.meshes++;
        const blend = M.transparent && M.opacity < 1 || (M.transparent && M.vertexColors);
        if (o.isInstancedMesh) {
          const im = o.instanceMatrix.array, ic = o.instanceColor ? o.instanceColor.array : null;
          const mm = new Float32Array(16), cc = new Float32Array(3);
          for (let k = 0; k < o.count; k++) {
            for (let j = 0; j < 16; j++) mm[j] = im[k * 16 + j];
            if (ic) { cc[0] = ic[k * 3]; cc[1] = ic[k * 3 + 1]; cc[2] = ic[k * 3 + 2]; }
            drawMesh(o, M, m, L, vp, cam, fog, blend, mm, ic ? cc : null);
          }
        } else drawMesh(o, M, m, L, vp, cam, fog, blend, null, null);
      }
    }
    stats.ms = performance.now() - t0;
    return color;
  }

  return { render, color, depth, width: W, height: H, stats, state };
}

function mul4(a, b) {
  const o = new Float64Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
}
function normalMat(m) { // inverse-transpose of the upper 3x3, column-major
  const a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C || 1, k = 1 / det;
  return [A * k, B * k, C * k, -(b * i - c * h) * k, (a * i - c * g) * k, -(a * h - b * g) * k, (b * f - c * e) * k, -(a * f - c * d) * k, (a * e - b * d) * k];
}
function makeFrustum(m) {
  const p = [];
  const row = (r) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
  const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
  for (const [s, r] of [[1, r0], [-1, r0], [1, r1], [-1, r1], [1, r2], [-1, r2]]) {
    const q = [r3[0] + s * r[0], r3[1] + s * r[1], r3[2] + s * r[2], r3[3] + s * r[3]]; const l = Math.hypot(q[0], q[1], q[2]) || 1;
    p.push(q.map((v) => v / l));
  }
  return p;
}
function sphereVisible(o, planes) {
  const g = o.geometry; if (!g) return true;
  if (!g.boundingSphere) g.computeBoundingSphere();
  const s = g.boundingSphere, e = o.matrixWorld.elements;
  const cx = e[0] * s.center.x + e[4] * s.center.y + e[8] * s.center.z + e[12];
  const cy = e[1] * s.center.x + e[5] * s.center.y + e[9] * s.center.z + e[13];
  const cz = e[2] * s.center.x + e[6] * s.center.y + e[10] * s.center.z + e[14];
  const sc = Math.max(Math.hypot(e[0], e[1], e[2]), Math.hypot(e[4], e[5], e[6]), Math.hypot(e[8], e[9], e[10]));
  const r = s.radius * sc;
  for (const p of planes) if (p[0] * cx + p[1] * cy + p[2] * cz + p[3] < -r) return false;
  return true;
}
