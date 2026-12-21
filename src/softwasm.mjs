// softwasm: same API as softrender.mjs, with vertex + raster loops in a small no_std Rust/WASM-SIMD core.
// Geometry is uploaded once per attribute version and reused across frames; skinned/morphed meshes are
// deformed in JS (positions and normals) and re-uploaded each frame. Textures are not sampled on this path
// (base colour only); use softrender.mjs for textured scenes.
import { attrView, deformMesh, forEachDraw, isDeformed, makeFrustum, sphereVisible } from './softrender.mjs';

const WASM_URL = new URL('./softraster.wasm', import.meta.url);
let modPromise = null;
/** Compile once per process (Node/Bun/Deno read the file; browsers fetch it). Instances are cheap. */
export function loadModule() {
  return (modPromise ??= (async () => {
    if (WASM_URL.protocol === 'file:') { const fs = await import('node:fs'); return WebAssembly.compile(fs.readFileSync(WASM_URL)); }
    return WebAssembly.compileStreaming(fetch(WASM_URL));
  })());
}

const F = { UNLIT: 1, SPEC: 2, FLAT: 4, VCOL: 8, BLEND: 16, DTEST: 32, DWRITE: 64, FOG: 128, DLE: 256 };
const VS = 8, AS = 8; // per-vertex scratch (screen position, colour) and aux (outcode, pass stamps, back colour) words, see lib.rs
const SLACK = 4 << 20; // compact the heap once garbage exceeds the live set by this much

export async function createWasmRenderer(opts) {
  const W = opts.width | 0, H = opts.height | 0;
  const inst = await WebAssembly.instantiate(await loadModule(), {});
  const ex = inst.exports, mem = ex.memory;
  // Bump allocator above the module's statics. Everything from `dynBase` up is a cache: when it holds more
  // than about twice what the last frame used, the next frame resets it and re-uploads on demand.
  let top = mem.buffer.byteLength;
  function alloc(bytes) {
    const p = top; top = (top + bytes + 15) & ~15;
    const need = top - mem.buffer.byteLength;
    // grow by at least half the current size: each grow may move the whole heap
    if (need > 0) mem.grow(Math.max(Math.ceil(need / 65536), mem.buffer.byteLength >>> 17));
    return p;
  }
  // one Float32Array/Uint32Array view over the whole heap, rebuilt only when memory grows
  let heapF = new Float32Array(mem.buffer), heapU = new Uint32Array(mem.buffer);
  const F32 = () => { if (heapF.buffer !== mem.buffer) { heapF = new Float32Array(mem.buffer); heapU = new Uint32Array(mem.buffer); } return heapF; };
  const f32 = (p, n) => F32().subarray(p >> 2, (p >> 2) + n);
  const state = { toneMapping: opts.toneMapping ?? 'aces', exposure: opts.exposure ?? 1 };
  const N = W * H;
  const colorPtr = alloc((N + 4) * 4), depthPtr = alloc((N + 4) * 4);
  ex.setup(W, H, colorPtr, depthPtr);
  const vpPtr = alloc(64), camPtr = alloc(16), fogPtr = alloc(32), matPtr = alloc(64), modelPtr = alloc(64);
  const dynBase = top;
  let lightsPtr = 0, lightsCap = 0, scratchPtr = 0, scratchCap = 0, pass = 0;
  let cache = new WeakMap(); // BufferAttribute | Mesh (deformed) -> entry
  let frameNo = 0, live = 0;
  const stats = { meshes: 0, draws: 0, vertices: 0, triangles: 0, ms: 0, heapBytes: 0, compactions: 0 };
  const touch = (c) => { if (c.frame !== frameNo) { c.frame = frameNo; live += c.bytes; } };

  const versionOf = (attr) => (attr.isInterleavedBufferAttribute ? attr.data.version : attr.version);
  /** Upload an attribute as tightly packed f32 × comps (cached per attribute version). */
  function upload(attr, comps) {
    if (!attr) return 0;
    let c = cache.get(attr);
    const ver = versionOf(attr), n = attr.count;
    if (c && c.version === ver && c.n === n) { touch(c); return c.ptr; }
    if (!c || c.n < n) { c = { ptr: alloc(n * comps * 4), n, bytes: n * comps * 4, frame: -1, version: -1 }; cache.set(attr, c); }
    c.n = n;
    const out = f32(c.ptr, n * comps);
    if (!attr.isInterleavedBufferAttribute && !attr.normalized && attr.array instanceof Float32Array && attr.itemSize === comps) out.set(attr.array.subarray(0, n * comps));
    else {
      const V = attrView(attr), a = V.arr, s = V.stride, o = V.off, k = V.scale, m = Math.min(comps, V.size);
      for (let i = 0; i < n; i++) for (let j = 0; j < comps; j++) out[i * comps + j] = j < m ? a[i * s + o + j] * k : j === 3 ? 1 : 0;
    }
    c.version = ver; touch(c);
    return c.ptr;
  }
  function uploadIndex(index) {
    if (!index) return [0, 0];
    let c = cache.get(index);
    const a = index.array;
    if (c && c.version === index.version && c.len === a.byteLength) { touch(c); return [c.ptr, c.is32]; }
    if (!c || c.bytes < a.byteLength) { c = { ptr: alloc(a.byteLength), bytes: a.byteLength, frame: -1 }; cache.set(index, c); }
    new Uint8Array(mem.buffer, c.ptr, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    c.version = index.version; c.is32 = a instanceof Uint32Array ? 1 : 0; c.len = a.byteLength; touch(c);
    return [c.ptr, c.is32];
  }
  /** Skinned/morphed mesh: deform in JS once per frame, upload positions (+ normals) into a per-mesh buffer. */
  function uploadDeformed(o) {
    const n = o.geometry.attributes.position.count;
    let c = cache.get(o);
    if (c && c.frame === frameNo && c.n === n) return c;
    const d = deformMesh(o);
    if (!c || c.n !== n || c.hasN !== !!d.nrm) { c = { pPtr: alloc(n * 12), nPtr: d.nrm ? alloc(n * 12) : 0, n, hasN: !!d.nrm, bytes: n * (d.nrm ? 24 : 12), frame: -1 }; cache.set(o, c); }
    f32(c.pPtr, n * 3).set(d.pos); if (d.nrm) f32(c.nPtr, n * 3).set(d.nrm);
    touch(c);
    return c;
  }

  // light block: [ambient rgb, #hemi, #dir, #point, #spot, hemi × 9, dir × 6, point × 8, spot × 13, point SoA: x4 y4 z4
  // cutoff²4 per group of 4]. The point/spot part is rewritten per draw with the lights whose cutoff distance
  // reaches the draw's bounding sphere.
  let lBase = 0, points = [], spots = [], lastSel = '';
  const sel = new Int32Array(1024);
  function writeLights(scene) {
    const amb = [0, 0, 0], hemi = [], dir = [];
    points = []; spots = [];
    const unit = (x, y, z) => { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; };
    scene.traverseVisible((o) => {
      if (!o.isLight) return;
      const c = o.color, I = o.intensity, e = o.matrixWorld.elements;
      if (o.isAmbientLight) { amb[0] += c.r * I; amb[1] += c.g * I; amb[2] += c.b * I; return; }
      if (o.isHemisphereLight) hemi.push(...unit(e[12], e[13], e[14]), c.r * I, c.g * I, c.b * I, o.groundColor.r * I, o.groundColor.g * I, o.groundColor.b * I);
      else if (o.isDirectionalLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; dir.push(...unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), c.r * I, c.g * I, c.b * I); }
      else if (o.isSpotLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; spots.push({ p: [e[12], e[13], e[14]], dist: o.distance, rec: [e[12], e[13], e[14], c.r * I, c.g * I, c.b * I, o.distance, o.decay, ...unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), Math.cos(o.angle), Math.cos(o.angle * (1 - o.penumbra))] }); }
      else if (o.isPointLight) points.push({ p: [e[12], e[13], e[14]], dist: o.distance, rec: [e[12], e[13], e[14], c.r * I, c.g * I, c.b * I, o.distance, o.decay] });
    });
    lBase = 7 + hemi.length + dir.length;
    const len = lBase + points.length * 8 + spots.length * 13 + ((points.length + 3) >> 2) * 16;
    if (len > lightsCap) { lightsCap = Math.max(len, 1024); lightsPtr = alloc(lightsCap * 4); }
    live += lightsCap * 4;
    const out = f32(lightsPtr, lBase);
    out.set(amb); out[3] = hemi.length / 9; out[4] = dir.length / 6; out[5] = 0; out[6] = 0;
    out.set(hemi, 7); out.set(dir, 7 + hemi.length);
    lastSel = null;
  }
  const reaches = (L, sp) => { if (!sp || !(L.dist > 0)) return true; const dx = L.p[0] - sp[0], dy = L.p[1] - sp[1], dz = L.p[2] - sp[2], R = L.dist + sp[3]; return dx * dx + dy * dy + dz * dz < R * R; };
  /** Point/spot lights that can reach sphere `sp`, written into the light block when the selection changes. */
  function selectLights(sp) {
    if (!points.length && !spots.length) return;
    let k = 0, key = 0;
    for (let i = 0; i < points.length; i++) if (reaches(points[i], sp)) { sel[k++] = i; key = (key * 31 + i + 1) | 0; }
    const np = k;
    for (let i = 0; i < spots.length; i++) if (reaches(spots[i], sp)) { sel[k++] = i; key = (key * 31 + i + 7919) | 0; }
    const tag = `${np},${k},${key}`;
    if (tag === lastSel) return;
    lastSel = tag;
    const H = F32(), b = lightsPtr >> 2;
    H[b + 5] = np; H[b + 6] = k - np;
    let o = b + lBase;
    for (let j = 0; j < np; j++) { H.set(points[sel[j]].rec, o); o += 8; }
    for (let j = np; j < k; j++) { H.set(spots[sel[j]].rec, o); o += 13; }
    for (let g = 0; g < np; g += 4) { // SoA range test data; padding lanes never pass (cutoff² = -1)
      for (let l = 0; l < 4; l++) {
        const P = g + l < np ? points[sel[g + l]] : null;
        H[o + l] = P ? P.p[0] : 0; H[o + 4 + l] = P ? P.p[1] : 0; H[o + 8 + l] = P ? P.p[2] : 0;
        H[o + 12 + l] = !P ? -1 : P.dist > 0 ? P.dist * P.dist : Infinity;
      }
      o += 16;
    }
  }
  function writeMat(m, flat, instanceColor) {
    const c = m.color ?? { r: 1, g: 1, b: 1 }, metal = m.metalness ?? 0;
    const rough = Math.max(m.roughness ?? (m.shininess !== undefined ? Math.sqrt(2 / (m.shininess + 2)) : 1), 0.0525);
    const unlit = !!(m.isMeshBasicMaterial || m.isMeshBasicNodeMaterial);
    const lambert = !!(m.isMeshLambertMaterial || m.isMeshLambertNodeMaterial);
    let cr = c.r, cg = c.g, cb = c.b;
    if (instanceColor) { cr *= instanceColor[0]; cg *= instanceColor[1]; cb *= instanceColor[2]; }
    const phong = !!m.isMeshPhongMaterial;
    const em = m.emissive, ei = m.emissiveIntensity ?? 1;
    const blend = m.transparent && ((m.opacity ?? 1) < 1 || m.vertexColors);
    const flags = (unlit ? F.UNLIT : 0) | (!unlit && !lambert ? F.SPEC : 0) | (flat ? F.FLAT : 0) | (m.vertexColors ? F.VCOL : 0) |
      (blend ? F.BLEND : 0) | (m.depthTest !== false && m.depthFunc !== 1 ? F.DTEST : 0) | ((m.depthFunc ?? 3) === 3 ? F.DLE : 0) | (m.depthWrite !== false ? F.DWRITE : 0) | (m.fog !== false ? F.FOG : 0);
    const H = F32(), o = matPtr >> 2;
    H[o] = cr; H[o + 1] = cg; H[o + 2] = cb; H[o + 3] = 1 - metal; H[o + 4] = rough ** 4;
    H[o + 5] = phong ? m.specular.r : 0.04 + (c.r - 0.04) * metal; H[o + 6] = phong ? m.specular.g : 0.04 + (c.g - 0.04) * metal; H[o + 7] = phong ? m.specular.b : 0.04 + (c.b - 0.04) * metal;
    H[o + 8] = em ? em.r * ei : 0; H[o + 9] = em ? em.g * ei : 0; H[o + 10] = em ? em.b * ei : 0; H[o + 11] = m.opacity ?? 1; H[o + 12] = flags; H[o + 13] = m.side ?? 0;
    H[o + 14] = m.polygonOffset ? m.polygonOffsetFactor ?? 0 : 0; H[o + 15] = m.polygonOffset ? m.polygonOffsetUnits ?? 0 : 0;
  }

  let xfObj = null;
  function drawItem(o, m, frustum) {
    const geo = o.geometry, pos = geo.attributes.position; if (!pos) return;
    const n = pos.count;
    stats.meshes++;
    if (n > scratchCap) {
      // exact size (rounded): every frame draws the same meshes, so doubling would mostly waste memory
      scratchCap = (n + 4095) & ~4095; scratchPtr = alloc(scratchCap * (VS + AS) * 4);
      F32().fill(0, (scratchPtr >> 2) + scratchCap * VS, (scratchPtr >> 2) + scratchCap * (VS + AS)); // pass stamps
    }
    const auxPtr = scratchPtr + scratchCap * VS * 4;
    let posPtr, nrmPtr;
    const flat = !!m.flatShading || !geo.attributes.normal;
    if (isDeformed(o)) { const c = uploadDeformed(o); posPtr = c.pPtr; nrmPtr = flat ? 0 : c.nPtr; }
    else { posPtr = upload(pos, 3); nrmPtr = flat ? 0 : upload(geo.attributes.normal, 3); }
    const colAttr = m.vertexColors ? geo.attributes.color : null;
    const colSize = colAttr ? (colAttr.itemSize === 4 ? 4 : 3) : 0, colPtr = colAttr ? upload(colAttr, colSize) : 0;
    const [idxPtr, is32] = uploadIndex(geo.index);
    let matColored = true;
    forEachDraw(o, m, frustum, (key, w, ic, v0, v1, ranges, sp) => {
      if (key === null || xfObj !== key) {
        F32().set(w, modelPtr >> 2);
        ex.transform(posPtr, v0, v1, modelPtr, scratchPtr, auxPtr); stats.vertices += v1 - v0;
        xfObj = key;
      }
      stats.draws++;
      if (ic || matColored) { writeMat(m, flat, ic); matColored = !!ic; }
      selectLights(sp);
      pass = (pass + 1) >>> 0 || 1;
      for (let r = 0; r < ranges.length; r += 2) stats.triangles += ex.raster_tris(idxPtr, is32, ranges[r], ranges[r + 1], posPtr, nrmPtr, colPtr, colSize, matPtr, scratchPtr, auxPtr, pass);
    });
  }

  const enc = (v) => Math.round(255 * (v <= 0.0031308 ? Math.max(v, 0) * 12.92 : 1.055 * Math.min(v, 1) ** (1 / 2.4) - 0.055));
  function render(scene, camera) {
    const t0 = performance.now();
    stats.meshes = stats.draws = stats.vertices = stats.triangles = 0;
    frameNo++; xfObj = null;
    if (top - dynBase > 2 * live + SLACK) { // compact: drop every cached upload, re-upload what this frame draws
      top = dynBase; cache = new WeakMap(); lightsCap = 0; scratchCap = 0; stats.compactions++;
    }
    live = 0;
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera.parent === null && camera.matrixWorldAutoUpdate !== false) camera.updateMatrixWorld();
    const zMin = camera.coordinateSystem === 2001 ? 0 : -1; // WebGPU projections map depth to [0, 1]
    const p = camera.projectionMatrix.elements, v = camera.matrixWorldInverse.elements, vp = new Float64Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) vp[c * 4 + r] = p[r] * v[c * 4] + p[4 + r] * v[c * 4 + 1] + p[8 + r] * v[c * 4 + 2] + p[12 + r] * v[c * 4 + 3];
    f32(vpPtr, 16).set(vp);
    const ce = camera.matrixWorld.elements; f32(camPtr, 3).set([ce[12], ce[13], ce[14]]);
    const fog = scene.fog;
    f32(fogPtr, 6).set(fog ? [fog.isFogExp2 ? 2 : 1, fog.isFogExp2 ? fog.density : fog.near, fog.far ?? 0, fog.color.r, fog.color.g, fog.color.b] : [0, 0, 0, 0, 0, 0]);
    writeLights(scene);
    ex.set_view(vpPtr, camPtr, lightsPtr, fogPtr, state.toneMapping === 'aces' ? 1 : 0, state.exposure, zMin);
    const bg = scene.background?.isColor ? scene.background : null;
    ex.clear(bg ? (0xff000000 | (enc(bg.b) << 16) | (enc(bg.g) << 8) | enc(bg.r)) >>> 0 : 0xff000000);
    const frustum = makeFrustum(vp, zMin);
    const opaque = [], transparent = [];
    scene.traverseVisible((o) => {
      if (!o.isMesh || (o.layers && camera.layers && !o.layers.test(camera.layers))) return;
      if (o.frustumCulled && !o.isInstancedMesh && !o.isBatchedMesh && !o.isSkinnedMesh && !sphereVisible(o.geometry, o.matrixWorld.elements, frustum)) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (let i = 0; i < mats.length; i++) {
        const m = mats[i];
        if (!m || m.visible === false || mats.indexOf(m) !== i) continue;
        if (m.transparent) { const e = o.matrixWorld.elements; transparent.push({ o, m, z: -(vp[2] * e[12] + vp[6] * e[13] + vp[10] * e[14] + vp[14]) }); }
        else opaque.push({ o, m });
      }
    });
    transparent.sort((a, b) => a.z - b.z);
    for (let i = 0; i < opaque.length; i++) drawItem(opaque[i].o, opaque[i].m, frustum);
    for (let i = 0; i < transparent.length; i++) drawItem(transparent[i].o, transparent[i].m, frustum);
    live += scratchCap * (VS + AS) * 4;
    stats.heapBytes = top; stats.liveBytes = live;
    stats.ms = performance.now() - t0;
    return new Uint8ClampedArray(mem.buffer, colorPtr, N * 4);
  }
  return { render, width: W, height: H, stats, state, get color() { return new Uint8ClampedArray(mem.buffer, colorPtr, N * 4); } };
}
