// softwasm: same API as softrender.mjs, with vertex + raster loops in a 14 KB no_std Rust/WASM-SIMD core.
// Geometry is uploaded once per attribute version and reused across frames. Textures are not sampled
// on this path (base colour only); use softrender.mjs for textured scenes.
const WASM_URL = new URL('./softraster.wasm', import.meta.url);
let modPromise = null;
/** Compile once per process (Node/Bun/Deno read the file; browsers fetch it). Instances are cheap. */
export function loadModule() {
  return (modPromise ??= (async () => {
    if (WASM_URL.protocol === 'file:') { const fs = await import('node:fs'); return WebAssembly.compile(fs.readFileSync(WASM_URL)); }
    return WebAssembly.compileStreaming(fetch(WASM_URL));
  })());
}

const F = { UNLIT: 1, SPEC: 2, FLAT: 4, VCOL: 8, BLEND: 16, DTEST: 32, DWRITE: 64, FOG: 128, DOUBLE: 256 };

export async function createWasmRenderer(opts) {
  const W = opts.width | 0, H = opts.height | 0;
  const inst = await WebAssembly.instantiate(await loadModule(), {});
  const ex = inst.exports, mem = ex.memory;
  let top = mem.buffer.byteLength; // module statics + stack live below the initial size
  function alloc(bytes) {
    const p = top; top = (top + bytes + 15) & ~15;
    const need = top - mem.buffer.byteLength;
    if (need > 0) mem.grow(Math.ceil(need / 65536));
    return p;
  }
  const f32 = (p, n) => new Float32Array(mem.buffer, p, n);
  const state = { toneMapping: opts.toneMapping ?? 'aces', exposure: opts.exposure ?? 1 };
  const N = W * H;
  const colorPtr = alloc((N + 4) * 4), depthPtr = alloc((N + 4) * 4);
  ex.setup(W, H, colorPtr, depthPtr);
  const vpPtr = alloc(64), camPtr = alloc(16), fogPtr = alloc(32), matPtr = alloc(64), modelPtr = alloc(64);
  const lightsPtr = alloc(4096 * 4);
  let scratchPtr = 0, scratchCap = 0;
  const cache = new WeakMap(); // BufferAttribute -> { ptr, version, kind }
  const stats = { meshes: 0, vertices: 0, triangles: 0, ms: 0 };

  function upload(attr, comps) {
    if (!attr) return 0;
    let c = cache.get(attr);
    if (c && c.version === attr.version) return c.ptr;
    const n = attr.count;
    if (!c || c.n < n) c = { ptr: alloc(n * comps * 4), n };
    const out = f32(c.ptr, n * comps);
    if (!attr.isInterleavedBufferAttribute && !attr.normalized && attr.array instanceof Float32Array && attr.itemSize === comps) out.set(attr.array.subarray(0, n * comps));
    else for (let i = 0; i < n; i++) for (let k = 0; k < comps; k++) out[i * comps + k] = k === 0 ? attr.getX(i) : k === 1 ? attr.getY(i) : k === 2 ? attr.getZ(i) : attr.getW(i);
    c.version = attr.version; cache.set(attr, c);
    return c.ptr;
  }
  function uploadIndex(index) {
    if (!index) return [0, 0];
    let c = cache.get(index);
    if (c && c.version === index.version) return [c.ptr, c.is32];
    const a = index.array, is32 = a instanceof Uint32Array ? 1 : 0;
    if (!c || c.bytes < a.byteLength) c = { ptr: alloc(a.byteLength), bytes: a.byteLength };
    new Uint8Array(mem.buffer, c.ptr, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    c.version = index.version; c.is32 = is32; cache.set(index, c);
    return [c.ptr, is32];
  }
  function writeLights(scene) {
    const amb = [0, 0, 0], hemi = [], dir = [], point = [], spot = [];
    scene.traverseVisible((o) => {
      if (!o.isLight) return;
      const c = o.color, I = o.intensity, e = o.matrixWorld.elements;
      if (o.isAmbientLight) { amb[0] += c.r * I; amb[1] += c.g * I; amb[2] += c.b * I; return; }
      const unit = (x, y, z) => { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; };
      if (o.isHemisphereLight) hemi.push(...unit(e[12], e[13], e[14]), c.r * I, c.g * I, c.b * I, o.groundColor.r * I, o.groundColor.g * I, o.groundColor.b * I);
      else if (o.isDirectionalLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; dir.push(...unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), c.r * I, c.g * I, c.b * I); }
      else if (o.isSpotLight) { o.target.updateMatrixWorld(); const t = o.target.matrixWorld.elements; spot.push(e[12], e[13], e[14], c.r * I, c.g * I, c.b * I, o.distance, o.decay, ...unit(e[12] - t[12], e[13] - t[13], e[14] - t[14]), Math.cos(o.angle), Math.cos(o.angle * (1 - o.penumbra))); }
      else if (o.isPointLight) point.push(e[12], e[13], e[14], c.r * I, c.g * I, c.b * I, o.distance, o.decay);
    });
    const arr = [...amb, hemi.length / 9, dir.length / 6, point.length / 8, spot.length / 13, ...hemi, ...dir, ...point, ...spot];
    f32(lightsPtr, arr.length).set(arr);
  }
  function writeMat(m, cull, instanceColor) {
    const c = m.color ?? { r: 1, g: 1, b: 1 }, metal = m.metalness ?? 0;
    const rough = Math.max(m.roughness ?? (m.shininess !== undefined ? Math.sqrt(2 / (m.shininess + 2)) : 1), 0.0525);
    const unlit = !!(m.isMeshBasicMaterial || m.isMeshBasicNodeMaterial);
    const lambert = !!(m.isMeshLambertMaterial || m.isMeshLambertNodeMaterial);
    let cr = c.r, cg = c.g, cb = c.b;
    if (instanceColor) { cr *= instanceColor[0]; cg *= instanceColor[1]; cb *= instanceColor[2]; }
    const f0 = m.isMeshPhongMaterial ? [m.specular.r, m.specular.g, m.specular.b] : [0.04 + (c.r - 0.04) * metal, 0.04 + (c.g - 0.04) * metal, 0.04 + (c.b - 0.04) * metal];
    const em = m.emissive, ei = m.emissiveIntensity ?? 1;
    const blend = m.transparent && (m.opacity < 1 || m.vertexColors);
    const flags = (unlit ? F.UNLIT : 0) | (!unlit && !lambert ? F.SPEC : 0) | (m.flatShading ? F.FLAT : 0) | (m.vertexColors ? F.VCOL : 0) |
      (blend ? F.BLEND : 0) | (m.depthTest !== false ? F.DTEST : 0) | (m.depthWrite !== false ? F.DWRITE : 0) | (m.fog !== false ? F.FOG : 0) | (m.side === 2 ? F.DOUBLE : 0);
    f32(matPtr, 14).set([cr, cg, cb, 1 - metal, rough ** 4, f0[0], f0[1], f0[2], em ? em.r * ei : 0, em ? em.g * ei : 0, em ? em.b * ei : 0, m.opacity ?? 1, flags, cull]);
  }

  function drawOne(o, m, modelEls, instanceColor) {
    const geo = o.geometry, pos = geo.attributes.position; if (!pos) return;
    const n = pos.count;
    if (n > scratchCap) { scratchCap = Math.max(n, scratchCap * 2); scratchPtr = alloc(scratchCap * 16 * 4); }
    let posPtr;
    if (o.isSkinnedMesh || (geo.morphAttributes.position && o.morphTargetInfluences?.some((x) => x))) {
      // CPU skin/morph via three, into a per-mesh buffer
      let c = cache.get(o); if (!c || c.n < n) { c = { ptr: alloc(n * 12), n }; cache.set(o, c); }
      const out = f32(c.ptr, n * 3), v = new o.position.constructor();
      for (let i = 0; i < n; i++) { o.getVertexPosition(i, v); out[i * 3] = v.x; out[i * 3 + 1] = v.y; out[i * 3 + 2] = v.z; }
      posPtr = c.ptr;
    } else posPtr = upload(pos, 3);
    const nrmPtr = m.flatShading ? 0 : upload(geo.attributes.normal, 3);
    const colAttr = m.vertexColors ? geo.attributes.color : null;
    const colPtr = colAttr ? upload(colAttr, colAttr.itemSize) : 0;
    const [idxPtr, is32] = uploadIndex(geo.index);
    f32(modelPtr, 16).set(modelEls);
    writeMat(m, m.side === 2 ? 2 : m.side === 1 ? 1 : 0, instanceColor);
    const triCount = geo.index ? (geo.index.count / 3) | 0 : (n / 3) | 0;
    let ranges = [[0, triCount]];
    if (Array.isArray(o.material) && geo.groups.length) ranges = geo.groups.filter((g) => o.material[g.materialIndex] === m).map((g) => [(g.start / 3) | 0, Math.min(triCount, ((g.start + g.count) / 3) | 0)]);
    const dr = geo.drawRange;
    for (let [a, b] of ranges) {
      a = Math.max(a, (dr.start / 3) | 0); if (dr.count !== Infinity) b = Math.min(b, ((dr.start + dr.count) / 3) | 0);
      if (b > a) stats.triangles += ex.draw(posPtr, nrmPtr, colPtr, colAttr ? colAttr.itemSize : 0, idxPtr, is32, n, a, b, modelPtr, matPtr, scratchPtr);
    }
    stats.vertices += n;
  }

  const enc = (v) => Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * Math.max(v, 0) ** (1 / 2.4) - 0.055));
  const tmpM = new Float32Array(16);
  function render(scene, camera) {
    const t0 = performance.now();
    stats.meshes = stats.vertices = stats.triangles = 0;
    scene.updateMatrixWorld();
    if (camera.parent === null) camera.updateMatrixWorld();
    const p = camera.projectionMatrix.elements, v = camera.matrixWorldInverse.elements, vp = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) vp[c * 4 + r] = p[r] * v[c * 4] + p[4 + r] * v[c * 4 + 1] + p[8 + r] * v[c * 4 + 2] + p[12 + r] * v[c * 4 + 3];
    f32(vpPtr, 16).set(vp);
    const ce = camera.matrixWorld.elements; f32(camPtr, 3).set([ce[12], ce[13], ce[14]]);
    const fog = scene.fog;
    f32(fogPtr, 6).set(fog ? [fog.isFogExp2 ? 2 : 1, fog.isFogExp2 ? fog.density : fog.near, fog.far ?? 0, fog.color.r, fog.color.g, fog.color.b] : [0, 0, 0, 0, 0, 0]);
    writeLights(scene);
    ex.set_view(vpPtr, camPtr, lightsPtr, fogPtr, state.toneMapping === 'aces' ? 1 : 0, state.exposure);
    const bg = scene.background?.isColor ? scene.background : null;
    ex.clear(bg ? (0xff000000 | (enc(bg.b) << 16) | (enc(bg.g) << 8) | enc(bg.r)) >>> 0 : 0xff000000);
    const opaque = [], transparent = [];
    scene.traverseVisible((o) => {
      if (!o.isMesh || (o.layers && !o.layers.test(camera.layers))) return;
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        if (!m || m.visible === false) continue;
        if (m.transparent) { const e = o.matrixWorld.elements; transparent.push({ o, m, z: -(vp[2] * e[12] + vp[6] * e[13] + vp[10] * e[14] + vp[14]) }); }
        else opaque.push({ o, m });
      }
    });
    transparent.sort((a, b) => a.z - b.z);
    for (const { o, m } of [...opaque, ...transparent]) {
      stats.meshes++;
      if (o.isInstancedMesh) {
        const im = o.instanceMatrix.array, ic = o.instanceColor?.array, w = o.matrixWorld.elements;
        for (let k = 0; k < o.count; k++) {
          for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) tmpM[c * 4 + r] = w[r] * im[k * 16 + c * 4] + w[4 + r] * im[k * 16 + c * 4 + 1] + w[8 + r] * im[k * 16 + c * 4 + 2] + w[12 + r] * im[k * 16 + c * 4 + 3];
          drawOne(o, m, tmpM, ic ? [ic[k * 3], ic[k * 3 + 1], ic[k * 3 + 2]] : null);
        }
      } else drawOne(o, m, o.matrixWorld.elements, null);
    }
    stats.ms = performance.now() - t0;
    return new Uint8ClampedArray(mem.buffer, colorPtr, N * 4);
  }
  return { render, width: W, height: H, stats, state, get color() { return new Uint8ClampedArray(mem.buffer, colorPtr, N * 4); } };
}
