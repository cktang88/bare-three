// One render job: import a scene module, render its frames (and/or orbit views), write a PNG sheet.
// Shared by the one-shot CLI (shot.mjs), the daemon workers (worker.mjs) and the dawn child process (child.mjs).
//
// Scene module contract (same as tools/lightrender): default export async (THREE, TSL) => ({ scene, camera, frames?, options? })
// where frames = [{ t, before?(t) }] and options holds default job options (e.g. { shadows: true }). Job options:
//   w, h        output size per tile (default 512x384)
//   ss          supersampling factor 1-4 for antialiasing (default 1; 2 = 4 samples/pixel, averaged in linear light)
//   tm          tone mapping: 'none' (default, matches three render targets), 'aces'; hq also 'agx', 'neutral', 'reinhard'
//   exposure    tone-mapping exposure (default 1)
//   backend     'auto' (default): 'dawn' when the scene uses TSL nodes (material colorNode, positionNode, ...,
//               scene.backgroundNode/environmentNode/fogNode) and the optional `webgpu` package is installed, else 'hq'.
//               'hq'   deferred per-pixel PBR, IBL, shadows, textures, transmission, lines/points (CPU, JS)
//               'wasm' fastest preview: Gouraud, untextured, Rust/WASM SIMD
//               'js'   Gouraud with textures (JS)
//               'dawn' three's real WebGPURenderer on Dawn + lavapipe/SwiftShader: exact, TSL, heavy
//   orbit       N > 0: render N views around the scene's bounding box for every frame
//   elev        orbit elevation in degrees (default 30)
//   cols        tiles per row in the output sheet (default: one row up to 4 tiles, else a square grid)
//   shadows     shadow maps on/off (default on)        points  'webgpu' (1 px) | 'webgl' (PointsMaterial.size)
//   keepAspect  keep the camera's aspect instead of fitting it to the tile
//   maxtex      largest texture side when decoding lazily loaded images (default: half the output size rounded up to a power of two, 256-2048)
// Limits: at most BARE_THREE_MAX_MPX (default 64) million rendered pixels per job (tiles x w x h x ss^2).
import { createSoftRenderer } from './softrender.mjs';
import { createWasmRenderer } from './softwasm.mjs';
import { createHQRenderer } from './hq.mjs';
import { createDawnRenderer, usesTSL, widenHalfFloats } from './dawn.mjs';
import { encodePNG } from './png.mjs';
import { prepareImages, clearPending, installNodeImages } from './node-images.mjs';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

/** Is the optional `webgpu` package installed? Resolve only: importing it would load Dawn's native addon. */
function hasDawn() { try { import.meta.resolve('webgpu'); return true; } catch { return false; } }

/** Option values arrive as strings from the CLI and curl: '0', 'false', 'no', 'off' are false. */
const bool = (v, dflt) => (v === undefined || v === null || v === '' ? dflt : !(v === false || v === 0 || /^(0|false|no|off)$/i.test(String(v))));

const TONE = { hq: ['none', 'aces', 'agx', 'neutral', 'reinhard'], js: ['none', 'aces'], wasm: ['none', 'aces'], dawn: ['none', 'aces'] };

// sRGB <-> linear for averaging supersamples in linear light
const DEC = new Float32Array(256);
for (let i = 0; i < 256; i++) { const v = i / 255; DEC[i] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }
const ENC = new Uint8Array(4097);
for (let i = 0; i <= 4096; i++) { const v = i / 4096; ENC[i] = Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)); }

/** Camera views around the visible meshes' bounding box. Flat meshes (ground planes) are ignored for the
 * fit unless everything is flat, so the subject fills the frame. Set userData.orbitIgnore to skip others. */
function orbitViews(THREE, scene, camera, n, elevDeg, aspect) {
  scene.updateMatrixWorld();
  const boxes = [];
  scene.traverseVisible((o) => {
    if (!(o.isMesh || o.isPoints || o.isLine || o.isSprite) || o.userData?.orbitIgnore) return;
    let b;
    if (o.isInstancedMesh) { o.computeBoundingBox(); b = o.boundingBox.clone().applyMatrix4(o.matrixWorld); }
    else b = new THREE.Box3().setFromObject(o);
    if (!b.isEmpty()) boxes.push(b);
  });
  const flat = (b) => { const s = b.getSize(new THREE.Vector3()); return Math.min(s.x, s.y, s.z) < 0.02 * Math.max(s.x, s.y, s.z); };
  const use = boxes.some((b) => !flat(b)) ? boxes.filter((b) => !flat(b)) : boxes;
  const box = new THREE.Box3(); for (const b of use) box.union(b);
  const sphere = box.isEmpty() ? new THREE.Sphere(new THREE.Vector3(), 1) : box.getBoundingSphere(new THREE.Sphere());
  const radius = Math.max(sphere.radius, 1e-3);
  const vfov = (camera.isPerspectiveCamera ? camera.fov : 45) * Math.PI / 180;
  const fov = Math.min(vfov, 2 * Math.atan(Math.tan(vfov / 2) * aspect)); // the narrower of vertical / horizontal
  const dist = radius / Math.sin(fov / 2) * 1.02, el = elevDeg * Math.PI / 180;
  const views = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2 + Math.PI / 4;
    views.push(() => {
      camera.position.set(sphere.center.x + Math.cos(a) * Math.cos(el) * dist, sphere.center.y + Math.sin(el) * dist, sphere.center.z + Math.sin(a) * Math.cos(el) * dist);
      camera.near = Math.max(dist / 1000, 0.01); camera.far = dist * 4;
      if (camera.isOrthographicCamera) { // fit the frustum to the sphere, keeping the tile's aspect
        const hh = radius * 1.02, hw = hh * aspect;
        const sx = aspect >= 1 ? 1 : 1 / aspect; // portrait: grow vertically so the width still fits
        camera.left = -hw * sx; camera.right = hw * sx; camera.top = hh * sx; camera.bottom = -hh * sx; camera.zoom = 1;
      }
      camera.updateProjectionMatrix();
      camera.lookAt(sphere.center); camera.updateMatrixWorld();
    });
  }
  return views;
}

/**
 * @param {object} job { scene, out, w?, h?, ss?, tm?, backend?, orbit?, elev?, cols?, inWorker? }
 * @param {object} THREE the three namespace to hand the scene module
 * @param {object} [TSL]
 * @returns the result summary; or { needDawn, autoReason } when called with inWorker and dawn is required
 */
export async function runJob(job, THREE, TSL = null) {
  const t0 = performance.now();
  const W = Math.max(1, +(job.w ?? 512) | 0), H = Math.max(1, +(job.h ?? 384) | 0), SS = Math.max(1, Math.min(4, +(job.ss ?? 1) | 0));
  const scenePath = path.resolve(job.scene);
  // three's loaders without a DOM: TextureLoader/ImageLoader/ImageBitmapLoader/FileLoader read local files (relative
  // paths: the caller's cwd, then the scene's folder), decode lazily; sharp (from the scene's project) only on need
  let sharp;
  const loadSharp = () => { if (sharp === undefined) { try { sharp = createRequire(scenePath)('sharp'); } catch { sharp = null; } } return sharp; };
  const own = createRequire(import.meta.url);
  const loadCanvas = () => { for (const r of [createRequire(scenePath), own]) { try { return r('@napi-rs/canvas'); } catch {} } return null; };
  if (THREE.TextureLoader) installNodeImages(THREE, { loadSharp, loadCanvas, base: [job.cwd ?? process.cwd(), path.dirname(scenePath)] });
  const mod = await import(pathToFileURL(scenePath).href + (job.bust ? `?v=${job.bust}` : ''));
  const made = await mod.default(THREE, TSL);
  const { scene, camera, frames } = made;
  job = { ...(made.options ?? {}), ...job };
  const tLoad = performance.now();

  let backend = job.backend && job.backend !== 'auto' ? job.backend : 'hq', autoReason = job.autoReason ?? null;
  if (!['hq', 'js', 'wasm', 'dawn'].includes(backend)) throw new Error(`unknown backend '${backend}' (hq | js | wasm | dawn | auto)`);
  if (!job.backend || job.backend === 'auto') { const tsl = usesTSL(scene); if (tsl && hasDawn()) { backend = 'dawn'; autoReason = `TSL node ${tsl}`; } }
  if (backend === 'dawn' && job.inWorker) return { needDawn: true, autoReason }; // the daemon runs dawn in a child process

  const tm = String(job.tm ?? 'none');
  if (!TONE[backend].includes(tm)) throw new Error(`tm '${tm}' is not supported by the ${backend} backend (${TONE[backend].join(', ')})`);
  const list = frames?.length ? frames : [{ t: 0 }];
  const views = +(job.orbit ?? 0) > 0 ? orbitViews(THREE, scene, camera, +job.orbit | 0, +(job.elev ?? 30), W / H) : [null];
  const tiles = list.length * views.length;
  const cols = Math.max(1, Math.min(tiles, +(job.cols ?? (tiles <= 4 ? tiles : Math.ceil(Math.sqrt(tiles)))) | 0)), rows = Math.ceil(tiles / cols);
  const maxMpx = +(process.env.BARE_THREE_MAX_MPX ?? 64);
  if (tiles * W * H * SS * SS > maxMpx * 1e6) throw new Error(`job too large: ${tiles} tiles x ${W}x${H} x ss${SS}^2 > ${maxMpx} Mpx (BARE_THREE_MAX_MPX)`);

  if (camera.isPerspectiveCamera && !bool(job.keepAspect, false)) { camera.aspect = W / H; camera.updateProjectionMatrix(); }
  const ropts = { width: W * SS, height: H * SS, toneMapping: tm, exposure: +(job.exposure ?? 1) };
  ropts.points = job.points ?? (THREE.WebGPURenderer ? 'webgpu' : 'webgl');
  ropts.shadows = bool(job.shadows, true);
  ropts.revision = THREE.REVISION; // hq matches the lighting model of this three version
  ropts.keep = bool(job.keepDevice, false); // dawn: keep the renderer (and its pipeline caches) for the next job
  // lazily decoded images (node-images.mjs): decode what the visible scene uses, sized for this output
  // a texture rarely covers more than half the frame at full detail; trilinear mips pick lower levels anyway
  const maxTex = +(job.maxtex ?? Math.min(2048, Math.max(256, 2 ** Math.ceil(Math.log2(Math.max(W, H) * SS)) / 2)));
  const images = backend === 'wasm' ? null : await prepareImages(scene, { maxSize: maxTex });
  const r = backend === 'js' ? createSoftRenderer(ropts) : backend === 'wasm' ? await createWasmRenderer(ropts) : backend === 'dawn' ? await createDawnRenderer(THREE, ropts) : createHQRenderer(ropts);

  const SW = W * cols, sheet = new Uint8Array(SW * H * rows * 4);
  const times = [];
  let tile = 0, tris = 0, lighting = null; const lightsCulled = [];
  try {
    for (const f of list) {
      f.before?.(f.t);
      for (const view of views) {
        view?.();
        widenHalfFloats(scene, THREE);
        // three's renderers pick LOD levels while projecting; the CPU backends don't, so do it here (harmless for dawn)
        camera.updateMatrixWorld(); scene.traverse((o) => { if (o.isLOD && o.autoUpdate) o.update(camera); });
        const px = await r.render(scene, camera);
        times.push(+r.stats.ms.toFixed(1)); tris = r.stats.triangles;
        if (r.stats.lighting) { lighting = r.stats.lighting; lightsCulled.push(r.stats.lightsCulled); }
        const ox = (tile % cols) * W, oy = Math.floor(tile / cols) * H;
        if (SS === 1) {
          for (let y = 0; y < H; y++) sheet.set(px.subarray(y * W * 4, (y + 1) * W * 4), ((oy + y) * SW + ox) * 4);
        } else {
          const k = 1 / (SS * SS);
          for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
            let a = 0, b = 0, c = 0;
            for (let j = 0; j < SS; j++) for (let i = 0; i < SS; i++) { const o = ((y * SS + j) * W * SS + x * SS + i) * 4; a += DEC[px[o]]; b += DEC[px[o + 1]]; c += DEC[px[o + 2]]; }
            const o = ((oy + y) * SW + ox + x) * 4;
            sheet[o] = ENC[(a * k * 4096 + 0.5) | 0]; sheet[o + 1] = ENC[(b * k * 4096 + 0.5) | 0]; sheet[o + 2] = ENC[(c * k * 4096 + 0.5) | 0]; sheet[o + 3] = 255;
          }
        }
        tile++;
      }
    }
  } finally { r.dispose?.(); clearPending(); }
  const tRender = performance.now();
  const out = path.resolve(job.out ?? 'softrender.png');
  fs.mkdirSync(path.dirname(out), { recursive: true });
  // write-then-rename so a concurrent reader never sees half a PNG
  const tmp = `${out}.${process.pid}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  fs.writeFileSync(tmp, encodePNG(sheet, SW, H * rows)); fs.renameSync(tmp, out);
  return {
    out, width: SW, height: H * rows, tiles, backend, ...(autoReason ? { autoReason } : {}), triangles: tris, ...(images?.decoded ? { images } : {}), ...(lighting ? { lighting, lightsCulled } : {}),
    ms: { load: Math.round(tLoad - t0), frames: times, png: Math.round(performance.now() - tRender), total: Math.round(performance.now() - t0) },
  };
}
