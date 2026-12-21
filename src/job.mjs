// One render job: import a scene module, render its frames (and/or orbit views) on the CPU, write a PNG.
// Shared by the one-shot CLI (shot.mjs) and the daemon workers (worker.mjs).
//
// Scene module contract (same as tools/lightrender): default export async (THREE, TSL) => ({ scene, camera, frames? })
// where frames = [{ t, before?(t) }]. Job options:
//   w, h        output size per tile (default 512x384)
//   ss          supersampling factor for antialiasing (default 1; 2 = 4 samples/pixel)
//   tm          'none' (default, matches tools/lightrender render targets) or 'aces' (the game's tone mapping)
//   backend     'auto' (default): 'dawn' when a material carries TSL nodes (colorNode, positionNode, ...) and the
//               optional `webgpu` package is installed, else 'hq'.
//               'hq'   deferred per-pixel PBR, IBL, shadows, textures, transmission, lines/points (CPU, JS)
//               'wasm' fastest preview: Gouraud, untextured, Rust/WASM SIMD
//               'js'   Gouraud with textures (JS)
//               'dawn' three's real WebGPURenderer on Dawn + SwiftShader/lavapipe: exact, TSL, heavy
//   orbit       N > 0: render N views around the scene's bounding box for every frame
//   elev        orbit elevation in degrees (default 30)
//   cols        tiles per row in the output sheet (default: one row up to 4 tiles)
import { createSoftRenderer } from './softrender.mjs';
import { createWasmRenderer } from './softwasm.mjs';
import { createHQRenderer } from './hq.mjs';
import { createDawnRenderer, usesTSL } from './dawn.mjs';
import { encodePNG } from './png.mjs';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

async function hasDawn() { try { await import('webgpu'); return true; } catch { return false; } }

/** Camera views around the visible meshes' bounding box. Flat meshes (ground planes) are ignored for the
 * fit unless everything is flat, so the subject fills the frame. Set userData.orbitIgnore to skip others. */
function orbitViews(THREE, scene, camera, n, elevDeg) {
  scene.updateMatrixWorld();
  const boxes = [];
  scene.traverseVisible((o) => {
    if (!o.isMesh || o.userData?.orbitIgnore) return;
    let b;
    if (o.isInstancedMesh) { o.computeBoundingBox(); b = o.boundingBox.clone().applyMatrix4(o.matrixWorld); }
    else b = new THREE.Box3().setFromObject(o);
    if (!b.isEmpty()) boxes.push(b);
  });
  const flat = (b) => { const s = b.getSize(new THREE.Vector3()); return Math.min(s.x, s.y, s.z) < 0.02 * Math.max(s.x, s.y, s.z); };
  const use = boxes.some((b) => !flat(b)) ? boxes.filter((b) => !flat(b)) : boxes;
  const box = new THREE.Box3(); for (const b of use) box.union(b);
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const fov = (camera.fov ?? 45) * Math.PI / 180;
  const dist = sphere.radius / Math.sin(fov / 2) * 1.02, el = elevDeg * Math.PI / 180;
  const views = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2 + Math.PI / 4;
    views.push(() => {
      camera.position.set(sphere.center.x + Math.cos(a) * Math.cos(el) * dist, sphere.center.y + Math.sin(el) * dist, sphere.center.z + Math.sin(a) * Math.cos(el) * dist);
      camera.near = Math.max(dist / 1000, 0.01); camera.far = dist * 4; camera.updateProjectionMatrix();
      camera.lookAt(sphere.center); camera.updateMatrixWorld();
    });
  }
  return views;
}

/**
 * @param {object} job { scene, out, w?, h?, ss?, tm?, backend?, orbit?, elev?, cols? }
 * @param {object} THREE the three namespace to hand the scene module
 * @param {object} [TSL]
 */
export async function runJob(job, THREE, TSL = null) {
  const t0 = performance.now();
  const W = +(job.w ?? 512), H = +(job.h ?? 384), SS = Math.max(1, Math.min(4, +(job.ss ?? 1) | 0));
  const mod = await import(pathToFileURL(path.resolve(job.scene)).href + (job.bust ? `?v=${job.bust}` : ''));
  const { scene, camera, frames } = await mod.default(THREE, TSL);
  const tLoad = performance.now();
  if (camera.aspect !== undefined && job.keepAspect !== true) { camera.aspect = W / H; camera.updateProjectionMatrix(); }
  let backend = job.backend && job.backend !== 'auto' ? job.backend : 'hq', autoReason = null;
  if (!job.backend || job.backend === 'auto') { const tsl = usesTSL(scene); if (tsl && await hasDawn()) { backend = 'dawn'; autoReason = `TSL node ${tsl}`; } }
  const ropts = { width: W * SS, height: H * SS, toneMapping: job.tm ?? 'none', exposure: +(job.exposure ?? 1) };
  ropts.points = job.points ?? (THREE.WebGPURenderer ? 'webgpu' : 'webgl');
  ropts.shadows = job.shadows !== undefined ? job.shadows !== '0' && job.shadows !== false : true;
  const r = backend === 'js' ? createSoftRenderer(ropts) : backend === 'wasm' ? await createWasmRenderer(ropts) : backend === 'dawn' ? await createDawnRenderer(THREE, ropts) : createHQRenderer(ropts);
  const list = frames ?? [{ t: 0 }];
  const views = +(job.orbit ?? 0) > 0 ? orbitViews(THREE, scene, camera, +job.orbit, +(job.elev ?? 30)) : [null];
  const tiles = list.length * views.length;
  const cols = +(job.cols ?? (tiles <= 4 ? tiles : Math.ceil(Math.sqrt(tiles)))), rows = Math.ceil(tiles / cols);
  const SW = W * cols, sheet = new Uint8Array(SW * H * rows * 4);
  const times = [];
  let tile = 0, tris = 0;
  for (const f of list) {
    f.before?.(f.t);
    for (const view of views) {
      view?.();
      const px = await r.render(scene, camera);
      times.push(+r.stats.ms.toFixed(1)); tris = r.stats.triangles;
      const ox = (tile % cols) * W, oy = Math.floor(tile / cols) * H, k = 1 / (SS * SS);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        let a = 0, b = 0, c = 0;
        for (let j = 0; j < SS; j++) for (let i = 0; i < SS; i++) { const o = ((y * SS + j) * W * SS + x * SS + i) * 4; a += px[o]; b += px[o + 1]; c += px[o + 2]; }
        const o = ((oy + y) * SW + ox + x) * 4;
        sheet[o] = a * k + 0.5; sheet[o + 1] = b * k + 0.5; sheet[o + 2] = c * k + 0.5; sheet[o + 3] = 255;
      }
      tile++;
    }
  }
  r.dispose?.();
  const tRender = performance.now();
  const out = path.resolve(job.out ?? 'softrender.png');
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, encodePNG(sheet, SW, H * rows));
  return {
    out, width: SW, height: H * rows, tiles, backend, ...(autoReason ? { autoReason } : {}), triangles: tris,
    ms: { load: Math.round(tLoad - t0), frames: times, png: Math.round(performance.now() - tRender), total: Math.round(performance.now() - t0) },
  };
}
