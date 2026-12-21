// End-to-end runJob checks that hold for every CPU backend.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import * as THREE from 'three/webgpu';
import { runJob } from '../src/job.mjs';
import { decodeImage } from '../src/node-images.mjs';

const scene = new URL('./scenes/half-colors.mjs', import.meta.url).pathname;
for (const backend of ['hq', 'js', 'wasm']) {
  test(`${backend}: Float16BufferAttribute vertex colours are decoded`, async () => {
    const out = path.join(os.tmpdir(), `bare-three-half-${backend}-${process.pid}.png`);
    try {
      await runJob({ scene, out, w: 16, h: 16, backend }, THREE);
      const img = await decodeImage(fs.readFileSync(out));
      const i = (8 * 16 + 8) * 4, srgb025 = 137; // 0.25 linear -> sRGB byte
      for (let c = 0; c < 3; c++) assert.ok(Math.abs(img.data[i + c] - srgb025) <= 3, `channel ${c}: ${img.data[i + c]}`);
    } finally { fs.rmSync(out, { force: true }); }
  });
}

// three's loaders on local files: GLB with an embedded PNG (left, red) and TextureLoader with a relative path (right, green)
const loaders = new URL('./scenes/loaders.mjs', import.meta.url).pathname;
for (const backend of ['hq', 'js']) {
  test(`${backend}: GLTFLoader and TextureLoader read local files`, async () => {
    const out = path.join(os.tmpdir(), `bare-three-loaders-${backend}-${process.pid}.png`);
    try {
      await runJob({ scene: loaders, out, w: 64, h: 32, backend, cwd: '/nonexistent' }, THREE);
      const img = await decodeImage(fs.readFileSync(out));
      const px = (x, y) => Array.from(img.data.slice((y * 64 + x) * 4, (y * 64 + x) * 4 + 3));
      assert.deepEqual(px(16, 16), [255, 0, 0], 'GLB texture');
      assert.deepEqual(px(48, 16), [0, 255, 0], 'TextureLoader texture');
    } finally { fs.rmSync(out, { force: true }); }
  });
}

const lod = new URL('./scenes/lod.mjs', import.meta.url).pathname;
for (const backend of ['hq', 'js', 'wasm']) {
  test(`${backend}: LOD shows only the level for the camera distance`, async () => {
    const out = path.join(os.tmpdir(), `bare-three-lod-${backend}-${process.pid}.png`);
    try {
      await runJob({ scene: lod, out, w: 16, h: 16, backend }, THREE);
      const img = await decodeImage(fs.readFileSync(out));
      assert.deepEqual(Array.from(img.data.slice((8 * 16 + 8) * 4, (8 * 16 + 8) * 4 + 3)), [0, 255, 0]);
    } finally { fs.rmSync(out, { force: true }); }
  });
}

// CanvasTexture painted with the 2D API: real pixels with @napi-rs/canvas, else a stub that must not crash
const canvasScene = new URL('./scenes/canvas.mjs', import.meta.url).pathname;
let napi = false; try { (await import('node:module')).createRequire(import.meta.url)('@napi-rs/canvas'); napi = true; } catch {}
for (const backend of ['hq', 'js']) {
  test(`${backend}: canvas 2D textures (${napi ? '@napi-rs/canvas' : 'stub'})`, async () => {
    const out = path.join(os.tmpdir(), `bare-three-canvas-${backend}-${process.pid}.png`);
    try {
      await runJob({ scene: canvasScene, out, w: 64, h: 32, backend }, THREE);
      const img = await decodeImage(fs.readFileSync(out));
      const px = (x, y) => Array.from(img.data.slice((y * 64 + x) * 4, (y * 64 + x) * 4 + 3));
      if (napi) { assert.deepEqual(px(16, 16), [255, 0, 0]); assert.deepEqual(px(48, 16), [0, 0, 255]); }
    } finally { fs.rmSync(out, { force: true }); }
  });
}
