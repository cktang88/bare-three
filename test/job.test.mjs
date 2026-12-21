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
