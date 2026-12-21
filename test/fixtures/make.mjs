// Regenerates the tiny loader fixtures: node test/fixtures/make.mjs
//   quad.glb   a 2x2 quad (position, uv, indices) with an embedded 2x2 red PNG as baseColorTexture (unlit)
//   green.png  a 2x2 green PNG
import fs from 'node:fs';
import { encodePNG } from '../../src/png.mjs';
const dir = new URL('.', import.meta.url).pathname;
const png = (r, g, b) => Buffer.from(encodePNG(new Uint8Array(16).map((_, i) => [r, g, b, 255][i % 4]), 2, 2));
fs.writeFileSync(dir + 'green.png', png(0, 255, 0));
const red = png(255, 0, 0);
const pos = new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), uv = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), idx = new Uint16Array([0, 1, 2, 0, 2, 3]);
const pad4 = (b) => Buffer.concat([b, Buffer.alloc((4 - (b.length % 4)) % 4)]);
const parts = [Buffer.from(pos.buffer), Buffer.from(uv.buffer), pad4(Buffer.from(idx.buffer)), pad4(red)];
let off = 0; const views = parts.map((p, i) => { const v = { buffer: 0, byteOffset: off, byteLength: [48, 32, 12, red.length][i] }; off += p.length; return v; });
const bin = Buffer.concat(parts);
const json = {
  asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
  extensionsUsed: ['KHR_materials_unlit'],
  meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] }],
  materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0 }, extensions: { KHR_materials_unlit: {} } }],
  textures: [{ source: 0 }], images: [{ bufferView: 3, mimeType: 'image/png' }],
  accessors: [
    { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
    { bufferView: 1, componentType: 5126, count: 4, type: 'VEC2' },
    { bufferView: 2, componentType: 5123, count: 6, type: 'SCALAR' }],
  bufferViews: views, buffers: [{ byteLength: bin.length }],
};
const js = Buffer.from(JSON.stringify(json)); const jsp = Buffer.concat([js, Buffer.alloc((4 - (js.length % 4)) % 4, 0x20)]);
const head = Buffer.alloc(12), jh = Buffer.alloc(8), bh = Buffer.alloc(8);
head.writeUInt32LE(0x46546c67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(12 + 8 + jsp.length + 8 + bin.length, 8);
jh.writeUInt32LE(jsp.length, 0); jh.writeUInt32LE(0x4e4f534a, 4); bh.writeUInt32LE(bin.length, 0); bh.writeUInt32LE(0x004e4942, 4);
fs.writeFileSync(dir + 'quad.glb', Buffer.concat([head, jh, jsp, bh, bin]));
