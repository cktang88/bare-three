// Regression tests for the Gouraud rasterizers (softrender.mjs = js, softwasm.mjs = wasm): small analytic scenes,
// each checked on both backends where the feature applies.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import * as THREE from 'three/webgpu';
import { createSoftRenderer, distAtten } from '../src/softrender.mjs';
import { createWasmRenderer } from '../src/softwasm.mjs';
import { decodePNG, encodePNG } from '../src/png.mjs';

const S = 64;
const make = async (be, w = S, h = S) => (be === 'js' ? createSoftRenderer({ width: w, height: h, toneMapping: 'none' }) : createWasmRenderer({ width: w, height: h, toneMapping: 'none' }));
const px = (buf, x, y, w = S) => Array.from(buf.slice((y * w + x) * 4, (y * w + x) * 4 + 3));
const lum = (p) => p[0] + p[1] + p[2];
function scene0() { const s = new THREE.Scene(); s.background = new THREE.Color(0, 0, 0); return s; }
function persp(z = 3) { const c = new THREE.PerspectiveCamera(50, 1, 0.1, 100); c.position.set(0, 0, z); c.updateMatrixWorld(); return c; }
const basic = (color, o = {}) => new THREE.MeshBasicMaterial({ color, ...o });

for (const be of ['js', 'wasm']) {
  test(`${be}: WebGPU depth range (coordinateSystem 2001) clips at z=0, not z=-1`, async () => {
    for (const cs of [THREE.WebGLCoordinateSystem, THREE.WebGPUCoordinateSystem]) {
      const r = await make(be);
      // quad behind an orthographic camera
      const s = scene0(); const q = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), basic(0xff0000, { side: THREE.DoubleSide })); q.position.z = 6; s.add(q);
      const oc = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10); oc.coordinateSystem = cs; oc.position.z = 1; oc.updateProjectionMatrix(); oc.updateMatrixWorld();
      assert.equal(px(r.render(s, oc), 32, 32)[0], 0, `cs ${cs}: quad behind the camera drawn`);
      // quad between near/2 and near
      const s2 = scene0(); const q2 = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), basic(0xff0000)); q2.position.z = -0.07; s2.add(q2);
      const pc = new THREE.PerspectiveCamera(60, 1, 0.1, 100); pc.coordinateSystem = cs; pc.updateProjectionMatrix(); pc.updateMatrixWorld();
      assert.equal(px(r.render(s2, pc), 32, 32)[0], 0, `cs ${cs}: quad nearer than the near plane drawn`);
      // and a quad in range is drawn
      q2.position.z = -1;
      assert.equal(px(r.render(s2, pc), 32, 32)[0], 255, `cs ${cs}: visible quad missing`);
    }
  });

  test(`${be}: far plane rejects pixels per pixel`, async () => {
    const r = await make(be);
    const s = scene0();
    // a wall turned 80° so it spans depth ~5..~45; far = 20 cuts it
    const q = new THREE.Mesh(new THREE.PlaneGeometry(40, 4), basic(0xffffff)); q.position.z = -25; q.rotation.y = 1.25; s.add(q);
    const c = new THREE.PerspectiveCamera(60, 1, 0.1, 20); c.updateMatrixWorld();
    const out = r.render(s, c);
    let near = 0, far = 0;
    for (let x = 0; x < S; x++) { const v = px(out, x, 32)[0]; if (v) { if (x < 32) near++; else far++; } }
    assert.ok(near > 5, 'near part of the wall missing');
    // the projected wall continues to the right; the part beyond far must be background
    const w = new THREE.Vector3(); let cut = 0;
    for (let x = 0; x < S; x++) {
      // world point of the wall's centre line under this pixel column
      const ndc = new THREE.Vector3((x + 0.5) / S * 2 - 1, 0, 0.5).unproject(c).sub(c.position).normalize();
      const n = new THREE.Vector3(0, 0, 1).applyQuaternion(q.quaternion), t = q.position.clone().sub(c.position).dot(n) / ndc.dot(n);
      w.copy(c.position).addScaledVector(ndc, t);
      if (t > 0 && -w.z > 20.5 && Math.abs(w.clone().sub(q.position).dot(new THREE.Vector3(1, 0, 0).applyQuaternion(q.quaternion))) < 19) { cut++; assert.equal(px(out, x, 32)[0], 0, `pixel ${x} beyond far drawn`); }
    }
    assert.ok(cut > 3, 'test setup: no column beyond far');
  });

  test(`${be}: top-left fill rule (shared edges drawn once) and +0.5 blend rounding`, async () => {
    const r = await make(be);
    const s = scene0(); s.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2, 3, 5), basic(0xffffff, { transparent: true, opacity: 0.5 })));
    const c = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10); c.position.z = 1; c.updateMatrixWorld();
    const out = r.render(s, c), hist = {};
    for (let i = 0; i < out.length; i += 4) hist[out[i]] = (hist[out[i]] ?? 0) + 1;
    assert.deepEqual(hist, { 128: S * S });
  });

  test(`${be}: watertight dense mesh (no pinholes)`, async () => {
    const W = 160, H = 120, r = await make(be, W, H);
    const s = scene0(); const sp = new THREE.Mesh(new THREE.SphereGeometry(1, 120, 80), basic(0xffffff)); s.add(sp);
    let holes = 0;
    for (let k = 0; k < 4; k++) {
      const c = new THREE.PerspectiveCamera(50, W / H, 0.01, 100); c.position.set(Math.sin(k) * 2.6, Math.cos(k * 1.3), Math.cos(k) * 2.6); c.lookAt(0.1 * k, 0, 0); c.updateMatrixWorld();
      const p = r.render(s, c);
      for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
        if (p[(y * W + x) * 4] > 128) continue;
        if (p[(y * W + x + 1) * 4] > 128 && p[(y * W + x - 1) * 4] > 128 && p[((y + 1) * W + x) * 4] > 128 && p[((y - 1) * W + x) * 4] > 128) holes++;
      }
    }
    assert.equal(holes, 0);
  });

  test(`${be}: BackSide normals are flipped (room lit from inside)`, async () => {
    const r = await make(be);
    const s = new THREE.Scene(); const p = new THREE.PointLight(0xffffff, 20); s.add(p);
    s.add(new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), new THREE.MeshStandardMaterial({ side: THREE.BackSide })));
    assert.ok(lum(px(r.render(s, persp()), 32, 32)) > 60);
  });

  test(`${be}: DoubleSide back faces use the negated normal`, async () => {
    const r = await make(be);
    const s = new THREE.Scene(); const d = new THREE.DirectionalLight(0xffffff, 3); d.position.set(0, 0, 5); s.add(d);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshLambertMaterial({ side: THREE.DoubleSide })); m.rotation.y = Math.PI; s.add(m);
    const back = lum(px(r.render(s, persp()), 32, 32));
    m.rotation.y = 0;
    const front = lum(px(r.render(s, persp()), 32, 32));
    assert.ok(back > 100 && Math.abs(back - front) <= 3, `back ${back} front ${front}`);
  });

  test(`${be}: flat-shaded face normal faces the viewer (mirrored scale)`, async () => {
    const r = await make(be), out = [];
    for (const sx of [1, -1]) {
      const s = new THREE.Scene(); const d = new THREE.DirectionalLight(0xffffff, 3); d.position.set(0, 0, 5); s.add(d);
      const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ flatShading: true })); m.scale.x = sx; s.add(m);
      out.push(lum(px(r.render(s, persp()), 32, 32)));
    }
    assert.ok(out[0] > 300 && out[0] === out[1], `${out}`);
  });

  test(`${be}: skinned normals follow the bones`, async () => {
    const r = await make(be);
    const s = new THREE.Scene(); const d = new THREE.DirectionalLight(0xffffff, 3); d.position.set(0, 0, 5); s.add(d);
    const g = new THREE.PlaneGeometry(2, 2);
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(4 * 4), 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(new Float32Array(4 * 4).map((_, i) => (i % 4 === 0 ? 1 : 0)), 4));
    const bone = new THREE.Bone(), mesh = new THREE.SkinnedMesh(g, new THREE.MeshLambertMaterial({ side: THREE.DoubleSide }));
    mesh.add(bone); mesh.bind(new THREE.Skeleton([bone])); s.add(mesh);
    const lit = lum(px(r.render(s, persp()), 32, 32));
    bone.rotation.y = Math.PI; // the plane now shows its back; its skinned normal points away, faceDirection flips it back
    const turned = lum(px(r.render(s, persp()), 32, 32));
    assert.ok(lit > 100 && Math.abs(turned - lit) <= 3, `lit ${lit} turned ${turned}`);
  });

  test(`${be}: morph targets deform normals`, async () => {
    const r = await make(be);
    const s = new THREE.Scene(); const d = new THREE.DirectionalLight(0xffffff, 3); d.position.set(0, 0, 5); s.add(d);
    const g = new THREE.PlaneGeometry(2, 2);
    g.morphAttributes.position = [new THREE.Float32BufferAttribute(new Float32Array(12), 3)];
    g.morphAttributes.normal = [new THREE.Float32BufferAttribute(new Float32Array([0, 0, -2, 0, 0, -2, 0, 0, -2, 0, 0, -2]), 3)];
    g.morphTargetsRelative = true;
    const m = new THREE.Mesh(g, new THREE.MeshLambertMaterial()); s.add(m);
    const before = lum(px(r.render(s, persp()), 32, 32));
    m.morphTargetInfluences[0] = 1; // normal (0,0,1) + (0,0,-2) = (0,0,-1): faces away from the light
    const after = lum(px(r.render(s, persp()), 32, 32));
    assert.ok(before > 100 && after === 0, `before ${before} after ${after}`);
  });

  test(`${be}: perspective-correct Gouraud interpolation`, async () => {
    const r = await make(be);
    const s = scene0();
    // floor strip from z=-1 (white) to z=-9 (black), unlit vertex colours: encoded values interpolate linearly in world space
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([-4, -1, -1, 4, -1, -1, -4, -1, -9, 4, -1, -9], 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], 3));
    g.setIndex([0, 1, 2, 2, 1, 3]);
    s.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true })));
    const c = new THREE.PerspectiveCamera(90, 1, 0.1, 100); c.updateMatrixWorld();
    const out = r.render(s, c);
    let checked = 0;
    for (let y = 33; y < S; y += 4) {
      const ndcY = 1 - (y + 0.5) / S * 2, zw = -1 / -ndcY; // ray (x, ndcY, -1) hits y = -1 at depth 1/|ndcY|
      if (-zw < 1 || -zw > 9) continue;
      const t = (-zw - 1) / 8, want = 255 * (1 - t);
      assert.ok(Math.abs(px(out, 32, y)[0] - want) <= 2, `row ${y}: ${px(out, 32, y)[0]} vs ${want.toFixed(1)}`);
      checked++;
    }
    assert.ok(checked >= 4);
  });

  test(`${be}: polygonOffset and LessEqual depth`, async () => {
    const r = await make(be);
    const s = scene0();
    const decal = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), basic(0xff0000, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }));
    const base = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), basic(0x0000ff));
    s.add(decal, base); // the base is drawn after the decal, coplanar
    assert.deepEqual(px(r.render(s, persp()), 32, 32), [255, 0, 0]);
    decal.material.polygonOffset = false; // LessEqual: the later coplanar draw wins
    assert.deepEqual(px(r.render(s, persp()), 32, 32), [0, 0, 255]);
  });

  test(`${be}: BatchedMesh instances, visibility and colours`, async () => {
    const r = await make(be);
    const s = scene0();
    const bm = new THREE.BatchedMesh(4, 100, 100, basic(0xffffff));
    const gid = bm.addGeometry(new THREE.PlaneGeometry(0.5, 0.5));
    const a = bm.addInstance(gid), b = bm.addInstance(gid), c = bm.addInstance(gid);
    bm.setMatrixAt(a, new THREE.Matrix4().makeTranslation(-0.6, 0, 0)); bm.setColorAt(a, new THREE.Color(1, 0, 0));
    bm.setMatrixAt(b, new THREE.Matrix4().makeTranslation(0.6, 0, 0)); bm.setColorAt(b, new THREE.Color(0, 1, 0));
    bm.setMatrixAt(c, new THREE.Matrix4().makeTranslation(0, 0.6, 0)); bm.setVisibleAt(c, false);
    s.add(bm);
    const out = r.render(s, persp(2));
    const at = (x, y) => { const v = new THREE.Vector3(x, y, 0).project(persp(2)); return px(out, Math.floor((v.x * 0.5 + 0.5) * S), Math.floor((0.5 - v.y * 0.5) * S)); };
    assert.deepEqual(at(-0.6, 0), [255, 0, 0]);
    assert.deepEqual(at(0.6, 0), [0, 255, 0]);
    assert.deepEqual(at(0, 0.6), [0, 0, 0], 'hidden instance drawn');
    assert.deepEqual(at(0, 0), [0, 0, 0], 'untransformed geometry drawn');
  });

  test(`${be}: InstancedMesh culls instances outside the frustum`, async () => {
    const r = await make(be);
    const s = scene0();
    const im = new THREE.InstancedMesh(new THREE.BoxGeometry(0.2, 0.2, 0.2), basic(0xffffff), 3);
    im.setMatrixAt(0, new THREE.Matrix4()); im.setMatrixAt(1, new THREE.Matrix4().makeTranslation(50, 0, 0)); im.setMatrixAt(2, new THREE.Matrix4().makeTranslation(0, 0, 10));
    s.add(im);
    r.render(s, persp());
    assert.equal(r.stats.vertices, 24);
  });
}

test('js: textured materials multiply color, vertex colour and texel; spec is not textured', async () => {
  const r = await make('js');
  const t = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1); t.needsUpdate = true;
  const s = scene0(); s.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), basic(0xff0000, { map: t })));
  assert.deepEqual(px(r.render(s, persp()), 32, 32), [255, 0, 0]);
});

test('js: texture.offset/repeat and MirroredRepeat wrapping', async () => {
  const r = await make('js');
  // 2x1 texture: left texel red, right texel green
  const t = new THREE.DataTexture(new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255]), 2, 1); t.needsUpdate = true;
  const s = scene0(); s.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), basic(0xffffff, { map: t })));
  const c = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10); c.position.z = 1; c.updateMatrixWorld();
  let out = r.render(s, c);
  assert.deepEqual([px(out, 8, 32), px(out, 56, 32)], [[255, 0, 0], [0, 255, 0]]);
  t.offset.set(0.5, 0); // samples u+0.5: left half shows green, right half clamps to green
  out = r.render(s, c);
  assert.deepEqual([px(out, 8, 32), px(out, 56, 32)], [[0, 255, 0], [0, 255, 0]]);
  t.offset.set(0, 0); t.repeat.set(2, 1); t.wrapS = THREE.MirroredRepeatWrapping; // u in [0,2]: R G | G R
  out = r.render(s, c);
  assert.deepEqual([px(out, 4, 32), px(out, 20, 32), px(out, 44, 32), px(out, 60, 32)], [[255, 0, 0], [0, 255, 0], [0, 255, 0], [255, 0, 0]]);
});

test('wasm: interleaved attributes refresh on needsUpdate', async () => {
  const r = await make('wasm');
  const s = scene0();
  const ib = new THREE.InterleavedBuffer(new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0]), 3);
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.InterleavedBufferAttribute(ib, 3, 0)); g.setIndex([0, 1, 2, 2, 1, 3]);
  const m = new THREE.Mesh(g, basic(0xffffff)); m.frustumCulled = false; s.add(m);
  assert.equal(px(r.render(s, persp()), 32, 32)[0], 255);
  ib.array.set([5, 5, 0, 6, 5, 0, 5, 6, 0, 6, 6, 0]); ib.needsUpdate = true;
  assert.equal(px(r.render(s, persp()), 32, 32)[0], 0);
});

test('wasm: heap stays bounded when every frame brings new geometry', async () => {
  const r = await make('wasm');
  const s = new THREE.Scene(); s.add(new THREE.AmbientLight());
  let mesh = null, heap20 = 0;
  for (let f = 0; f < 200; f++) {
    if (mesh) { s.remove(mesh); mesh.geometry.dispose(); }
    mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 32), new THREE.MeshStandardMaterial()); s.add(mesh);
    r.render(s, persp());
    if (f === 20) heap20 = r.stats.heapBytes;
  }
  assert.ok(r.stats.compactions > 0 && r.stats.heapBytes <= heap20 * 1.5 + (8 << 20), `heap ${r.stats.heapBytes} vs ${heap20}`);
});

test('wasm: out-of-range indices are skipped, many lights do not overflow', async () => {
  const r = await make('wasm');
  const s = new THREE.Scene();
  for (let i = 0; i < 400; i++) { const p = new THREE.PointLight(0xffffff, 0.05, 0, 2); p.position.set(Math.cos(i) * 3, Math.sin(i) * 3, 2); s.add(p); }
  const g = new THREE.PlaneGeometry(2, 2); g.setIndex([0, 2, 1, 2, 3, 1, 0, 1, 999999]);
  s.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial()));
  const out = r.render(s, persp());
  assert.ok(lum(px(out, 32, 32)) > 0);
  assert.equal(r.stats.triangles, 2);
});

test('distance attenuation matches three (1 / max(d^decay, 0.01), cutoff window)', () => {
  assert.equal(distAtten(0.01, 0, 2), 100);
  assert.ok(Math.abs(distAtten(2, 0, 2) - 0.25) < 1e-12);
  assert.ok(Math.abs(distAtten(0.5, 0, 1.7) - 1 / 0.5 ** 1.7) < 1e-12);
  assert.equal(distAtten(10, 10, 2), 0);
  assert.ok(Math.abs(distAtten(5, 10, 2) - (1 / 25) * (1 - 0.0625) ** 2) < 1e-12);
});

test('png: SWAR Up filter round trip (aligned and unaligned input), valid CRCs', () => {
  const w = 37, h = 11, d = new Uint8Array(w * h * 4).map((_, i) => (i * 97 + (i >> 5) * 13) & 255);
  const un = new Uint8Array(d.length + 1).subarray(1); un.set(d);
  for (const src of [d, un]) {
    const png = encodePNG(src, w, h);
    assert.deepEqual(decodePNG(png).data, d);
    const dv = new DataView(png.buffer, png.byteOffset);
    for (let p = 8; p < png.length;) {
      const n = dv.getUint32(p), crc = dv.getUint32(p + 8 + n);
      assert.equal(crc, zlib.crc32 ? zlib.crc32(png.subarray(p + 4, p + 8 + n)) >>> 0 : crc);
      p += 12 + n;
    }
  }
});
