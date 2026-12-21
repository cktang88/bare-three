// Regression tests for the hq renderer: small scenes (64x64-ish) that pin down three's conventions.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { createHQRenderer } from '../src/hq.mjs';
import { getSampler, getEnvironment } from '../src/texture.mjs';

const W = 64, H = 64;
function draw(scene, camera, opts = {}) {
  const r = createHQRenderer({ width: opts.width ?? W, height: opts.height ?? H, toneMapping: 'none', ...opts });
  const px = r.render(scene, camera);
  return { px: new Uint8Array(px), r };
}
const at = (px, x, y, w = W) => [px[(y * w + x) * 4], px[(y * w + x) * 4 + 1], px[(y * w + x) * 4 + 2]];
const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
const count = (px, f) => { let n = 0; for (let i = 0; i < px.length; i += 4) if (f(px[i], px[i + 1], px[i + 2])) n++; return n; };
function ortho(z = 5) { const c = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 20); c.position.z = z; c.updateMatrixWorld(); return c; }
function persp(fov = 60) { const c = new THREE.PerspectiveCamera(fov, 1, 0.1, 100); return c; }

test('instances past 65535 keep their material and instance colour', () => {
  const s = new THREE.Scene(), n = 70000;
  const im = new THREE.InstancedMesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ color: 0xffffff }), n);
  const m = new THREE.Matrix4().makeTranslation(100, 100, 0), c = new THREE.Color(0, 0, 1);
  for (let i = 0; i < n; i++) { im.setMatrixAt(i, m); im.setColorAt(i, c); }
  im.setMatrixAt(n - 1, new THREE.Matrix4()); im.setColorAt(n - 1, new THREE.Color(1, 0, 0));
  s.add(im);
  const t = performance.now();
  const { px, r } = draw(s, ortho());
  assert.deepEqual(at(px, 32, 32), [255, 0, 0]);
  assert.equal(r.stats.culled, n - 1, 'off-screen instances are culled');
  assert.ok(performance.now() - t < 2000, 'culling keeps 70k instances cheap');
});

test('a line whose near end is clipped still draws', () => {
  const cam = persp(); cam.position.set(0, 1, 0); cam.lookAt(0, 1, -1); cam.updateMatrixWorld();
  const line = (z0) => { const s = new THREE.Scene(); s.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-1, 0, z0), new THREE.Vector3(-1, 0, -60)]), new THREE.LineBasicMaterial())); return s; };
  const lit = (px) => count(px, (r) => r > 128);
  const near = lit(draw(line(1), cam).px), far = lit(draw(line(-1.5), cam).px);
  assert.ok(far > 10, 'reference line visible');
  assert.ok(near >= far, `clipped line draws (${near} px vs ${far})`);
  // a segment crossing both side planes and the near plane
  const s = new THREE.Scene(); s.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-50, 0.5, 2), new THREE.Vector3(50, 0.5, -8)]), new THREE.LineBasicMaterial()));
  assert.ok(lit(draw(s, cam).px) > 0);
});

// equirect env: red where the direction's x > 0, green where y > 0.5, blue elsewhere (direction from three's equirectUV)
function envTexture(flipY = false) {
  const EW = 64, EH = 32, d = new Float32Array(EW * EH * 4);
  for (let y = 0; y < EH; y++) for (let x = 0; x < EW; x++) {
    const u = (x + 0.5) / EW, v = (y + 0.5) / EH, phi = (u - 0.5) * 2 * Math.PI, th = (v - 0.5) * Math.PI;
    const dx = Math.cos(th) * Math.cos(phi), dy = Math.sin(th), i = (y * EW + x) * 4;
    d[i] = dy > 0.5 ? 0 : dx > 0 ? 1 : 0; d[i + 1] = dy > 0.5 ? 1 : 0; d[i + 2] = dy > 0.5 || dx > 0 ? 0 : 1; d[i + 3] = 1;
  }
  const t = new THREE.DataTexture(d, EW, EH, THREE.RGBAFormat, THREE.FloatType);
  t.mapping = THREE.EquirectangularReflectionMapping; t.magFilter = t.minFilter = THREE.LinearFilter; t.flipY = flipY; t.needsUpdate = true;
  return t;
}
test('background rotation follows three (makeRotationFromEuler(rot).transpose(), any order)', () => {
  const cam = persp(30); cam.position.set(0, 0, 0); cam.lookAt(0, 0, -1); cam.updateMatrixWorld();
  const s = new THREE.Scene(); s.background = envTexture();
  for (const [x, y, z, order] of [[0, Math.PI / 2, 0, 'XYZ'], [0.3, -Math.PI / 2, 0.2, 'YXZ'], [0.2, 2.2, -0.4, 'ZYX']]) {
    s.backgroundRotation.set(x, y, z, order);
    const { px } = draw(s, cam);
    const d = new THREE.Vector3(0, 0, -1).applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(s.backgroundRotation).transpose());
    const want = d.y > 0.5 ? 'g' : d.x > 0 ? 'r' : 'b', [r, g, b] = at(px, 32, 32);
    const got = g > 200 ? 'g' : r > 200 ? 'r' : b > 200 ? 'b' : '?';
    assert.equal(got, want, `rotation ${order} (${x}, ${y}, ${z})`);
  }
});

test('equirect env honours flipY (vertical mirror)', () => {
  const cam = persp(90); cam.position.set(0, 0, 0); cam.lookAt(1, 0, 0); cam.updateMatrixWorld();
  const shot = (flip) => { const s = new THREE.Scene(); s.background = envTexture(flip); return draw(s, cam).px; };
  const a = shot(false), b = shot(true);
  let diff = 0, mirror = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) {
    diff += Math.abs(a[(y * W + x) * 4 + c] - b[(y * W + x) * 4 + c]);
    mirror += Math.abs(a[(y * W + x) * 4 + c] - b[((H - 1 - y) * W + x) * 4 + c]);
  }
  assert.ok(diff / (W * H * 3) > 20, 'flipY changes the env');
  assert.ok(mirror / (W * H * 3) < 2, `flipY mirrors it vertically (mae ${(mirror / (W * H * 3)).toFixed(2)})`);
  // HDRLoader convention: first stored row is the top of the sky
  const t = envTexture(true), env = getEnvironment(t), o = new Float32Array(3);
  env.radiance(1, 0.02, 0, 0, o); assert.ok(o[0] > 0.9, 'horizon at +x stays red');
});

function shadowScene({ recv = true, coordinateSystem = 2000, caster } = {}) {
  const s = new THREE.Scene();
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.MeshLambertMaterial({ color: 0xffffff }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = recv; s.add(ground);
  const box = caster ?? new THREE.Mesh(new THREE.BoxGeometry(1, 0.2, 1), new THREE.MeshLambertMaterial());
  if (!caster) box.position.y = 1;
  box.castShadow = true; s.add(box);
  const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(0, 5, 0); sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 0.5, far: 10 });
  sun.shadow.camera.coordinateSystem = coordinateSystem; sun.shadow.mapSize.set(256, 256);
  s.add(sun);
  const cam = new THREE.OrthographicCamera(-2, 2, 2, -2, 0.1, 20); cam.position.set(0, 10, 0); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
  return { s, cam, box };
}
test('receiveShadow false skips shadowing; WebGPU-convention shadow cameras work', () => {
  // the box (1x1, centred) shades the ground; look at a ground pixel just outside the box
  const tilt = (sc) => { sc.s.children.find((o) => o.isDirectionalLight).position.set(2, 5, 0); return sc; };
  const a = tilt(shadowScene()), b = tilt(shadowScene({ recv: false })), c = tilt(shadowScene({ coordinateSystem: 2001 }));
  const pa = draw(a.s, a.cam).px, pb = draw(b.s, b.cam).px, pc = draw(c.s, c.cam).px;
  // shadow falls to -x of the box: sample at world x = -0.9 (box spans -0.5..0.5; offset 2/5 * 1 = 0.4 shifts it to -0.9..0.1)
  const sx = Math.round((-0.7 + 2) / 4 * W), sy = 32;
  assert.ok(at(pa, sx, sy)[0] < 60, `shadowed ground is dark (${at(pa, sx, sy)})`);
  assert.ok(at(pb, sx, sy)[0] > 200, `receiveShadow=false ignores the shadow (${at(pb, sx, sy)})`);
  assert.ok(Math.abs(at(pc, sx, sy)[0] - at(pa, sx, sy)[0]) < 8, 'WebGPU shadow camera gives the same shadow');
  // no acne on lit ground in either convention
  const lx = Math.round((1.5 + 2) / 4 * W);
  assert.ok(at(pa, lx, sy)[0] > 200 && at(pc, lx, sy)[0] > 200, 'lit ground stays lit');
});

test('shadow pass clips at the near plane and honours drawRange and alphaTest', () => {
  // a caster crossing the shadow camera's near plane (light at y=5, near 0.5: the quad spans y 0.5..6)
  const tall = new THREE.Mesh(new THREE.PlaneGeometry(1, 6), new THREE.MeshLambertMaterial({ side: THREE.DoubleSide }));
  tall.position.set(0, 3.5, 0); tall.rotation.x = 0.6; tall.layers.set(1); // hidden from the view camera, still casts
  const sc = shadowScene({ caster: tall }); sc.box.position.y = 3.5;
  const sun = sc.s.children.find((o) => o.isDirectionalLight); sun.position.set(0.01, 5, 0); sun.shadow.camera.layers.enable(1);
  const px = draw(sc.s, sc.cam).px;
  const dark = count(px, (r) => r < 60); // footprint: 1 x 2·3·sin(0.6) world units of the 4x4 view
  assert.ok(dark > 100, `near-crossing caster still casts (${dark} dark px)`);

  // alphaTest: a cut-out quad whose map is transparent in the left half casts only from the right half
  const d = new Uint8Array(4 * 4 * 4); for (let i = 0; i < 16; i++) { d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = 255; d[i * 4 + 3] = (i % 4) < 2 ? 0 : 255; }
  const map = new THREE.DataTexture(d, 4, 4); map.needsUpdate = true; map.magFilter = map.minFilter = THREE.NearestFilter;
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshLambertMaterial({ map, alphaTest: 0.5, side: THREE.DoubleSide }));
  quad.rotation.x = -Math.PI / 2;
  const s2 = shadowScene({ caster: quad }); s2.box.position.y = 1;
  quad.layers.set(1); s2.s.children.find((o) => o.isDirectionalLight).shadow.camera.layers.enable(1); // hidden from the view, still casts
  const px2 = draw(s2.s, s2.cam).px;
  const gx = (x) => Math.round((x + 2) / 4 * W);
  assert.ok(at(px2, gx(-0.5), 32)[0] > 200, `cut-out half casts no shadow (${at(px2, gx(-0.5), 32)})`);
  assert.ok(at(px2, gx(0.5), 32)[0] < 60, `opaque half casts (${at(px2, gx(0.5), 32)})`);

  // drawRange: only the first triangle of the quad casts
  const q3 = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshLambertMaterial({ side: THREE.DoubleSide }));
  q3.rotation.x = -Math.PI / 2; q3.geometry.setDrawRange(0, 3); q3.layers.set(1);
  const s3 = shadowScene({ caster: q3 }); s3.box.position.y = 1; s3.s.children.find((o) => o.isDirectionalLight).shadow.camera.layers.enable(1);
  const full = count(draw(s2.s, s2.cam).px, (r) => r < 60), px3 = draw(s3.s, s3.cam).px, half = count(px3, (r) => r < 60);
  assert.ok(half > 50 && half < full * 1.5 && half < 0.75 * (2 / 4) ** 2 * W * H, `drawRange limits the caster (${half} dark px)`);
});

test('skinned and morphed meshes: deformed normals and shadows', () => {
  // a plane skinned to one bone rotated -90° about X must match a plane rotated the same way
  const mk = (skinned) => {
    const s = new THREE.Scene();
    const geo = new THREE.PlaneGeometry(1, 1, 2, 2);
    let mesh;
    if (skinned) {
      const n = geo.attributes.position.count;
      geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(n * 4), 4));
      geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(new Float32Array(n * 4).map((_, i) => (i % 4 === 0 ? 1 : 0)), 4));
      const bone = new THREE.Bone(); mesh = new THREE.SkinnedMesh(geo, new THREE.MeshNormalMaterial());
      mesh.add(bone); mesh.bind(new THREE.Skeleton([bone]));
      bone.rotation.x = -Math.PI / 2; bone.position.y = 0.3;
    } else { mesh = new THREE.Mesh(geo, new THREE.MeshNormalMaterial()); mesh.rotation.x = -Math.PI / 2; mesh.position.y = 0.3; }
    s.add(mesh);
    const cam = persp(); cam.position.set(0, 2, 1.2); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
    return draw(s, cam).px;
  };
  const a = mk(true), b = mk(false);
  let d = 0; for (let i = 0; i < a.length; i++) d += Math.abs(a[i] - b[i]);
  assert.ok(count(b, (r, g, bb) => r + g + bb > 0) > 200);
  assert.ok(d / a.length < 1, `skinned normals match the rigid equivalent (mae ${(d / a.length).toFixed(2)})`);

  // morph target that rotates the normals: (0,0,1) -> (0,1,0) on a flat quad
  const mm = (morph) => {
    const geo = new THREE.PlaneGeometry(1, 1);
    if (morph) {
      geo.morphAttributes.normal = [new THREE.Float32BufferAttribute(new Float32Array(geo.attributes.position.count * 3).map((_, i) => [0, 1, -1][i % 3]), 3)];
      geo.morphTargetsRelative = true;
      geo.morphAttributes.position = [new THREE.Float32BufferAttribute(new Float32Array(geo.attributes.position.count * 3), 3)];
    }
    const mesh = new THREE.Mesh(geo, new THREE.MeshNormalMaterial());
    if (morph) { mesh.updateMorphTargets(); mesh.morphTargetInfluences[0] = 1; }
    const s = new THREE.Scene(); s.add(mesh);
    return at(draw(s, ortho()).px, 32, 32);
  };
  const flat = mm(false), bent = mm(true);
  assert.ok(flat[2] > 200 && bent[1] > 200 && bent[2] < 160, `morph normals applied (${flat} -> ${bent})`);

  // a skinned caster moved by its bone casts where it is, not at its bind pose
  const geo = new THREE.BoxGeometry(1, 0.2, 1), n = geo.attributes.position.count;
  geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(n * 4), 4));
  geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(new Float32Array(n * 4).map((_, i) => (i % 4 === 0 ? 1 : 0)), 4));
  const sm = new THREE.SkinnedMesh(geo, new THREE.MeshLambertMaterial()); const bone = new THREE.Bone(); sm.add(bone); sm.bind(new THREE.Skeleton([bone]));
  bone.position.set(1.2, 0, 0);
  const sc = shadowScene({ caster: sm }); sc.box.position.y = 1; sm.layers.set(1); sc.s.children.find((o) => o.isDirectionalLight).shadow.camera.layers.enable(1);
  const px = draw(sc.s, sc.cam).px, gx = (x) => Math.round((x + 2) / 4 * W);
  assert.ok(at(px, gx(1.2), 32)[0] < 60 && at(px, gx(0), 32)[0] > 200, `shadow follows the bone (${at(px, gx(1.2), 32)} / ${at(px, gx(0), 32)})`);
});

test('orthographic cameras use a constant view direction', () => {
  const s = new THREE.Scene();
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshStandardMaterial({ color: 0x808080, roughness: 0.3, metalness: 0 }));
  s.add(plane); const l = new THREE.DirectionalLight(0xffffff, 2); l.position.set(0.3, 0.2, 1); s.add(l);
  const cam = ortho(); const { px } = draw(s, cam);
  let lo = 255, hi = 0; for (let y = 2; y < H - 2; y++) for (let x = 2; x < W - 2; x++) { const v = at(px, x, y)[0]; lo = Math.min(lo, v); hi = Math.max(hi, v); }
  assert.ok(hi - lo <= 1, `flat plane shades uniformly (${lo}..${hi})`);
});

test('transparent DoubleSide draws back faces first, then front faces', () => {
  // one geometry: a near front-facing red triangle listed first, a far back-facing green one second
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 1, 1, -1, 1, 0, 1, 1, /* back-facing, behind */ -1, -1, -1, 0, 1, -1, 1, -1, -1], 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute([1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0], 3));
  const mk = (forceSinglePass) => { const s = new THREE.Scene(); s.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.5, side: THREE.DoubleSide, forceSinglePass }))); return at(draw(s, ortho()).px, 32, 36); };
  const [r, gg] = mk(false);
  assert.ok(r > gg, `front (red) blends over back (green): ${r} vs ${gg}`);
  const [r1, g1] = mk(true);
  assert.ok(g1 > r1, `forceSinglePass keeps index order: ${r1} vs ${g1}`);
});

test('instancing in the wireframe and transparent paths', () => {
  const s = new THREE.Scene();
  const im = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.6, 0.6), new THREE.MeshBasicMaterial({ wireframe: true }), 2);
  im.setMatrixAt(0, new THREE.Matrix4().makeTranslation(-0.5, 0, 0)); im.setMatrixAt(1, new THREE.Matrix4().makeTranslation(0.5, 0, 0)); s.add(im);
  const { px } = draw(s, ortho());
  const side = (x0, x1) => { let n = 0; for (let y = 0; y < H; y++) for (let x = x0; x < x1; x++) if (at(px, x, y)[0] > 128) n++; return n; };
  assert.ok(side(0, 32) > 20 && side(32, 64) > 20, `both wireframe instances drawn (${side(0, 32)}, ${side(32, 64)})`);

  const s2 = new THREE.Scene();
  const t = new THREE.InstancedMesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.999 }), 1);
  t.setColorAt(0, new THREE.Color(0, 1, 0)); s2.add(t);
  const c = at(draw(s2, ortho()).px, 32, 32);
  assert.ok(c[1] > 250 && c[0] < 5, `transparent instance keeps instanceColor (${c})`);
});

test('fog uses view-space depth and applies to lines and points', () => {
  const s = new THREE.Scene(); s.fog = new THREE.Fog(0x000000, 1, 9);
  const wall = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshBasicMaterial({ color: 0xffffff })); wall.position.z = -5; s.add(wall);
  const cam = persp(90); cam.position.set(0, 0, 0); cam.lookAt(0, 0, -1); cam.updateMatrixWorld();
  const { px } = draw(s, cam);
  const c = at(px, 32, 32)[0], e = at(px, 1, 32)[0];
  assert.ok(Math.abs(c - e) <= 1, `fog constant across a plane facing the camera (${c} vs ${e})`);
  const t = (5 - 1) / 8, want = 1 - t * t * (3 - 2 * t); // three: smoothstep(near, far, depth)
  assert.ok(Math.abs(lin(c) - want) < 0.02, `range fog is smoothstep (${lin(c).toFixed(3)} vs ${want.toFixed(3)})`);
  const s2 = new THREE.Scene(); s2.fog = new THREE.Fog(0x000000, 1, 2);
  s2.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-5, 0, -5), new THREE.Vector3(5, 0, -5)]), new THREE.LineBasicMaterial()));
  s2.add(new THREE.Points(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 2, -5)]), new THREE.PointsMaterial()));
  const p2 = draw(s2, cam).px;
  assert.equal(count(p2, (r) => r > 10), 0, 'lines and points beyond fog.far are fully fogged');
});

test('point light falloff is 1 / max(d^decay, 0.01) and clearcoat sees point lights', () => {
  const s = new THREE.Scene();
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshLambertMaterial({ color: 0xffffff })); s.add(plane);
  const p = new THREE.PointLight(0xffffff, 0.01, 0, 2); p.position.set(0, 0, 0.05); s.add(p);
  // pixel (32, 32) centre is 1/64 off the axis in x and y: d² = 0.0025 + 2/64², below the 0.01 clamp
  const d = Math.sqrt(0.05 ** 2 + 2 / 64 ** 2), v = lin(at(draw(s, ortho()).px, 32, 32)[0]), want = 0.01 * 100 / Math.PI * (0.05 / d);
  assert.ok(Math.abs(v - want) < 0.02, `irradiance close to the light (${v.toFixed(3)} vs ${want.toFixed(3)})`);

  const cc = (clearcoat) => {
    const s2 = new THREE.Scene();
    s2.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshPhysicalMaterial({ color: 0x000000, roughness: 1, clearcoat, clearcoatRoughness: 0.1 })));
    const pl = new THREE.PointLight(0xffffff, 3, 0, 2); pl.position.set(0, 0, 1); s2.add(pl);
    return at(draw(s2, ortho()).px, 32, 32)[0];
  };
  assert.ok(cc(1) > cc(0) + 40, `clearcoat highlight from a point light (${cc(0)} -> ${cc(1)})`);
});

test('texture formats and types', () => {
  const one = (data, format, type, colorSpace) => {
    const t = new THREE.DataTexture(data, 1, 1, format, type); if (colorSpace) t.colorSpace = colorSpace; t.needsUpdate = true;
    const o = new Float32Array(4); getSampler(t).sample(0.5, 0.5, 0, o, 0); return [...o].map((x) => +x.toFixed(4));
  };
  assert.deepEqual(one(new Uint8Array([255]), THREE.RedFormat, THREE.UnsignedByteType), [1, 0, 0, 1]);
  assert.deepEqual(one(new Uint8Array([255, 51]), THREE.RGFormat, THREE.UnsignedByteType), [1, 0.2, 0, 1]);
  assert.deepEqual(one(new Uint16Array([65535, 0, 32768, 65535]), THREE.RGBAFormat, THREE.UnsignedShortType), [1, 0, 0.5, 1]);
  assert.deepEqual(one(new Uint16Array([0x3c00, 0x3800, 0, 0x3c00]), THREE.RGBAFormat, THREE.HalfFloatType), [1, 0.5, 0, 1]);
  assert.deepEqual(one(new Float32Array([2, 0.5]), THREE.RGFormat, THREE.FloatType), [2, 0.5, 0, 1]);
});

test('tone mapping: agx implemented, unknown names throw', () => {
  const s = new THREE.Scene(); s.background = new THREE.Color(0.18, 0.18, 0.18);
  const r = createHQRenderer({ width: 4, height: 4, toneMapping: 'agx' });
  const v = r.render(s, ortho())[0];
  assert.ok(v > 90 && v < 150, `agx maps 18% grey to a mid tone (${v})`);
  assert.throws(() => createHQRenderer({ width: 4, height: 4, toneMapping: 'filmic' }), /unknown toneMapping/);
});

test('MeshDepthMaterial: 1 - window depth from the camera near/far', () => {
  const s = new THREE.Scene(); const m = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshDepthMaterial()); m.position.z = -1; s.add(m);
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 11); cam.position.z = 5; cam.updateMatrixWorld();
  const v = lin(at(draw(s, cam).px, 32, 32)[0]), want = 1 - (6 - 1) / 10; // ortho: linear depth
  assert.ok(Math.abs(v - want) < 0.01, `depth ${v.toFixed(3)} vs ${want}`);
});

test('transparent alphaTest and array materials without groups', () => {
  const d = new Uint8Array(2 * 1 * 4); d.set([255, 255, 255, 0, 255, 255, 255, 255]);
  const map = new THREE.DataTexture(d, 2, 1); map.magFilter = map.minFilter = THREE.NearestFilter; map.needsUpdate = true;
  const s = new THREE.Scene(); s.background = new THREE.Color(0, 0, 1);
  s.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ color: 0xff0000, map, transparent: true, opacity: 0.9, alphaTest: 0.5 })));
  const { px } = draw(s, ortho());
  assert.deepEqual(at(px, 10, 32), [0, 0, 255], 'cut pixels discarded');
  assert.ok(at(px, 50, 32)[0] > 200, 'kept pixels drawn');

  const s2 = new THREE.Scene(); s2.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), [new THREE.MeshBasicMaterial()]));
  assert.equal(count(draw(s2, ortho()).px, (r) => r > 0), 0, 'no groups: nothing drawn, as three');
});

test('BatchedMesh: per-instance matrices, geometry ranges, visibility and colours', () => {
  const box = new THREE.BoxGeometry(0.5, 0.5, 0.5), sph = new THREE.SphereGeometry(0.3, 12, 8);
  const bm = new THREE.BatchedMesh(4, 2000, 6000, new THREE.MeshBasicMaterial());
  const gb = bm.addGeometry(box), gs = bm.addGeometry(sph);
  const put = (g, x, y, c) => { const id = bm.addInstance(g); bm.setMatrixAt(id, new THREE.Matrix4().makeTranslation(x, y, 0)); bm.setColorAt(id, new THREE.Color(c)); return id; };
  put(gb, -0.5, 0.5, 0xff0000); put(gs, 0.5, 0.5, 0x00ff00); const hidden = put(gb, -0.5, -0.5, 0x0000ff); put(gs, 50, 0, 0xffffff);
  bm.setVisibleAt(hidden, false);
  const s = new THREE.Scene(); s.add(bm);
  const { px, r } = draw(s, ortho());
  const px01 = (x, y) => at(px, Math.round((x + 1) / 2 * W), Math.round((1 - y) / 2 * H));
  assert.deepEqual(px01(-0.5, 0.5), [255, 0, 0], 'box instance, red');
  assert.deepEqual(px01(0.5, 0.5), [0, 255, 0], 'sphere instance, green');
  assert.deepEqual(px01(-0.5, -0.5), [0, 0, 0], 'hidden instance not drawn');
  assert.deepEqual(px01(0.73, 0.73), [0, 0, 0], 'sphere range only (a box corner would cover this)');
  assert.equal(r.stats.culled, 1, 'off-screen instance culled');
});

test('shadow maps are reused for unchanged frames and rebuilt when a caster moves', () => {
  const sc = shadowScene(); const sun = sc.s.children.find((o) => o.isDirectionalLight); sun.position.set(2, 5, 0);
  const r = createHQRenderer({ width: W, height: H, toneMapping: 'none' });
  const sx = Math.round((-0.7 + 2) / 4 * W);
  r.render(sc.s, sc.cam); assert.equal(r.stats.shadowMaps, 1);
  const a = at(new Uint8Array(r.render(sc.s, sc.cam)), sx, 32); assert.equal(r.stats.shadowMaps, 0, 'second identical frame reuses the map');
  sc.box.position.x = 1.5; // shadow moves away from the sample point
  const b = at(new Uint8Array(r.render(sc.s, sc.cam)), sx, 32); assert.equal(r.stats.shadowMaps, 1, 'moved caster rebuilds the map');
  assert.ok(a[0] < 60 && b[0] > 200, `shadow follows the caster (${a} -> ${b})`);
});
