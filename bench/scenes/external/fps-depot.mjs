// A real game scene: the "Ironline Depot" map of github.com/cktang88/3d-fps (three r186 + WebGLRenderer,
// 125 static batches, ~170k triangles in view, 60 GLB models, 127 WebP textures, an HDR sky, a shadowed sun,
// fog and dozens of onBeforeCompile shader patches). Built in Node with the game's own Level/Materials code,
// the same way its QA fixture (tools/qa/depot_fixture.mjs) does, but with real textures decoded on the CPU.
//
//   git clone https://github.com/cktang88/3d-fps && (cd 3d-fps && npm ci --ignore-scripts)
//   FPS_REPO=$PWD/3d-fps node bin/shot.mjs bench/scenes/external/fps-depot.mjs out.png 960 540 --root=$PWD/3d-fps
//
// --root makes bare-three hand the scene the game's own copy of three (one three instance for game code and
// renderer). Env: FPS_REPO (checkout), FPS_MAP (depot | orchard | keel | caldera | saffron | tideway),
// FPS_VIEWS (comma list of view names from src/world/MapViews.js; default: the first two), FPS_TEXTURES=0 (skip
// decoding textures: flat colours, ~3x faster load).
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { installNodeImages } from '../../../src/node-images.mjs';

export default async (THREE) => {
  const repo = path.resolve(process.env.FPS_REPO ?? '/home/user/cktang88/3d-fps');
  const mapId = process.env.FPS_MAP ?? 'depot';
  const src = (p) => import(pathToFileURL(path.join(repo, p)).href);
  const require = createRequire(path.join(repo, 'package.json'));
  const textures = process.env.FPS_TEXTURES !== '0';
  // createImageBitmap / ImageBitmapLoader / TextureLoader for Node: decode PNG/JPEG/WebP/AVIF on the CPU.
  // sharp loads only when a texture is actually decoded (the wasm backend never does)
  installNodeImages(THREE, { loadSharp: () => { try { return require('sharp'); } catch { return null; } }, blank: !textures, base: path.join(repo, 'public') });
  globalThis.self = globalThis;
  // Canvas-2D generated textures (signage, decals) stay blank: there is no canvas in Node.
  const ctx = new Proxy({ createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), createRadialGradient: () => ({ addColorStop() {} }), createLinearGradient: () => ({ addColorStop() {} }), measureText: () => ({ width: 0 }) }, { get: (o, k) => o[k] ?? (() => {}) });
  globalThis.document ??= { createElement: () => ({ getContext: () => ctx, style: {} }), createElementNS: () => ({ getContext: () => ctx, style: {} }) };

  const [{ Assets }, { Physics }, { lodReady }, { Level }, { Materials }, { views, cameraPose }] = await Promise.all([
    src('src/core/Assets.js'), src('src/core/Physics.js'), src('src/render/Lod.js'), src('src/world/Level.js'),
    src('src/world/Materials.js'), src('src/world/MapViews.js'),
  ]);
  const assets = new Assets({ capabilities: { getMaxAnisotropy: () => 1 } });
  // the game fetches 'assets/...' relative to the page: read the files instead
  const file = (p) => { const b = fs.readFileSync(path.join(repo, 'public', p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
  assets.gltf.loadAsync = async (p) => assets.gltf.parseAsync(file(p), '');
  assets.tex.loadAsync = async (p) => globalThis.__bareThreeLoadTexture(path.join(repo, 'public', p));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(67.67, 16 / 9, 0.05, 1500);
  const renderer = { scene, camera, capabilities: { getMaxAnisotropy: () => 1 } };
  const game = { mapId, assets, renderer, physics: await Physics.create(), settings: { quality: 2 } };
  const materials = game.materials = new Materials(assets);
  const level = game.level = new Level(game, materials);
  await Promise.all([level.loadProps(assets), materials.load(), lodReady]);
  level.build();
  level.placeProps();

  // Sky, sun, IBL and fog: the game's own setupEnvironment needs a WebGL renderer for its PMREM filtering, so
  // mirror its daylight setup (Level.setupEnvironment) with the same HDR, sun, hemisphere light and fog.
  const { HDRLoader } = await import(pathToFileURL(require.resolve('three/addons/loaders/HDRLoader.js')).href);
  const hdrPath = mapId === 'tideway' ? 'hdr/bambanani_sunset_2k.hdr' : 'hdr/kloofendal_48d_partly_cloudy_puresky_2k.hdr';
  const hdr = new HDRLoader().parse(file('assets/' + hdrPath));
  const env = new THREE.DataTexture(hdr.data, hdr.width, hdr.height, THREE.RGBAFormat, hdr.type);
  env.mapping = THREE.EquirectangularReflectionMapping; env.colorSpace = THREE.LinearSRGBColorSpace;
  env.flipY = true; env.magFilter = THREE.LinearFilter; env.minFilter = THREE.LinearFilter; env.generateMipmaps = false; env.needsUpdate = true;
  scene.environment = env; scene.background = env;
  const phi = Math.atan2(0.89, -0.45);   // the game's sun azimuth (south-south-west)
  scene.environmentRotation.y = scene.backgroundRotation.y = -phi;
  const daylight = mapId === 'saffron' || mapId === 'orchard';
  scene.environmentIntensity = daylight ? 0.6 : 0.42;
  const el = (daylight ? 47 : mapId === 'caldera' ? 35 : 14) * Math.PI / 180;
  const sunDir = new THREE.Vector3(Math.cos(phi) * Math.cos(el), Math.sin(el), Math.sin(phi) * Math.cos(el)).normalize();
  const sun = new THREE.DirectionalLight(new THREE.Color(1.0, 0.68, 0.42), 3.8);
  if (daylight) { sun.color.setRGB(1, 0.83, 0.62); sun.intensity = 4.2; }
  sun.position.copy(sunDir).multiplyScalar(160); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -90, right: 90, top: 90, bottom: -90, near: 1, far: 400 });
  sun.shadow.camera.updateProjectionMatrix(); sun.shadow.bias = -0.0002; sun.shadow.normalBias = 0.02;
  scene.add(sun, sun.target);
  scene.add(new THREE.HemisphereLight(0x8fa2bd, 0x4a3a2c, mapId === 'depot' ? 0.18 : 0.62));
  scene.fog = new THREE.FogExp2(new THREE.Color(0.2, 0.22, 0.26), mapId === 'depot' ? 0.0031 : 0.006);
  scene.add(level.group ?? new THREE.Group());
  scene.traverse((o) => { if (o.isMesh) { o.castShadow ??= true; o.receiveShadow = true; } });

  const want = (process.env.FPS_VIEWS ?? '').split(',').filter(Boolean);
  // depot has no entry in MapViews: use the camera spots of the game's static_batch QA test
  const depot = [['yard', 0, 0, 20, -6.1, 2.0, 0.6], ['hall', 2, 0, -8, -2.45, 2.25, 0.95]];
  const list = (views[mapId] ?? depot).filter((v, i) => (want.length ? want.includes(v[0]) : i < 2));
  // The game never renders its ~25-100 point lights at once: render/LightPool.js copies the 8 most relevant lit
  // lights in or near the view into 8 physical lights each frame (and the shader loop stays 8 long). Do the same
  // selection here (FPS_LIGHTS=<n>, or all): with all 97 lights of tideway, every WebGPU pipeline is ~4x bigger and
  // dawn's first frame takes 60 s instead of ~10 s. (The game's baked-lamp encoding needs its WebGL shader patches,
  // so lamps keep their plain values here.)
  const poolN = process.env.FPS_LIGHTS === 'all' ? Infinity : +(process.env.FPS_LIGHTS ?? 8);
  const logical = []; scene.traverse((o) => { if (o.isPointLight) logical.push(o); });
  const pool = [];
  if (poolN < logical.length) {
    // fixed physical lights, as the game's pool: the light set (and so every shader) is the same for every view
    for (let i = 0; i < poolN; i++) { const l = new THREE.PointLight(0xffffff, 0, 1, 2); l.castShadow = false; scene.add(l); pool.push(l); }
  }
  const fr = new THREE.Frustum(), m4 = new THREE.Matrix4(), sph = new THREE.Sphere(), wp = new THREE.Vector3();
  const visibleChain = (o) => { for (let p = o.parent; p; p = p.parent) if (!p.visible) return false; return true; };
  function selectLights() {
    if (!pool.length) return;
    fr.setFromProjectionMatrix(m4.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    const cands = [];
    for (const l of logical) {
      l.visible = true;
      if (!(l.intensity > 0) || !visibleChain(l)) continue;
      const p = l.getWorldPosition(wp).clone(), range = l.distance > 0 ? l.distance : 1e4;
      if (!fr.intersectsSphere(sph.set(p, range + 2))) continue;
      const d = p.distanceTo(camera.position);
      if (l.distance > 0 && d > range + 40) continue;
      cands.push({ l, p, score: Math.max(0, d - range * 0.5) - Math.min(30, l.intensity) * 0.05 });
    }
    for (const l of logical) l.visible = false;
    cands.sort((a, b) => a.score - b.score);
    pool.forEach((L, i) => {
      const c = cands[i];
      if (!c) { L.intensity = 0; return; }
      L.color.copy(c.l.color); L.intensity = c.l.intensity; L.distance = c.l.distance; L.decay = c.l.decay; L.position.copy(c.p);
    });
    scene.updateMatrixWorld();
  }
  const frames = list.map((v) => ({
    t: v[0],
    before() {
      const p = cameraPose(v);
      camera.position.set(p.pos[0], p.pos[1] + 1.65, p.pos[2]);
      camera.rotation.set(p.pitch, p.yaw, 0, 'YXZ');
      camera.updateMatrixWorld();
      selectLights();
    },
  }));
  return { scene, camera, frames, options: { shadows: true } };
};
