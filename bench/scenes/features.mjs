// Feature matrix scene: one labelled cell per three.js feature, laid out on a 6x4 grid, so a single render shows
// what each backend supports. Works with core three or three/webgpu (no TSL nodes here; see hard.mjs for TSL).
// Cells (row-major, front-left first):
//  0 MeshStandard + map          1 alphaTest cutout          2 transparent opacity .5     3 vertexColors
//  4 InstancedMesh+instanceColor 5 SkinnedMesh (bent)         6 morph target (inflated)    7 flatShading
//  8 DoubleSide plane (back)     9 MeshLambert               10 MeshPhong (shiny)         11 MeshToon
// 12 MeshNormalMaterial         13 MeshMatcap               14 emissive                  15 normalMap (bumps)
// 16 wireframe                  17 Points (size 6)           18 LineSegments (helpers)   19 MeshPhysical clearcoat
// 20 metal + roughnessMap       21 aoMap                     22 Sprite (unsupported)     23 BackSide sphere
// Lights: hemisphere + directional (shadows) + red point + blue spot. Exp2 fog. Grid + axes helpers.
export default async (THREE) => {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x30343c);
  scene.fog = new THREE.FogExp2(0x30343c, 0.018);
  const tex = (n, f, srgb = true) => {
    const d = new Uint8Array(n * n * 4);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const c = f(x / n, y / n); const i = (y * n + x) * 4; d[i] = c[0]; d[i + 1] = c[1]; d[i + 2] = c[2]; d[i + 3] = c[3] ?? 255; }
    const t = new THREE.DataTexture(d, n, n); t.needsUpdate = true; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true;
    return t;
  };
  const checker = tex(64, (u, v) => ((Math.floor(u * 8) + Math.floor(v * 8)) & 1 ? [230, 200, 80] : [60, 90, 200]));
  const leaf = tex(64, (u, v) => { const d = Math.hypot(u - 0.5, v - 0.5); return [60, 180, 70, d < 0.45 && Math.sin(Math.atan2(v - 0.5, u - 0.5) * 5) * 0.12 + 0.35 > d ? 255 : 0]; });
  const bumps = tex(64, (u, v) => { const x = Math.sin(u * Math.PI * 8), y = Math.sin(v * Math.PI * 8); return [128 + 100 * Math.cos(u * Math.PI * 8) * 0.5, 128 + 100 * Math.cos(v * Math.PI * 8) * 0.5, 230 - Math.abs(x * y) * 40]; }, false);
  const roughMap = tex(64, (u) => [0, u < 0.5 ? 30 : 230, 0], false);
  const aoMap = tex(64, (u, v) => { const k = Math.min(1, Math.hypot(u - 0.5, v - 0.5) * 2.4); return [255 * (0.25 + 0.75 * (1 - k * k)), 0, 0]; }, false);
  const matcap = tex(64, (u, v) => { const x = u * 2 - 1, y = v * 2 - 1, z = Math.sqrt(Math.max(0, 1 - x * x - y * y)); const l = Math.max(0, x * -0.4 + y * 0.6 + z * 0.7); return [40 + 200 * l, 60 + 120 * l, 90 + 160 * l ** 4]; });

  const cell = (i) => new THREE.Vector3((i % 6 - 2.5) * 2.2, 0, (Math.floor(i / 6) - 1.5) * 2.2);
  const add = (i, obj, y = 0.6) => { obj.position.copy(cell(i)).setY(y); obj.castShadow = true; obj.receiveShadow = true; scene.add(obj); return obj; };
  const ball = new THREE.SphereGeometry(0.6, 32, 16), box = new THREE.BoxGeometry(1, 1, 1);
  const std = (o) => new THREE.MeshStandardMaterial({ roughness: 0.5, ...o });

  add(0, new THREE.Mesh(ball, std({ map: checker })));
  add(1, new THREE.Mesh(new THREE.PlaneGeometry(1.2, 1.2), std({ map: leaf, alphaTest: 0.5, side: THREE.DoubleSide })), 0.7).rotation.y = 0.4;
  add(2, new THREE.Mesh(ball, std({ color: 0x40c0ff, transparent: true, opacity: 0.5 })));
  { const g = new THREE.BoxGeometry(1, 1, 1).toNonIndexed(); const c = []; for (let i = 0; i < g.attributes.position.count; i++) c.push(...new THREE.Color().setHSL(i / g.attributes.position.count, 0.8, 0.5).toArray()); g.setAttribute('color', new THREE.Float32BufferAttribute(c, 3)); add(3, new THREE.Mesh(g, std({ vertexColors: true }))).rotation.set(0.5, 0.6, 0); }
  { const im = new THREE.InstancedMesh(new THREE.BoxGeometry(0.35, 0.35, 0.35), std({}), 9); const m = new THREE.Matrix4();
    for (let k = 0; k < 9; k++) { m.makeTranslation((k % 3 - 1) * 0.45, (Math.floor(k / 3)) * 0.45 - 0.3, 0); im.setMatrixAt(k, m); im.setColorAt(k, new THREE.Color().setHSL(k / 9, 0.9, 0.55)); }
    add(4, im, 0.5); }
  { // SkinnedMesh: a column bent by its upper bone
    const g = new THREE.CylinderGeometry(0.25, 0.25, 1.4, 12, 8, false); g.translate(0, 0.7, 0);
    const idx = [], wt = []; const p = g.attributes.position; for (let i = 0; i < p.count; i++) { const t = Math.min(1, Math.max(0, (p.getY(i) - 0.5) / 0.4)); idx.push(0, 1, 0, 0); wt.push(1 - t, t, 0, 0); }
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(idx, 4)); g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(wt, 4));
    const b0 = new THREE.Bone(), b1 = new THREE.Bone(); b1.position.y = 0.7; b0.add(b1);
    const sm = new THREE.SkinnedMesh(g, std({ color: 0xff9050 })); sm.add(b0); sm.bind(new THREE.Skeleton([b0, b1]));
    b1.rotation.z = 0.9; add(5, sm, 0); sm.updateMatrixWorld(true); }
  { const g = new THREE.BoxGeometry(1, 1, 1, 6, 6, 6); const p = g.attributes.position, t = [];
    for (let i = 0; i < p.count; i++) { const v = new THREE.Vector3().fromBufferAttribute(p, i).normalize().multiplyScalar(0.75); t.push(v.x, v.y, v.z); }
    g.morphAttributes.position = [new THREE.Float32BufferAttribute(t, 3)];
    const mm = new THREE.Mesh(g, std({ color: 0xa0e070 })); mm.morphTargetInfluences = [0.85]; add(6, mm); }
  add(7, new THREE.Mesh(new THREE.IcosahedronGeometry(0.65, 1), std({ color: 0xe0e0e0, flatShading: true })));
  add(8, new THREE.Mesh(new THREE.PlaneGeometry(1.2, 1.2), std({ color: 0xff60a0, side: THREE.DoubleSide })), 0.7).rotation.y = Math.PI * 0.85; // we see its back
  add(9, new THREE.Mesh(ball, new THREE.MeshLambertMaterial({ color: 0xd0a070 })));
  add(10, new THREE.Mesh(ball, new THREE.MeshPhongMaterial({ color: 0x3060d0, shininess: 80, specular: 0xffffff })));
  add(11, new THREE.Mesh(new THREE.TorusKnotGeometry(0.35, 0.12, 64, 8), new THREE.MeshToonMaterial({ color: 0x60d0a0 })));
  add(12, new THREE.Mesh(new THREE.TorusKnotGeometry(0.35, 0.12, 64, 8), new THREE.MeshNormalMaterial()));
  add(13, new THREE.Mesh(ball, new THREE.MeshMatcapMaterial({ matcap })));
  add(14, new THREE.Mesh(ball, std({ color: 0x202020, emissive: 0xff6010, emissiveIntensity: 2 })));
  add(15, new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.1, 1.1), std({ color: 0xc0c0c0, normalMap: bumps, normalScale: new THREE.Vector2(1.5, 1.5) }))).rotation.y = 0.5;
  add(16, new THREE.Mesh(new THREE.IcosahedronGeometry(0.65, 1), new THREE.MeshBasicMaterial({ color: 0x80ff80, wireframe: true })));
  { const g = new THREE.BufferGeometry(), v = []; for (let k = 0; k < 120; k++) { const a = k * 2.4, r = Math.sqrt(k / 120) * 0.7; v.push(Math.cos(a) * r, Math.sin(k) * 0.3, Math.sin(a) * r); }
    g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); add(17, new THREE.Points(g, new THREE.PointsMaterial({ color: 0xffe080, size: 6, sizeAttenuation: false }))); }
  { const ax = new THREE.AxesHelper(0.9); ax.position.copy(cell(18)).setY(0.05); scene.add(ax); const bh = new THREE.BoxHelper(new THREE.Mesh(box)); bh.position.copy(cell(18)).setY(0.5); scene.add(bh); }
  add(19, new THREE.Mesh(ball, new THREE.MeshPhysicalMaterial({ color: 0x902020, roughness: 0.6, clearcoat: 1, clearcoatRoughness: 0.05 })));
  add(20, new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.1, 1.1), std({ color: 0xd0d0d0, metalness: 1, roughnessMap: roughMap, roughness: 1 }))).rotation.y = 0.6;
  { const g = new THREE.PlaneGeometry(1.3, 1.3); g.setAttribute('uv1', g.attributes.uv); const m = add(21, new THREE.Mesh(g, std({ color: 0xffffff, aoMap, aoMapIntensity: 1 })), 0.02); m.rotation.x = -Math.PI / 2; }
  { const s = new THREE.Sprite(new THREE.SpriteMaterial({ color: 0xff00ff })); s.position.copy(cell(22)).setY(0.6); scene.add(s); }
  add(23, new THREE.Mesh(ball, std({ color: 0x60a0ff, side: THREE.BackSide })));

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(16, 12), std({ color: 0x707070, roughness: 0.9 }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
  const grid = new THREE.GridHelper(16, 16, 0x8090a0, 0x505860); grid.position.y = 0.005; scene.add(grid);

  scene.add(new THREE.HemisphereLight(0xcfe0ff, 0x403028, 1.0));
  const sun = new THREE.DirectionalLight(0xfff0e0, 2.2); sun.position.set(5, 9, 6); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9 }); scene.add(sun);
  const pt = new THREE.PointLight(0xff3020, 8, 6, 2); pt.position.copy(cell(9)).setY(1.8); scene.add(pt);
  const sp = new THREE.SpotLight(0x3080ff, 25, 9, 0.4, 0.3, 2); sp.position.copy(cell(15)).add(new THREE.Vector3(0, 3.5, 1)); sp.target.position.copy(cell(15)); scene.add(sp, sp.target);

  const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.1, 100);
  camera.position.set(0, 9.5, 11.5); camera.lookAt(0, 0, 0.3);
  return { scene, camera, options: { shadows: true } };
};
