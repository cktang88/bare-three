// "Hard" scene: the features that separate a real GPU shader path from a CPU approximation.
//   - 5x5 PBR spheres sweeping metalness (x) and roughness (z) under an HDR equirect environment (IBL)
//   - mirror ball (metalness 1, roughness 0): pure environment reflection
//   - glass torus knot (MeshPhysicalMaterial transmission + ior + clearcoat)
//   - textured ground (procedural checker + noise DataTexture, repeat wrapping, mipmaps)
//   - directional light with shadows, coloured point light, spot light
//   - TSL raymarched SDF blob inside a cube (only when TSL is available: three/webgpu)
// ~95k vertices. 3 frames: the sun and point light move, the knot turns.
export default async (THREE, TSL) => {
  const scene = new THREE.Scene();

  // HDR sky: gradient + bright sun disc, float RGBA, equirect mapping
  const EW = 256, EH = 128, env = new Float32Array(EW * EH * 4);
  const sun = new THREE.Vector3(0.5, 0.6, 0.3).normalize();
  for (let y = 0; y < EH; y++) for (let x = 0; x < EW; x++) {
    const phi = (x / EW) * Math.PI * 2, th = (y / EH) * Math.PI;
    const d = new THREE.Vector3(-Math.cos(phi) * Math.sin(th), Math.cos(th), Math.sin(phi) * Math.sin(th));
    const up = Math.max(0, d.y), dn = Math.max(0, -d.y);
    let r = 0.25 + 0.35 * up, g = 0.32 + 0.45 * up, b = 0.45 + 0.75 * up;
    r = r * (1 - dn) + 0.18 * dn; g = g * (1 - dn) + 0.14 * dn; b = b * (1 - dn) + 0.1 * dn;
    const s = Math.max(0, d.dot(sun)), disc = s > 0.995 ? 60 : Math.pow(s, 64) * 3;
    const i = (y * EW + x) * 4; env[i] = r + disc; env[i + 1] = g + disc * 0.92; env[i + 2] = b + disc * 0.8; env[i + 3] = 1;
  }
  const envTex = new THREE.DataTexture(env, EW, EH, THREE.RGBAFormat, THREE.FloatType);
  envTex.mapping = THREE.EquirectangularReflectionMapping; envTex.colorSpace = THREE.LinearSRGBColorSpace;
  envTex.magFilter = THREE.LinearFilter; envTex.minFilter = THREE.LinearFilter; envTex.needsUpdate = true;
  scene.environment = envTex;
  scene.background = envTex;

  // ground: checker + value noise, sRGB, repeating
  const TW = 256, tex = new Uint8Array(TW * TW * 4);
  for (let y = 0; y < TW; y++) for (let x = 0; x < TW; x++) {
    const c = ((x >> 5) + (y >> 5)) & 1, n = (Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1;
    const v = (c ? 170 : 95) + Math.abs(n) * 30, i = (y * TW + x) * 4;
    tex[i] = v; tex[i + 1] = v * 0.92; tex[i + 2] = v * 0.8; tex[i + 3] = 255;
  }
  const groundTex = new THREE.DataTexture(tex, TW, TW, THREE.RGBAFormat);
  groundTex.colorSpace = THREE.SRGBColorSpace; groundTex.wrapS = groundTex.wrapT = THREE.RepeatWrapping; groundTex.repeat.set(4, 4);
  groundTex.magFilter = THREE.LinearFilter; groundTex.minFilter = THREE.LinearMipmapLinearFilter; groundTex.generateMipmaps = true; groundTex.needsUpdate = true;
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(30, 30, 1, 1), new THREE.MeshStandardMaterial({ map: groundTex, roughness: 0.85 }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);

  // PBR sphere grid
  const sg = new THREE.SphereGeometry(0.45, 48, 24);
  for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
    const m = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({ color: new THREE.Color().setHSL(0.08 + j * 0.02, 0.7, 0.55), metalness: i / 4, roughness: 0.05 + (j / 4) * 0.9 }));
    m.position.set((i - 2) * 1.1 - 1.5, 0.45, (j - 2) * 1.1); m.castShadow = true; scene.add(m);
  }
  // mirror ball
  const mirror = new THREE.Mesh(new THREE.IcosahedronGeometry(0.9, 24), new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0 }));
  mirror.position.set(2.6, 0.9, -1.4); mirror.castShadow = true; scene.add(mirror);
  // glass knot
  const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.55, 0.18, 200, 24),
    new THREE.MeshPhysicalMaterial({ color: 0xffffff, metalness: 0, roughness: 0.05, transmission: 1, ior: 1.5, thickness: 0.6, clearcoat: 1 }));
  knot.position.set(2.6, 1.0, 1.3); knot.castShadow = true; scene.add(knot);

  // raymarched SDF blob (TSL): three spheres smooth-unioned, marched inside a cube
  if (TSL && THREE.MeshBasicNodeMaterial) {
    const { Fn, vec3, vec4, float, Loop, If, Break, Discard, positionWorld, cameraPosition, normalize, length, max, clamp, mix, dot, pow, uniform } = TSL;
    const centre = uniform(new THREE.Vector3(-1.5, 2.4, -3.2));
    const phase = uniform(0);
    const smin = (a, b, k) => { const h = clamp(float(0.5).add(b.sub(a).mul(0.5).div(k)), 0, 1); return mix(b, a, h).sub(k.mul(h).mul(float(1).sub(h))); };
    const sdf = Fn(([p]) => {
      const q = p.sub(centre);
      const a = length(q.sub(vec3(phase.sin().mul(0.3).add(0.3), 0, 0))).sub(0.32);
      const b = length(q.add(vec3(0.3, 0, 0))).sub(0.28);
      const c = length(q.sub(vec3(0, phase.cos().mul(0.2).add(0.25), 0.1))).sub(0.22);
      return smin(smin(a, b, float(0.25)), c, float(0.25));
    });
    const mat = new THREE.MeshBasicNodeMaterial();
    mat.colorNode = Fn(() => {
      const rd = normalize(positionWorld.sub(cameraPosition)).toVar();
      const ro = positionWorld.toVar();
      const t = float(0).toVar(), hit = float(0).toVar();
      Loop(80, () => {
        const d = sdf(ro.add(rd.mul(t)));
        If(d.lessThan(0.001), () => { hit.assign(1); Break(); });
        t.addAssign(d);
        If(t.greaterThan(2.5), () => { Break(); });
      });
      If(hit.lessThan(0.5), () => { Discard(); });
      const p = ro.add(rd.mul(t)).toVar();
      const e = float(0.002);
      const n = normalize(vec3(
        sdf(p.add(vec3(e, 0, 0))).sub(sdf(p.sub(vec3(e, 0, 0)))),
        sdf(p.add(vec3(0, e, 0))).sub(sdf(p.sub(vec3(0, e, 0)))),
        sdf(p.add(vec3(0, 0, e))).sub(sdf(p.sub(vec3(0, 0, e))))));
      const l = normalize(vec3(0.5, 0.6, 0.3));
      const diff = max(dot(n, l), 0);
      const rim = pow(float(1).sub(max(dot(n, rd.negate()), 0)), 3);
      return vec4(vec3(0.95, 0.35, 0.65).mul(diff.mul(0.85).add(0.15)).add(vec3(0.4, 0.7, 1.0).mul(rim)), 1);
    })();
    const box = new THREE.Mesh(new THREE.BoxGeometry(1.6, 1.4, 1.4), mat);
    box.position.copy(centre.value); scene.add(box);
    scene.userData.phase = phase;
  }

  // lights
  const dir = new THREE.DirectionalLight(0xfff2e0, 2.5); dir.position.set(6, 8, 4); dir.castShadow = true;
  dir.shadow.mapSize.set(1024, 1024); Object.assign(dir.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 0.5, far: 30 });
  scene.add(dir);
  const pt = new THREE.PointLight(0x40a0ff, 6, 8, 2); pt.position.set(0, 1.6, 2.6); scene.add(pt);
  const spot = new THREE.SpotLight(0xff7040, 30, 14, 0.35, 0.4, 2); spot.position.set(-5, 6, 3); spot.target.position.set(-1.5, 0, 0); scene.add(spot, spot.target);

  const camera = new THREE.PerspectiveCamera(42, 4 / 3, 0.1, 100);
  camera.position.set(4.5, 5.2, 8.5); camera.lookAt(0.2, 0.6, -0.4);
  let verts = 0; scene.traverse((o) => { if (o.isMesh) verts += o.geometry.attributes.position.count; });
  scene.userData.vertices = verts;
  const frames = [0, 1, 2].map((t) => ({ t, before: () => {
    dir.position.set(6 * Math.cos(t * 0.5), 8, 4 + t);
    pt.position.x = -1 + t * 1.2;
    knot.rotation.set(t * 0.4, t * 0.7, 0);
    if (scene.userData.phase) scene.userData.phase.value = t * 1.3;
  } }));
  return { scene, camera, frames, options: { shadows: true } };
};
