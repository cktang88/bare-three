// 24 ranged point lights (above the 16 that switch dawn to DynamicLighting) plus everything that reaches a material
// through builder.context.materialLightings: an environment map, a light map. Also a hemisphere light, a shadowed
// sun (not batchable), fog and physical materials. Dawn must render it the same with and without DynamicLighting.
export default async (THREE) => {
  const scene = new THREE.Scene();
  const w = 64, h = 32, env = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = (y * w + x) * 4, t = y / h; env.set([0.5 + t, 0.6 + 0.5 * t, 1, 1], i); }
  const envTex = new THREE.DataTexture(env, w, h, THREE.RGBAFormat, THREE.FloatType);
  envTex.mapping = THREE.EquirectangularReflectionMapping; envTex.needsUpdate = true;
  scene.environment = envTex;
  const lm = new Uint8Array(16 * 16 * 4); for (let i = 0; i < 256; i++) lm.set([i % 16 < 8 ? 255 : 60, 200, 120, 255], i * 4);
  const lightMap = new THREE.DataTexture(lm, 16, 16); lightMap.channel = 0; lightMap.needsUpdate = true;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8, lightMap, lightMapIntensity: 0.5 }));
  floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
  for (let i = 0; i < 5; i++) {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.6, 24, 12), new THREE.MeshPhysicalMaterial({ color: 0x8090ff, roughness: 0.2 + i * 0.15, metalness: i / 4, clearcoat: i % 2 }));
    m.position.set(-6 + i * 3, 0.6, 0); m.castShadow = true; scene.add(m);
  }
  for (let i = 0; i < 24; i++) {
    const l = new THREE.PointLight(new THREE.Color().setHSL(i / 24, 1, 0.5), 6, 5, 1.7);
    l.position.set(-9 + (i % 8) * 2.6, 0.8, -4 + Math.floor(i / 8) * 4); scene.add(l);
  }
  scene.add(new THREE.HemisphereLight(0x8fa2bd, 0x4a3a2c, 0.4));
  const sun = new THREE.DirectionalLight(0xffeedd, 1.2); sun.position.set(5, 10, 3); sun.castShadow = true; scene.add(sun);
  scene.fog = new THREE.Fog(0x334455, 4, 30);
  const camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, 100); camera.position.set(0, 8, 10); camera.lookAt(0, 0, 0);
  return { scene, camera };
};
