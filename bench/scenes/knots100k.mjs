// ~100k vertices: 5x5 torus knots (~4k verts each) + ground, MeshStandardMaterial, hemisphere + sun. 3 animation frames.
export default async (THREE) => {
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x3a3d44);
  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a2e22, 1.2));
  const sun = new THREE.DirectionalLight(0xfff0d8, 2.4); sun.position.set(8, 14, 6); scene.add(sun);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x6b5a44, roughness: 1 }));
  ground.rotation.x = -Math.PI / 2; scene.add(ground);
  const g = new THREE.TorusKnotGeometry(0.8, 0.28, 256, 15); // 257*16 = 4112 verts
  let verts = 0;
  for (let i = 0; i < 25; i++) {
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: new THREE.Color().setHSL(i / 25, 0.6, 0.5), roughness: 0.5 }));
    m.position.set((i % 5 - 2) * 2.5, 1.2, (Math.floor(i / 5) - 2) * 2.5); scene.add(m); verts += g.attributes.position.count;
  }
  if (globalThis.process?.env?.LR_VERBOSE) console.log('verts', verts);
  const camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.1, 200); camera.position.set(10, 9, 12); camera.lookAt(0, 0.5, 0);
  const frames = [0, 1, 2].map((t) => ({ t, before: () => { scene.children.forEach((c, k) => { if (k > 2) c.rotation.y = t * 0.6 + k; }); } }));
  return { scene, camera, frames };
};
