// An LOD whose near level is red and far level is green: at distance 50 only green may show.
export default async (THREE) => {
  const scene = new THREE.Scene(), lod = new THREE.LOD();
  const quad = (c) => new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ color: c }));
  const near = quad(0xff0000); near.position.z = 1; // in front: wins if both levels draw
  lod.addLevel(near, 0); lod.addLevel(quad(0x00ff00), 20);
  scene.add(lod);
  const camera = new THREE.PerspectiveCamera(5, 1, 0.1, 100); camera.position.z = 50;
  return { scene, camera };
};
