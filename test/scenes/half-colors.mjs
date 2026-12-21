// A quad whose vertex colours are a Float16BufferAttribute (as compacted glTF assets ship them): every backend
// must read 0.25 grey, whichever way this three version stores the halves.
export default async (THREE) => {
  const scene = new THREE.Scene();
  const g = new THREE.PlaneGeometry(2, 2);
  const n = g.attributes.position.count, c = new THREE.Float16BufferAttribute(new Uint16Array(n * 3), 3);
  for (let i = 0; i < n; i++) c.setXYZ(i, 0.25, 0.25, 0.25); // half bits in a Uint16Array (r186), a Float16Array or Float32Array (r187+)
  g.setAttribute('color', c);
  scene.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true })));
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10); camera.position.z = 5;
  return { scene, camera };
};
