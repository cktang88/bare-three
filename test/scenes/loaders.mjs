// three's own loaders on local files, no DOM: GLTFLoader (FileLoader + embedded PNG through ImageBitmapLoader /
// blob: URL) on the left, TextureLoader with a path relative to this scene on the right.
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
export default async (THREE) => {
  const scene = new THREE.Scene();
  const gltf = await new GLTFLoader().loadAsync(new URL('../fixtures/quad.glb', import.meta.url).pathname);
  gltf.scene.position.x = -1.05; scene.add(gltf.scene);
  const tex = await new THREE.TextureLoader().loadAsync('../fixtures/green.png');
  tex.colorSpace = THREE.SRGBColorSpace;
  const right = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ map: tex }));
  right.position.x = 1.05; scene.add(right);
  const camera = new THREE.OrthographicCamera(-2.2, 2.2, 1.1, -1.1, 0.1, 10); camera.position.z = 5;
  return { scene, camera };
};
