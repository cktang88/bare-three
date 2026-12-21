// The "normal" three.js page an agent would write: real WebGLRenderer or WebGPURenderer, real canvas, then the
// driver takes Playwright screenshots. ?scene=/bench/scenes/x.mjs&w=512&h=384&renderer=webgl|webgpu
const q = new URLSearchParams(location.search);
const W = +(q.get('w') ?? 512), H = +(q.get('h') ?? 384), kind = q.get('renderer') ?? 'webgl';
const t0 = performance.now();
const THREE = kind === 'webgpu' ? await import('three/webgpu') : await import('three');
const TSL = kind === 'webgpu' ? await import('three/tsl') : null;
const { scene, camera, frames = [{ t: 0 }], options = {} } = await (await import(/* @vite-ignore */ q.get('scene'))).default(THREE, TSL);
const renderer = kind === 'webgpu' ? new THREE.WebGPURenderer({ antialias: false }) : new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
renderer.setPixelRatio(1); renderer.setSize(W, H);
renderer.shadowMap.enabled = options.shadows !== false;
if (camera.aspect !== undefined) { camera.aspect = W / H; camera.updateProjectionMatrix(); }
document.body.appendChild(renderer.domElement);
if (renderer.init) await renderer.init();
const tReady = performance.now();
window.__frames = frames.length;
window.__info = { adapter: kind, load: Math.round(tReady - t0), frames: [] };
if (kind === 'webgpu') { const b = renderer.backend; window.__info.backend = b.isWebGPUBackend ? 'WebGPU' : 'WebGL2 fallback'; }
window.renderFrame = async (i) => {
  const t = performance.now();
  frames[i].before?.(frames[i].t);
  renderer.render(scene, camera);
  // make sure the GPU (SwiftShader) actually finished before the screenshot timer starts
  if (kind === 'webgpu' && renderer.backend.device) await renderer.backend.device.queue.onSubmittedWorkDone();
  else if (renderer.getContext) renderer.getContext().finish?.();
  window.__info.frames.push(+(performance.now() - t).toFixed(1));
};
window.__ready = true;
