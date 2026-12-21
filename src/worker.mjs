// Daemon worker thread: warm up (tsx loader, three, compiled WASM), then run exactly one job and exit.
// One job per worker keeps every job's module graph fresh, so edits to scene or project source are always
// picked up, and nothing leaks between agents. The daemon keeps replacements warm in the background.
import { parentPort, workerData } from 'node:worker_threads';
import { resolveFrom } from './resolve.mjs';
import { loadModule } from './softwasm.mjs';
import { runJob } from './job.mjs';

const { root, flavor, tsx } = workerData;
const t0 = performance.now();
if (tsx) {
  const api = resolveFrom(root, 'tsx/esm/api') ?? resolveFrom(new URL('..', import.meta.url).pathname, 'tsx/esm/api');
  if (api) (await import(api)).register();
}
const threeURL = resolveFrom(root, flavor === 'webgpu' ? 'three/webgpu' : 'three') ?? (flavor === 'webgpu' ? 'three/webgpu' : 'three');
const THREE = await import(threeURL);
let TSL = null;
if (flavor === 'webgpu') TSL = await import(resolveFrom(root, 'three/tsl') ?? 'three/tsl');
await loadModule();
parentPort.postMessage({ type: 'ready', warmMs: Math.round(performance.now() - t0) });

parentPort.once('message', async (job) => {
  try {
    const res = await runJob(job, THREE, TSL);
    parentPort.postMessage({ type: 'done', res });
  } catch (e) {
    parentPort.postMessage({ type: 'error', error: String(e?.stack || e) });
  }
});
