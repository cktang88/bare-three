// Daemon worker thread: warm up once (tsx loader, three, compiled WASM), then run jobs until the daemon retires it.
//
// Every job must see a fresh copy of the scene and of the project's own source (agents edit files between shots),
// but re-importing three and tsx per job costs ~220 ms of CPU. So a synchronous resolve hook
// (module.registerHooks, Node >= 22.15) appends ?bt=<job number> to every file: URL outside node_modules: each job
// gets a new module graph for scene + project code while three, tsx and friends stay loaded. Old graphs cannot be
// unloaded, so the daemon retires a worker after BARE_THREE_REUSE jobs or when its heap grows; without
// registerHooks, a worker runs exactly one job.
//
// The dawn backend never runs here: native Dawn/Vulkan memory is not freed when a thread ends, so runJob returns
// { needDawn } and the daemon re-runs the job in a short-lived child process (src/child.mjs).
import module from 'node:module';
import { parentPort, workerData } from 'node:worker_threads';
import { resolveFrom } from './resolve.mjs';
import { loadModule } from './softwasm.mjs';
import { runJob } from './job.mjs';

const { root, flavor, tsx } = workerData;
const t0 = performance.now();
let gen = 0;
const reusable = typeof module.registerHooks === 'function';
if (reusable) {
  const own = new URL('.', import.meta.url).href; // bare-three's src/ stays loaded (it holds the warm wasm module)
  module.registerHooks({
    resolve(spec, ctx, next) {
      const r = next(spec, ctx);
      if (gen && r.url?.startsWith('file:') && !r.url.includes('/node_modules/') && !r.url.startsWith(own)) {
        const u = new URL(r.url); u.searchParams.set('bt', gen); return { ...r, url: u.href, shortCircuit: true };
      }
      return r;
    },
  });
}
if (tsx) {
  const api = resolveFrom(root, 'tsx/esm/api') ?? resolveFrom(new URL('..', import.meta.url).pathname, 'tsx/esm/api');
  if (api) (await import(api)).register();
}
const threeURL = resolveFrom(root, flavor === 'webgpu' ? 'three/webgpu' : 'three') ?? (flavor === 'webgpu' ? 'three/webgpu' : 'three');
const THREE = await import(threeURL);
let TSL = null;
if (flavor === 'webgpu') TSL = await import(resolveFrom(root, 'three/tsl') ?? 'three/tsl');
await loadModule();
parentPort.postMessage({ type: 'ready', warmMs: Math.round(performance.now() - t0), reusable });

parentPort.on('message', async (job) => {
  gen++;
  try {
    const res = await runJob({ ...job, inWorker: true }, THREE, TSL);
    parentPort.postMessage({ type: 'done', res, heapMB: Math.round(process.memoryUsage().heapUsed / 1048576), gen });
  } catch (e) {
    parentPort.postMessage({ type: 'error', error: String(e?.stack || e) });
  }
});
