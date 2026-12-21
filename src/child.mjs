// Child process for dawn jobs (forked by the daemon). Dawn + the Vulkan driver hold native memory that only
// process exit returns, so dawn never runs in the daemon's worker threads. The child is kept warm between jobs:
// three's node-material builds and Dawn's pipelines are cached per process, so the second render of the same
// map skips most shader compilation. Like the workers, every job gets a fresh module graph for scene and project
// code (resolve hook below); the daemon recycles the child after a few jobs, above a memory threshold or when idle.
import module from 'node:module';
import { resolveFrom } from './resolve.mjs';
import { runJob } from './job.mjs';

let gen = 0, ready = null;
if (typeof module.registerHooks === 'function') {
  const own = new URL('.', import.meta.url).href;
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

async function warm({ root, tsx }) {
  if (tsx) {
    const api = resolveFrom(root, 'tsx/esm/api') ?? resolveFrom(new URL('..', import.meta.url).pathname, 'tsx/esm/api');
    if (api) (await import(api)).register();
  }
  const THREE = await import(resolveFrom(root, 'three/webgpu') ?? 'three/webgpu');
  const TSL = await import(resolveFrom(root, 'three/tsl') ?? 'three/tsl');
  return { THREE, TSL };
}

process.on('disconnect', () => process.exit(0)); // the daemon went away
process.on('message', async ({ job, root, tsx }) => {
  gen++;
  try {
    const { THREE, TSL } = await (ready ??= warm({ root, tsx }));
    const res = await runJob({ ...job, backend: 'dawn', keepDevice: true }, THREE, TSL);
    process.send({ type: 'done', res, rssMB: Math.round(process.memoryUsage().rss / 1048576), gen });
  } catch (e) {
    process.send({ type: 'error', error: String(e?.stack || e), rssMB: Math.round(process.memoryUsage().rss / 1048576) });
  }
});
