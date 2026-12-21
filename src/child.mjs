// Child process for dawn jobs (forked by the daemon): Dawn + the Vulkan driver keep native memory that only
// process exit returns, so each dawn job gets its own short-lived process. Receives { job, root, flavor, tsx }.
import { resolveFrom } from './resolve.mjs';
import { runJob } from './job.mjs';

process.once('message', async ({ job, root, flavor, tsx }) => {
  try {
    if (tsx) {
      const api = resolveFrom(root, 'tsx/esm/api') ?? resolveFrom(new URL('..', import.meta.url).pathname, 'tsx/esm/api');
      if (api) (await import(api)).register();
    }
    const THREE = await import(resolveFrom(root, 'three/webgpu') ?? 'three/webgpu');
    const TSL = await import(resolveFrom(root, 'three/tsl') ?? 'three/tsl');
    const res = await runJob({ ...job, backend: 'dawn' }, THREE, TSL);
    process.send({ type: 'done', res }, () => process.exit(0));
  } catch (e) {
    process.send({ type: 'error', error: String(e?.stack || e) }, () => process.exit(1));
  }
});
