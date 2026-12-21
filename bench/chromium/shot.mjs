#!/usr/bin/env node
// Baseline: how a typical agent renders three.js headless today, with Playwright + Chromium (no GPU, so
// SwiftShader), for comparison with bare-three. Writes one PNG per frame via element screenshots.
//   node bench/chromium/shot.mjs <scene.mjs> <out-prefix> [W] [H] [--renderer=webgl|webgpu] [--server=static|vite]
// --server=static: a 30-line node:http static server + importmap (the lean way)
// --server=vite:   `vite` dev server, as agents scaffold it most often (dep pre-bundling, HMR client)
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const T0 = performance.now();
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const pos = [], flags = {};
for (const a of process.argv.slice(2)) { const m = /^--([\w-]+)=(.*)$/.exec(a); if (m) flags[m[1]] = m[2]; else pos.push(a); }
const [sceneArg, outPrefix = 'chromium', w = '512', h = '384'] = pos;
const renderer = flags.renderer ?? 'webgl', serverKind = flags.server ?? 'static';
const scenePath = '/' + path.relative(ROOT, path.resolve(sceneArg)).split(path.sep).join('/');
const require = createRequire(import.meta.url);
const { chromium } = require(fs.existsSync(path.join(ROOT, 'node_modules/playwright')) ? 'playwright' : '/opt/node-tools/node_modules/playwright');

let server, port, closeServer;
if (serverKind === 'vite') {
  const { createServer } = await import('vite');
  server = await createServer({ root: ROOT, logLevel: 'error', server: { port: 0, host: '127.0.0.1' }, optimizeDeps: { include: ['three', 'three/webgpu', 'three/tsl'] } });
  await server.listen(); port = server.httpServer.address().port; closeServer = () => server.close();
} else {
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json' };
  server = http.createServer((req, res) => {
    const p = path.join(ROOT, decodeURIComponent(new URL(req.url, 'http://x').pathname));
    if (!p.startsWith(ROOT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404).end(); return; }
    res.writeHead(200, { 'content-type': types[path.extname(p)] ?? 'application/octet-stream' }); fs.createReadStream(p).pipe(res);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r)); port = server.address().port; closeServer = () => server.close();
}
const tServer = performance.now();

// SwiftShader is what Chromium uses on a box without a GPU; recent Chromium requires the opt-in flag for it.
// For WebGPU the "obvious" flags (--enable-unsafe-webgpu --use-webgpu-adapter=swiftshader [--enable-features=Vulkan])
// give an adapter and a device, but the GPU instance is dropped on the first canvas present ("Instance dropped in
// popErrorScope"). Compositing through ANGLE-on-Vulkan (SwiftShader Vulkan) is the combination that works (chromium 1243).
const args = renderer === 'webgpu'
  ? ['--enable-unsafe-swiftshader', '--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--use-angle=vulkan', '--use-vulkan=swiftshader', '--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE']
  : ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'];
const browser = await chromium.launch({ args });
const tLaunch = performance.now();
const page = await browser.newPage({ viewport: { width: +w, height: +h } });
const errors = []; page.on('pageerror', (e) => errors.push(String(e))); page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
await page.goto(`http://127.0.0.1:${port}/bench/chromium/index.html?scene=${encodeURIComponent(scenePath)}&w=${w}&h=${h}&renderer=${renderer}`);
let fail; const failed = new Promise((r) => (fail = r)); page.on('pageerror', (e) => fail(e));
try { await Promise.race([page.waitForFunction(() => window.__ready, null, { timeout: 60000 }), failed.then((e) => { throw e; })]); }
catch { console.log(JSON.stringify({ error: 'page never became ready', errors })); await browser.close(); closeServer(); process.exit(1); }
const tPage = performance.now();
const n = await page.evaluate(() => window.__frames);
const shots = [];
for (let i = 0; i < n; i++) {
  await page.evaluate((i) => window.renderFrame(i), i);
  const out = `${outPrefix}-${i}.png`; await page.locator('canvas').screenshot({ path: out }); shots.push(out);
}
const tShots = performance.now();
const info = await page.evaluate(() => window.__info);
await browser.close(); await closeServer();
const ms = (a, b) => Math.round(b - a);
console.log(JSON.stringify({ renderer, server: serverKind, info, errors: errors.slice(0, 3), shots,
  ms: { server: ms(T0, tServer), launch: ms(tServer, tLaunch), page: ms(tLaunch, tPage), frames: ms(tPage, tShots), total: ms(T0, performance.now()) } }));
