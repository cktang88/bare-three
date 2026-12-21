#!/usr/bin/env node
// bare-three render daemon: one process, a pool of pre-warmed worker threads, HTTP over a unix socket.
// Agents send jobs with curl (no Node start-up per shot); see bin/bare-three for the client.
//
//   node bin/daemon.mjs [--root=<project>] [--pool=N] [--three=core|webgpu] [--tsx=1] [--idle=600] [--sock=<path>|--port=N]
//
// API (JSON):
//   POST /render  {scene, out, w?, h?, ss?, tm?, backend?, orbit?, elev?, cols?, three?}  -> runJob result
//   GET  /render?scene=...&out=...                                                         (same, as query)
//   GET  /health  -> pool/queue/memory;   POST /shutdown
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { pickIcd } from '../src/dawn.mjs';

pickIcd(); // before any worker exists: workers cannot change the native environment

const args = Object.fromEntries(process.argv.slice(2).map((a) => /^--([\w-]+)=(.*)$/.exec(a)).filter(Boolean).map((m) => [m[1], m[2]]));
const env = process.env;
const ROOT = path.resolve(args.root ?? env.BARE_THREE_ROOT ?? process.cwd());
const POOL = Math.max(1, +(args.pool ?? env.BARE_THREE_POOL ?? Math.min(3, Math.max(1, os.availableParallelism() - 1))));
const FLAVOR = args.three ?? env.BARE_THREE_THREE ?? 'webgpu';
const TSX = (args.tsx ?? env.BARE_THREE_TSX ?? '1') !== '0';
const IDLE_S = +(args.idle ?? env.BARE_THREE_IDLE ?? 600);
const JOB_TIMEOUT_MS = +(env.BARE_THREE_TIMEOUT ?? 60000);
const SOCK = args.sock ?? env.BARE_THREE_SOCK ?? path.join(os.tmpdir(), `bare-three-${process.getuid?.() ?? 'u'}.sock`);
const PORT = args.port ?? env.BARE_THREE_PORT;
const WORKER = new URL('../src/worker.mjs', import.meta.url);

/** A warm worker waiting for its one job. */
function spawn(flavor = FLAVOR) {
  const w = new Worker(WORKER, { workerData: { root: ROOT, flavor, tsx: TSX }, resourceLimits: { maxYoungGenerationSizeMb: 4 } });
  w.ready = new Promise((res, rej) => {
    w.once('message', (m) => (m.type === 'ready' ? res(m) : rej(new Error('bad handshake'))));
    w.once('error', rej);
  });
  w.ready.catch((e) => console.error('[bare-three] worker failed to warm:', e.message));
  return w;
}

const warm = [];
const queue = [];
let busy = 0, served = 0, lastActive = Date.now();
for (let i = 0; i < POOL; i++) warm.push(spawn());

function refill() { while (warm.length + busy < POOL) warm.push(spawn()); }

async function runOnWorker(job) {
  const flavor = job.three ?? FLAVOR;
  const w = flavor === FLAVOR && warm.length ? warm.shift() : spawn(flavor);
  busy++;
  const tq = performance.now();
  try {
    const ready = await w.ready;
    return await new Promise((resolve, reject) => {
      const timer = setTimeout(() => { w.terminate(); reject(new Error(`job timed out after ${JOB_TIMEOUT_MS} ms`)); }, JOB_TIMEOUT_MS);
      w.once('message', (m) => { clearTimeout(timer); m.type === 'done' ? resolve({ ...m.res, warmMs: ready.warmMs, waitMs: Math.round(performance.now() - tq) - m.res.ms.total }) : reject(new Error(m.error)); });
      w.once('error', (e) => { clearTimeout(timer); reject(e); });
      w.postMessage(job);
    });
  } finally {
    w.terminate();
    busy--; served++; lastActive = Date.now();
    refill(); pump();
  }
}

function pump() {
  while (queue.length && busy < POOL) {
    const { job, resolve } = queue.shift();
    runOnWorker(job).then((r) => resolve({ ok: true, ...r }), (e) => resolve({ ok: false, error: String(e.message || e) }));
  }
}
const submit = (job) => new Promise((resolve) => { queue.push({ job, resolve }); pump(); });

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  const send = (code, body) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body) + '\n'); };
  try {
    if (url.pathname === '/health') {
      const m = process.memoryUsage();
      return send(200, { ok: true, pid: process.pid, root: ROOT, flavor: FLAVOR, pool: POOL, warm: warm.length, busy, queued: queue.length, served, rssMB: Math.round(m.rss / 1048576) });
    }
    if (url.pathname === '/shutdown') { send(200, { ok: true }); return shutdown(); }
    if (url.pathname === '/render') {
      let job = Object.fromEntries(url.searchParams);
      if (req.method === 'POST') { let body = ''; for await (const c of req) body += c; if (body.trim()) job = { ...job, ...JSON.parse(body) }; }
      if (!job.scene) return send(400, { ok: false, error: 'missing scene' });
      // relative paths are relative to the caller's cwd when given, else the daemon root
      const base = job.cwd ?? ROOT;
      job.scene = path.resolve(base, job.scene); job.out = path.resolve(base, job.out ?? 'out.png');
      const r = await submit(job);
      return send(r.ok ? 200 : 500, r);
    }
    send(404, { ok: false, error: 'not found' });
  } catch (e) { send(500, { ok: false, error: String(e?.stack || e) }); }
});

function shutdown() {
  server.close(); for (const w of warm) w.terminate();
  if (!PORT) try { fs.unlinkSync(SOCK); } catch {}
  setTimeout(() => process.exit(0), 50);
}
process.on('SIGINT', shutdown); process.on('SIGTERM', shutdown);
setInterval(() => { if (!busy && !queue.length && Date.now() - lastActive > IDLE_S * 1000) { console.error('[bare-three] idle, exiting'); shutdown(); } }, 5000).unref();

if (PORT) server.listen(+PORT, '127.0.0.1', () => console.error(`[bare-three] listening on 127.0.0.1:${PORT} (pool ${POOL}, three ${FLAVOR}, root ${ROOT})`));
else {
  try { fs.unlinkSync(SOCK); } catch {}
  server.listen(SOCK, () => console.error(`[bare-three] listening on ${SOCK} (pool ${POOL}, three ${FLAVOR}, root ${ROOT})`));
}
