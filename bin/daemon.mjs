#!/usr/bin/env node
// bare-three render daemon: one process, a pool of pre-warmed worker threads, HTTP over a unix socket.
// Agents send jobs with curl (no Node start-up per shot); see bin/bare-three for the client.
//
//   node bin/daemon.mjs [--root=<project>] [--pool=N] [--three=core|webgpu] [--tsx=1] [--idle=600] [--sock=<path>|--port=N]
//
// API (JSON):
//   POST /render  {scene, out, w?, h?, ss?, tm?, backend?, orbit?, elev?, cols?, fresh?, cwd?}  -> runJob result
//   GET  /render?scene=...&out=...                                                         (same, as query)
//   GET  /health  -> pool/queue/memory;   POST /shutdown (drains running jobs first)
//
// Workers stay warm and are reused for up to BARE_THREE_REUSE jobs (each job still gets a fresh module graph for
// the scene and project code, see src/worker.mjs). dawn jobs run in one separate child process, one at a time,
// because Dawn's native memory is only returned at process exit; that child is kept warm with tighter limits.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fork } from 'node:child_process';
import { Worker } from 'node:worker_threads';
import { pickIcd } from '../src/dawn.mjs';

pickIcd(); // before any worker exists: workers cannot change the native environment

const args = Object.fromEntries(process.argv.slice(2).map((a) => /^--([\w-]+)=(.*)$/.exec(a)).filter(Boolean).map((m) => [m[1], m[2]]));
const env = process.env;
const ROOT = path.resolve(args.root ?? env.BARE_THREE_ROOT ?? process.cwd());
const POOL = Math.max(1, +(args.pool ?? env.BARE_THREE_POOL ?? Math.min(2, Math.max(1, os.availableParallelism() - 1))));
const FLAVOR = args.three ?? env.BARE_THREE_THREE ?? 'webgpu';
const TSX = (args.tsx ?? env.BARE_THREE_TSX ?? '1') !== '0';
const IDLE_S = +(args.idle ?? env.BARE_THREE_IDLE ?? 600);
const JOB_TIMEOUT_MS = +(env.BARE_THREE_TIMEOUT ?? 60000);
const REUSE = Math.max(1, +(env.BARE_THREE_REUSE ?? 25));          // jobs per worker before it is replaced
const HEAP_LIMIT_MB = +(env.BARE_THREE_HEAP_MB ?? 400);              // ... or once its heap grows past this
const QUEUE_MAX = +(env.BARE_THREE_QUEUE ?? 64);
const SOCK = args.sock ?? env.BARE_THREE_SOCK ?? path.join(os.tmpdir(), `bare-three-${process.getuid?.() ?? 'u'}.sock`);
const PORT = args.port ?? env.BARE_THREE_PORT;
const WORKER = new URL('../src/worker.mjs', import.meta.url);
const CHILD = new URL('../src/child.mjs', import.meta.url);

const warm = [];
const queue = [];
let busy = 0, served = 0, lastActive = Date.now(), draining = false, dawnChain = Promise.resolve();

/** A warm worker. `ready` settles once it has loaded three; it rejects if the worker dies first. */
function spawn(flavor = FLAVOR) {
  const w = new Worker(WORKER, { workerData: { root: ROOT, flavor, tsx: TSX }, resourceLimits: { maxYoungGenerationSizeMb: 4 } });
  w.jobs = 0; w.flavor = flavor; w.dead = false;
  w.ready = new Promise((res, rej) => {
    w.once('message', (m) => (m.type === 'ready' ? res(m) : rej(new Error('bad handshake'))));
    w.once('error', rej);
    w.once('exit', (c) => rej(new Error(`worker exited (${c}) while warming up`)));
  });
  w.ready.catch((e) => console.error('[bare-three] worker failed to warm:', e.message));
  w.once('exit', () => { w.dead = true; const i = warm.indexOf(w); if (i >= 0) { warm.splice(i, 1); setTimeout(refill, 1000); } });
  return w;
}
function refill() { if (!draining) while (warm.length + busy < POOL) warm.push(spawn()); }

/** Send one job to a worker and wait for its answer; rejects on error, exit or timeout. */
function ask(w, job, deadline) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { w.terminate(); reject(new Error(`job timed out after ${JOB_TIMEOUT_MS} ms`)); }, Math.max(1, deadline - Date.now()));
    const onExit = (c) => { clearTimeout(timer); reject(new Error(`worker exited (${c}) during the job`)); };
    w.once('exit', onExit);
    w.once('message', (m) => {
      clearTimeout(timer); w.off('exit', onExit);
      m.type === 'done' ? resolve(m) : reject(new Error(m.error));
    });
    w.postMessage(job);
  });
}

/**
 * dawn jobs: one child process, one job at a time (lavapipe already uses 2 threads, and a Dawn instance with a big
 * scene can hold GBs of native memory that only process exit returns). The child stays warm for later jobs: three's
 * program/pipeline caches and Dawn's device survive, which roughly halves a repeat render. It is replaced after
 * DAWN_REUSE jobs, once its RSS passes DAWN_RSS_MB, after an error or a fresh job, and it exits after DAWN_IDLE_S idle.
 */
const DAWN_REUSE = Math.max(1, +(env.BARE_THREE_DAWN_REUSE ?? 12));
const DAWN_RSS_MB = +(env.BARE_THREE_DAWN_RSS_MB ?? 1024);
const DAWN_IDLE_S = +(env.BARE_THREE_DAWN_IDLE ?? 60);
let dawnChild = null;
function dawnProcess() {
  if (dawnChild && !dawnChild.dead) { clearTimeout(dawnChild.idle); return dawnChild; }
  const c = fork(CHILD, { execArgv: ['--max-semi-space-size=1'], serialization: 'advanced', stdio: ['ignore', 'inherit', 'inherit', 'ipc'] });
  c.jobs = 0; c.dead = false;
  c.once('exit', () => { c.dead = true; clearTimeout(c.idle); if (dawnChild === c) dawnChild = null; });
  return (dawnChild = c);
}
function retire(c) { if (!c.dead) c.kill('SIGKILL'); if (dawnChild === c) dawnChild = null; }
function runDawn(job, deadline) {
  const run = () => new Promise((resolve, reject) => {
    const c = dawnProcess();
    let settled = false;
    const finish = (err, m) => {
      if (settled) return; settled = true;
      clearTimeout(timer); c.off('exit', onExit); c.off('message', onMsg);
      c.jobs++;
      if (err || job.fresh || draining || c.jobs >= DAWN_REUSE || !(m?.rssMB < DAWN_RSS_MB)) retire(c);
      else (c.idle = setTimeout(() => retire(c), DAWN_IDLE_S * 1000)).unref();
      err ? reject(err) : resolve({ ...m.res, dawnJobs: c.jobs, dawnRssMB: m.rssMB });
    };
    const timer = setTimeout(() => { retire(c); finish(new Error(`job timed out after ${JOB_TIMEOUT_MS} ms`)); }, Math.max(1, deadline - Date.now()));
    const onExit = (code) => finish(new Error(`dawn process exited (${code}) during the job`));
    const onMsg = (m) => (m.type === 'done' ? finish(null, m) : finish(new Error(m.error)));
    c.once('exit', onExit); c.once('message', onMsg);
    c.send({ job: { ...job, keepDevice: !job.fresh }, root: ROOT, tsx: TSX });
  });
  const p = dawnChain.then(run, run);
  dawnChain = p.catch(() => {});
  return p;
}

/** Take a warm worker of the right flavour, or start a fresh one. */
function take(flavor) {
  const i = warm.findIndex((w) => !w.dead && w.flavor === flavor);
  return i >= 0 ? warm.splice(i, 1)[0] : spawn(flavor);
}

async function runJob(job) {
  const flavor = job.three ?? FLAVOR;
  const deadline = Date.now() + JOB_TIMEOUT_MS;
  const tq = performance.now();
  if (job.backend === 'dawn') return runDawn(job, deadline);
  const w = take(flavor);
  let keep = false;
  try {
    let t;
    const ready = await Promise.race([w.ready, new Promise((_, rej) => { t = setTimeout(() => rej(new Error('worker did not warm up in time')), Math.max(1, deadline - Date.now())); })]).finally(() => clearTimeout(t));
    const m = await ask(w, job, deadline);
    w.jobs++;
    keep = ready.reusable && !job.fresh && w.jobs < REUSE && m.heapMB < HEAP_LIMIT_MB && flavor === FLAVOR;
    if (m.res.needDawn) return await runDawn({ ...job, backend: 'dawn', autoReason: m.res.autoReason }, deadline);
    return { ...m.res, warmMs: w.jobs === 1 ? ready.warmMs : 0, workerJobs: w.jobs, waitMs: Math.max(0, Math.round(performance.now() - tq) - m.res.ms.total) };
  } finally {
    if (keep && !w.dead && !draining) warm.unshift(w); else w.terminate();
  }
}

function pump() {
  while (queue.length && busy < POOL) {
    const item = queue.shift();
    busy++;
    runJob(item.job).then((r) => item.resolve({ ok: true, ...r }), (e) => item.resolve({ ok: false, error: String(e.message || e) }))
      .finally(() => { busy--; served++; lastActive = Date.now(); refill(); pump(); });
  }
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  const send = (code, body) => { if (!res.writableEnded && !res.destroyed) { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body) + '\n'); } };
  try {
    if (url.pathname === '/health') {
      const m = process.memoryUsage();
      return send(200, { ok: true, pid: process.pid, root: ROOT, flavor: FLAVOR, pool: POOL, warm: warm.length, busy, queued: queue.length, served, draining, rssMB: Math.round(m.rss / 1048576), dawn: dawnChild ? { pid: dawnChild.pid, jobs: dawnChild.jobs } : null });
    }
    if (url.pathname === '/shutdown') { send(200, { ok: true, draining: busy + queue.length }); return shutdown(); }
    if (url.pathname === '/render') {
      if (draining) return send(503, { ok: false, error: 'daemon is shutting down' });
      if (queue.length >= QUEUE_MAX) return send(503, { ok: false, error: `queue full (${QUEUE_MAX})` });
      let job = Object.fromEntries(url.searchParams);
      if (req.method === 'POST') { let body = ''; for await (const c of req) body += c; if (body.trim()) job = { ...job, ...JSON.parse(body) }; }
      if (!job.scene) return send(400, { ok: false, error: 'missing scene' });
      // relative paths are relative to the caller's cwd when given, else the daemon root
      const base = job.cwd ?? ROOT;
      job.scene = path.resolve(base, job.scene); job.out = path.resolve(base, job.out ?? 'out.png');
      const r = await new Promise((resolve) => {
        const item = { job, resolve };
        queue.push(item);
        // client gave up (curl timeout, agent killed): drop the job if it has not started yet
        res.once('close', () => { if (!res.writableEnded) { const i = queue.indexOf(item); if (i >= 0) { queue.splice(i, 1); resolve({ ok: false, error: 'client went away' }); } } });
        pump();
      });
      return send(r.ok ? 200 : 500, r);
    }
    send(404, { ok: false, error: 'not found' });
  } catch (e) { send(500, { ok: false, error: String(e?.stack || e) }); }
});

let sockIno = null;
function shutdown() {
  if (draining) return; draining = true;
  server.close();
  for (const w of warm.splice(0)) w.terminate();
  const t0 = Date.now();
  const done = () => {
    if ((busy || queue.length) && Date.now() - t0 < JOB_TIMEOUT_MS) return setTimeout(done, 50);
    if (dawnChild) retire(dawnChild);
    // only remove the socket if it is still ours (another daemon may have replaced it)
    if (!PORT) try { if (fs.statSync(SOCK).ino === sockIno) fs.unlinkSync(SOCK); } catch {}
    process.exit(0);
  };
  done();
}
process.on('SIGINT', shutdown); process.on('SIGTERM', shutdown);
setInterval(() => { if (!busy && !queue.length && Date.now() - lastActive > IDLE_S * 1000) { console.error('[bare-three] idle, exiting'); shutdown(); } }, 5000).unref();

const banner = (where) => refill() ?? console.error(`[bare-three] listening on ${where} (pool ${POOL}, three ${FLAVOR}, root ${ROOT}, reuse ${REUSE})`);
if (PORT) server.listen(+PORT, '127.0.0.1', () => banner(`127.0.0.1:${PORT}`));
else {
  // another daemon already answering on this socket? then this is a duplicate start: leave it alone
  const alive = fs.existsSync(SOCK) && await new Promise((r) => {
    const q = http.get({ socketPath: SOCK, path: '/health', timeout: 1000 }, (s) => { s.resume(); r(s.statusCode === 200); });
    q.on('error', () => r(false)); q.on('timeout', () => { q.destroy(); r(false); });
  });
  if (alive) { console.error(`[bare-three] a daemon is already listening on ${SOCK}; exiting`); process.exit(0); }
  try { fs.unlinkSync(SOCK); } catch {}
  server.listen(SOCK, () => { try { fs.chmodSync(SOCK, 0o600); sockIno = fs.statSync(SOCK).ino; } catch {} banner(SOCK); });
}
