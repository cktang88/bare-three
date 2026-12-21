#!/usr/bin/env node
// Render every bench scene with every backend in its own process (so peak RSS is per backend), and write:
//   docs/img/<scene>-<backend>.png   (doc images)
//   test/ref/<scene>-dawn.png        (small references for the test suite)
//   docs/gallery.json                (wall time, CPU time, peak RSS, per-frame ms)
//   node bench/gallery.mjs [--backends=dawn,hq,js,wasm] [--scenes=knots100k,features,hard]
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';

const flags = Object.fromEntries(process.argv.slice(2).map((a) => /^--([\w-]+)=(.*)$/.exec(a)).filter(Boolean).map((m) => [m[1], m[2]]));
const backends = (flags.backends ?? 'dawn,hq,js,wasm').split(',');
const scenes = { knots100k: [768, 432], features: [768, 432], hard: [512, 384] };
const pick = (flags.scenes ?? Object.keys(scenes).join(',')).split(',');
fs.mkdirSync('docs/img', { recursive: true }); fs.mkdirSync('test/ref', { recursive: true });
const results = fs.existsSync('docs/gallery.json') ? JSON.parse(fs.readFileSync('docs/gallery.json', 'utf8')) : {};
for (const sc of pick) for (const be of backends) {
  const [w, h] = scenes[sc];
  const run = (out, W, H) => {
    let stderr = '';
    try {
      const so = execFileSync('python3', ['bench/measure.py', 'node', 'bin/shot.mjs', `bench/scenes/${sc}.mjs`, out, String(W), String(H), `--backend=${be}`, '--three=webgpu'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 300000 });
      return { so, stderr };
    } catch (e) { return { so: e.stdout ?? '', stderr: String(e.stderr ?? e.message) }; }
  };
  const { so } = run(`docs/img/${sc}-${be}.png`, w, h);
  // measure.py prints to stderr; re-run capture via a combined call is noisy, so read the JSON + parse stderr separately
  const json = so.trim().split('\n').filter((l) => l.startsWith('{')).pop();
  const res = json ? JSON.parse(json) : { error: so.slice(-300) };
  results[`${sc}/${be}`] = res;
  console.log(sc.padEnd(10), be.padEnd(5), json ? `frames ${JSON.stringify(res.ms?.frames)} total ${res.ms?.total} ms rss ${res.rssMB} MB` : 'FAILED');
  if (be === 'dawn') run(`test/ref/${sc}-dawn.png`, 384, sc === 'hard' ? 288 : 216);
}
fs.writeFileSync('docs/gallery.json', JSON.stringify(results, null, 2) + '\n');
