#!/usr/bin/env node
// Render every bench scene with every backend in its own process (so peak RSS is per backend), and write:
//   docs/img/<scene>-<backend>.png   (doc images)
//   test/ref/<scene>-dawn.png        (small references for the test suite)
//   docs/gallery.json                (wall time, CPU time, peak RSS, per-frame ms)
//   node bench/gallery.mjs [--backends=dawn,hq,js,wasm] [--scenes=knots100k,features,hard] [--refs=1]
// rssMB is the peak RSS of the whole process (ru_maxrss via bench/measure.py), wallS its wall time from spawn to exit.
import { spawnSync } from 'node:child_process';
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
    const r = spawnSync('python3', ['bench/measure.py', 'node', 'bin/shot.mjs', `bench/scenes/${sc}.mjs`, out, String(W), String(H), `--backend=${be}`, '--three=webgpu'], { encoding: 'utf8', timeout: 300000 });
    return { so: r.stdout ?? '', se: r.stderr ?? '' };
  };
  const { so, se } = run(`docs/img/${sc}-${be}.png`, w, h);
  const json = so.trim().split('\n').filter((l) => l.startsWith('{')).pop();
  const res = json ? JSON.parse(json) : { error: (so + se).slice(-300) };
  const m = /wall ([\d.]+)s\s+user ([\d.]+)s\s+sys ([\d.]+)s\s+maxRSS (\d+) MB/.exec(se);
  if (m) Object.assign(res, { wallS: +m[1], cpuS: +(+m[2] + +m[3]).toFixed(2), rssMB: +m[4] });
  if (be === 'dawn') res.vulkan = process.env.BARE_THREE_VK === 'native' ? 'native' : (fs.readdirSync('/usr/share/vulkan/icd.d', { withFileTypes: true }).some((f) => /^lvp_icd/.test(f.name)) ? 'lavapipe' : 'swiftshader');
  delete res.out;
  results[`${sc}/${be}`] = res;
  console.log(sc.padEnd(10), be.padEnd(5), json ? `frames ${JSON.stringify(res.ms?.frames)} total ${res.ms?.total} ms wall ${res.wallS}s rss ${res.rssMB} MB` : 'FAILED ' + res.error);
  if (be === 'dawn' && flags.refs) run(`test/ref/${sc}-dawn.png`, 384, sc === 'hard' ? 288 : 216);
}
fs.writeFileSync('docs/gallery.json', JSON.stringify(results, null, 2) + '\n');
