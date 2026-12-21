# bare-three

Headless three.js for agents: render a three.js scene module to a PNG on a **CPU-only** box in a fraction of a
second and well under 100 MB, with three's own WebGPURenderer (Dawn, exact, TSL) one flag away.

| backend | knots, 100k verts, 3 frames | hard scene: PBR + IBL + glass + shadows, 3 frames | peak RSS |
|---|---|---|---|
| `wasm` (Gouraud, Rust/WASM SIMD) | 0.31 s | 0.31 s | 90–97 MB |
| `js` (Gouraud + textures) | 0.46 s | 0.47 s | 99–101 MB |
| `hq` (deferred per-pixel PBR, IBL, shadows, transmission) | 1.2 s | 1.5 s | 105–133 MB |
| `dawn` (three's WebGPURenderer on Dawn + lavapipe) | 0.53 s | 1.2 s | 254–368 MB |
| any backend via the warm daemon (`bin/bare-three`) | ~0.2 s (wasm) | | daemon ~200 MB PSS for 3 workers |

Times are per-process wall time from spawn to exit, measured on a 4-vCPU Xeon with Node 22 at 768×432 per tile (the hard scene at 512×384). Under shared load the numbers move by ±30%.

- [docs/REPORT.md](docs/REPORT.md) covers everything we measured and tried.
- [docs/FEATURES.md](docs/FEATURES.md) lists what each backend supports and how it differs from a real browser.

| dawn (reference) | hq |
|---|---|
| ![](docs/img/hard-dawn.png) | ![](docs/img/hard-hq.png) |
| ![](docs/img/features-dawn.png) | ![](docs/img/features-hq.png) |

## Quick start

```bash
npm i three            # peer dependency, >= 0.170
npm i webgpu           # optional: enables the exact `dawn` backend (needs a Vulkan driver, see below)

# one shot, no daemon
node bin/shot.mjs bench/scenes/hard.mjs out.png 512 384 --three=webgpu

# many agents: the warm daemon (starts on first use, exits after 10 idle minutes)
bin/bare-three bench/scenes/knots100k.mjs out.png 640 360 --orbit=4 --backend=wasm
bin/bare-three status | stop | start
```

Every call prints one JSON line:

```json
{"out":"/abs/out.png","width":2560,"height":360,"tiles":4,"backend":"wasm","triangles":192002,
 "ms":{"load":13,"frames":[26.2,20.6,20.7,20.4],"png":33,"total":160}}
```

## Scene modules

The contract is the same as the tower-defense `tools/lightrender`:

```js
// my-scene.mjs (or .mts when tsx is installed)
export default async (THREE, TSL) => {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.1, 100);
  camera.position.set(3, 2, 4); camera.lookAt(0, 0, 0);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(3, 5, 2); sun.castShadow = true;
  scene.add(sun);
  const mesh = new THREE.Mesh(new THREE.TorusKnotGeometry(), new THREE.MeshStandardMaterial({ color: 0x44aa88 }));
  scene.add(mesh);
  return {
    scene, camera,
    // optional: render a strip of states side by side
    frames: [0, 0.5, 1].map((t) => ({ t, before() { mesh.rotation.y = t * Math.PI; } })),
  };
};
```

- `THREE` is `three/webgpu` by default in the daemon; pass `--three=core` for plain `three`.
- `TSL` is `three/tsl`, or null.
- Imports inside the module resolve from the module's own location, so scenes can import game code.

## Options

Pass these as `--key=value` on both CLIs, or as JSON fields on `POST /render`.

| option | default | meaning |
|---|---|---|
| `backend` | `auto` | `auto` picks `dawn` when a material carries TSL nodes and `webgpu` is installed, else `hq`. Also `hq`, `js`, `wasm`, `dawn`. The result's `autoReason` says why. |
| `w`, `h` (or positional) | 512×384 | size of each tile |
| `ss` | 1 | supersampling factor 1–4 (2 = 4 samples per pixel, box-filtered) |
| `tm` | `none` | tone mapping: `none` (matches three's render targets), `aces`, `reinhard`, `neutral` |
| `exposure` | 1 | tone-mapping exposure |
| `orbit` | 0 | when N > 0, renders N views around the bounding box of the non-flat meshes, for every frame |
| `elev` | 30 | orbit elevation in degrees |
| `cols` | auto | tiles per row in the sheet (one row up to 4 tiles, else a square grid) |
| `shadows` | 1 | `0` disables shadow maps in hq |
| `points` | by flavour | `webgpu` (1 px, like WebGPU) or `webgl` (honours `PointsMaterial.size`) |
| `keepAspect` | false | keep the camera's own aspect instead of fitting the tile |
| `three` | `core` | which three entry to hand the scene: `core` or `webgpu` (`shot.mjs` only; the daemon takes `--three` at start and defaults to `webgpu`) |

## Which backend?

- **`wasm`** is the fastest preview: shapes, silhouettes, poses, framing, colours and lighting direction. It has no textures.
- **`js`** is like wasm plus textures and alpha blending, at about half the speed.
- **`hq`** (the default) is per-pixel PBR close to three's own output. It covers:
  - IBL and shadows;
  - normal, roughness, metalness and AO maps;
  - clearcoat and transmission;
  - lines, points, sprites and helpers.

  Its mean error against WebGPURenderer is 1–3/255.
- **`dawn`** is three itself. Use it for TSL node materials and custom shaders, for anything hq doesn't model, or when the pixels must match the browser exactly. It costs about 3× the memory and recompiles shaders in every new process.

## The daemon

`bin/bare-three` is a bash and curl client, so no Node process starts per shot. It talks HTTP over a unix socket (`$TMPDIR/bare-three-$UID.sock`) to `bin/daemon.mjs`. The daemon keeps a pool of pre-warmed worker threads with three, tsx and the wasm module already loaded. Each worker runs one job and is then replaced, so every job sees a fresh module graph and edited scene files never go stale.

```
POST /render  {"scene":"a.mjs","out":"a.png","w":640,"h":360,"orbit":4,"cwd":"/where/paths/resolve"}
GET  /render?scene=a.mjs&out=a.png
GET  /health      POST /shutdown
```

| env / flag | default |
|---|---|
| `BARE_THREE_ROOT` / `--root` | `$PWD`: the project whose `three`, `tsx` and `webgpu` are used |
| `BARE_THREE_POOL` / `--pool` | min(3, CPUs − 1) |
| `BARE_THREE_THREE` / `--three` | `webgpu` |
| `BARE_THREE_TSX` / `--tsx` | `1`: register tsx so `.ts`/`.mts` scenes work |
| `BARE_THREE_IDLE` / `--idle` | 600 s |
| `BARE_THREE_TIMEOUT` | 60000 ms per job |
| `BARE_THREE_SOCK` / `--sock`, `BARE_THREE_PORT` / `--port` | socket path, or a TCP port instead |

## The dawn backend and Vulkan on a CPU

`dawn` runs three's real `WebGPURenderer` through Google's Dawn (npm `webgpu`) on Vulkan. Without a GPU it needs a CPU Vulkan driver. One is picked automatically on the main thread, in this order:

1. `VK_ICD_FILENAMES`, if you set it. `BARE_THREE_VK=native` leaves the loader alone for a real GPU.
2. Mesa **lavapipe** (`apt install mesa-vulkan-drivers`), with `LP_NUM_THREADS=2`. This is the recommended driver: about 2× faster than SwiftShader.
3. **SwiftShader** from a Playwright or Chromium install (`/opt/pw-browsers`, `~/.cache/ms-playwright`).

## In the browser

`src/softrender.mjs`, `src/softwasm.mjs` and `src/hq.mjs` have no Node dependencies. Call `createHQRenderer({ width, height })`, then `render(scene, camera)`, to get RGBA bytes for a canvas `ImageData`. In a real browser with a GPU, just use three's renderers.

## Library use

```js
import { createHQRenderer } from 'bare-three/src/hq.mjs';
import { createWasmRenderer, createSoftRenderer, encodePNG, decodePNG, runJob } from 'bare-three';
const r = createHQRenderer({ width: 640, height: 360, toneMapping: 'aces' });
const rgba = r.render(scene, camera);                 // Uint8ClampedArray, also r.stats
fs.writeFileSync('a.png', encodePNG(rgba, 640, 360));
```

To load textures in Node, use `decodePNG`, because three's `TextureLoader` needs a DOM. Put the result in a `THREE.DataTexture` with `colorSpace = SRGBColorSpace`.

## Repo map

```
src/hq.mjs          deferred per-pixel renderer           src/texture.mjs  samplers, mips, IBL (SH9 + prefiltered)
src/softrender.mjs  JS Gouraud rasterizer                  src/softwasm.mjs + rust/   WASM SIMD rasterizer
src/dawn.mjs        three WebGPURenderer on Dawn           src/job.mjs      job runner (frames, orbit, sheet, ss)
bin/shot.mjs        one-shot CLI                           bin/daemon.mjs + src/worker.mjs + bin/bare-three
bench/              scenes, gallery, Deno wgpu, measure.py test/            render tests against Dawn references
```

- `npm test` compares hq, js and wasm against the Dawn references in `test/ref/`.
- `npm run build:wasm` rebuilds the wasm (Rust with the `wasm32-unknown-unknown` target).
