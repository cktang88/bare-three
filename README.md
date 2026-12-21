# bare-three

Headless three.js for agents: render a three.js scene module to a PNG on a **CPU-only** box in a fraction of a
second and well under 100 MB, with three's own WebGPURenderer (Dawn, exact, TSL) one flag away.

| backend | knots, 100k verts, 3 frames | hard scene: PBR + IBL + glass + shadows, 3 frames | peak RSS |
|---|---|---|---|
| `wasm` (Gouraud, Rust/WASM SIMD) | 0.31 s | 0.31 s | 90–97 MB |
| `js` (Gouraud + textures) | 0.46 s | 0.47 s | 99–101 MB |
| `hq` (deferred per-pixel PBR, IBL, shadows, transmission) | 1.2 s | 1.5 s | 105–133 MB |
| `dawn` (three's WebGPURenderer on Dawn + lavapipe) | 0.53 s | 1.2 s | 254–368 MB |
| any backend via the warm daemon (`bin/bare-three`) | ~0.1 s (wasm) | | daemon ~125–200 MB for 2 workers |

Times are per-process wall time from spawn to exit, measured on a 4-vCPU Xeon with Node 22 at 768×432 per tile (the hard scene at 512×384). Under shared load the numbers move by ±30%.

**A real game level** (the 3d-fps Depot map: BatchedMesh, 127 WebP textures, HDR, shadows; 2 views at 640×360): the game's own Chromium screenshot harness takes **116 s and 4.9 GB**. bare-three takes **2.8 s / 435 MB** (wasm), **6.5 s / 740 MB** (hq) or **15 s / 1.8 GB** (dawn, exact). Details in [REPORT §8](docs/REPORT.md#8-a-real-game-the-3d-fps-depot-map).

**All six maps of the 3d-fps game** (three r186; each level built by the game's own code with real textures, HDR sky, shadowed sun and fog; 2 views at 480×270; wall time from spawn to exit including the 1.5–7 s level build, and peak RSS):

| map | point lights | `wasm` | `js` | `hq` | `dawn` (exact) |
|---|---|---|---|---|---|
| depot | 24 | 4.1 s, 496 MB | 5.7 s, 644 MB | 7.0 s, 658 MB | 15.6 s, 1.53 GB |
| orchard | | 2.6 s, 388 MB | 3.8 s, 488 MB | 4.8 s, 502 MB | 10.1 s, 1.25 GB |
| keel | | 2.2 s, 318 MB | 3.1 s, 407 MB | 3.9 s, 417 MB | 9.4 s, 1.14 GB |
| caldera | | 2.2 s, 368 MB | 3.2 s, 460 MB | 4.5 s, 485 MB | 9.9 s, 1.20 GB |
| saffron | | 2.7 s, 389 MB | 4.0 s, 485 MB | 4.6 s, 520 MB | 11.1 s, 1.29 GB |
| tideway | 97 | 8.6 s, 822 MB | 9.4 s, 973 MB | 9.8 s, 946 MB | 20.5 s, 1.95 GB |

Measured one run at a time on the same 4-vCPU box, with `sharp` (WebP textures) and `@napi-rs/canvas` (canvas-drawn signs and posters) installed. The scene mirrors the game's 8-light pool; with all 97 tideway lights dawn takes 16.9 s thanks to `DynamicLighting` (see [REPORT §8](docs/REPORT.md#8-a-real-game-the-3d-fps-depot-map)). Most of the memory is the level itself (geometry, physics, decoded textures), not the renderer. Most of dawn's time is shader compilation on the first frame; the second view takes 0.2–1.5 s.

![wasm, js, hq, dawn (columns) for depot, orchard, keel, caldera, saffron, tideway (rows)](docs/img/fps-maps.jpg)

- [docs/REPORT.md](docs/REPORT.md) covers everything we measured and tried.
- [docs/FEATURES.md](docs/FEATURES.md) lists what each backend supports and how it differs from a real browser.

| dawn (reference) | hq |
|---|---|
| ![](docs/img/hard-dawn.png) | ![](docs/img/hard-hq.png) |
| ![](docs/img/features-dawn.png) | ![](docs/img/features-hq.png) |
| ![](docs/img/depot-dawn.png) | ![](docs/img/depot-hq.png) |

| js (Gouraud + textures) | wasm (Gouraud, untextured) |
|---|---|
| ![](docs/img/depot-js.png) | ![](docs/img/depot-wasm.png) |

## Quick start

```bash
npm i three            # peer dependency, >= 0.170
npm i webgpu           # optional: enables the exact `dawn` backend (needs a Vulkan driver, see below)

# one shot, no daemon (three is resolved from the scene's project, or --root=<project>)
node bin/shot.mjs bench/scenes/hard.mjs out.png 512 384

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

- `THREE` is `three/webgpu` by default; pass `--three=core` for plain `three`.
- `TSL` is `three/tsl`, or null.
- Imports inside the module resolve from the module's own location, so scenes can import game code. `.ts`/`.mts` scenes work when the project has tsx.
- three's loaders work without a DOM: `TextureLoader`, `GLTFLoader` (embedded and external images), `HDRLoader`, `OBJLoader`, … read local files. Relative URLs resolve against the caller's cwd, then the scene's folder. PNG is decoded built in; JPEG/WebP/AVIF need `sharp` in the scene's project (without it they render grey). `CanvasTexture` and `document.createElement("canvas")` draw for real with the optional `@napi-rs/canvas`; without it they are blank. Textures are decoded lazily, only when a visible material uses them, and downscaled to `maxtex`.
- `options` in the returned object sets job defaults (`{ scene, camera, options: { w: 960, tm: 'aces' } }`).
- A full game level as a scene module: [bench/scenes/external/fps-depot.mjs](bench/scenes/external/fps-depot.mjs).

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
| `maxtex` | half the output size, rounded up to a power of two (256–2048) | largest texture side after decoding |
| `fresh` | false | daemon: run this job in a fresh worker / dawn process |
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
- **`dawn`** is three itself. Use it for TSL node materials and custom shaders, for anything hq doesn't model, or when the pixels must match the browser exactly. It costs 3× the memory or more (up to ~2 GB for a game level), and the first frame compiles every pipeline (~0.1 s per material on lavapipe). The daemon keeps one dawn process warm, so repeat shots reuse the compiled pipelines.

See [docs/FEATURES.md](docs/FEATURES.md) for the full support matrix.

## The daemon

`bin/bare-three` is a bash and curl client, so no Node process starts per shot. It talks HTTP over a unix socket (`$TMPDIR/bare-three-$UID-<hash of the project root>.sock`, one daemon per project) to `bin/daemon.mjs`. The daemon keeps a pool of pre-warmed worker threads with three, tsx and the wasm module already loaded. A module resolve hook gives every job a fresh copy of the scene and the project's own source, so edited files never go stale, while three stays loaded. A worker is replaced after 25 jobs or when its heap grows past 400 MB.

dawn jobs run one at a time in a separate child process, because Dawn's native memory only goes back at process exit. The child stays warm for repeat shots (three's pipeline cache survives) and is recycled after 12 jobs, above 1 GB RSS, or after 60 s idle.

```
POST /render  {"scene":"a.mjs","out":"a.png","w":640,"h":360,"orbit":4,"cwd":"/where/paths/resolve"}
GET  /render?scene=a.mjs&out=a.png
GET  /health      POST /shutdown
```

| env / flag | default |
|---|---|
| `BARE_THREE_ROOT` / `--root` | `$PWD`: the project whose `three`, `tsx` and `webgpu` are used |
| `BARE_THREE_POOL` / `--pool` | min(2, CPUs − 1) |
| `BARE_THREE_THREE` / `--three` | `webgpu` |
| `BARE_THREE_TSX` / `--tsx` | `1`: register tsx so `.ts`/`.mts` scenes work |
| `BARE_THREE_IDLE` / `--idle` | 600 s |
| `BARE_THREE_TIMEOUT` | 60000 ms per job |
| `BARE_THREE_REUSE`, `BARE_THREE_HEAP_MB` | 25 jobs, 400 MB per worker |
| `BARE_THREE_DAWN_REUSE`, `BARE_THREE_DAWN_RSS_MB`, `BARE_THREE_DAWN_IDLE` | 12 jobs, 1024 MB, 60 s for the dawn child |
| `BARE_THREE_QUEUE` | 64 queued jobs, then 503 |
| `BARE_THREE_MAX_MPX` | 64 megapixels per job (tiles × w × h × ss²) |
| `BARE_THREE_CULL_LIGHTS` | 16: above this many lights, dawn switches to three's `DynamicLighting` (patched, see FEATURES) and hides ranged point/spot lights outside the view |
| `BARE_THREE_DYN_LIGHTS` | `auto`: `0` never uses `DynamicLighting`, `1` always does |
| `BARE_THREE_SOCK` / `--sock`, `BARE_THREE_PORT` / `--port` | socket path, or a TCP port instead |

## The dawn backend and Vulkan on a CPU

`dawn` runs three's real `WebGPURenderer` through Google's Dawn (npm `webgpu`) on Vulkan. Without a GPU it needs a CPU Vulkan driver. One is picked automatically on the main thread, in this order:

1. `VK_ICD_FILENAMES`, if you set it. `BARE_THREE_VK=native` leaves the loader alone for a real GPU.
2. A newer lavapipe fetched by **`bin/get-mesa`** into `~/.cache/bare-three/mesa-<version>/` (Mesa 26.3 + LLVM 21 from the kisak PPA, no root needed, 162 MB): ~15–25% faster than Mesa 25.2.
3. Mesa **lavapipe** from the system (`apt install mesa-vulkan-drivers`), with `LP_NUM_THREADS=2`. About 2× faster than SwiftShader.
4. **SwiftShader** from a Playwright or Chromium install (`/opt/pw-browsers`, `~/.cache/ms-playwright`).

Keep Mesa's shader cache (`~/.cache/mesa_shader_cache`): a cold cache makes first frames 2–3× slower. `BARE_THREE_DAWN_FLAGS` passes Dawn toggles.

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

`runJob` installs the Node loaders for you. When you call a renderer directly, call `installNodeImages(THREE, { loadSharp })` from `src/node-images.mjs` first, then `await prepareImages(scene, { maxSize })` before rendering.

## Repo map

```
src/hq.mjs          deferred per-pixel renderer           src/texture.mjs  samplers, mips, IBL (SH9 + prefiltered)
src/softrender.mjs  JS Gouraud rasterizer                  src/softwasm.mjs + rust/   WASM SIMD rasterizer
src/dawn.mjs        three WebGPURenderer on Dawn           src/job.mjs      job runner (frames, orbit, sheet, ss)
src/node-images.mjs three's loaders in Node, lazy decode   src/child.mjs    the daemon's dawn process
bin/shot.mjs        one-shot CLI                           bin/daemon.mjs + src/worker.mjs + bin/bare-three
bench/              scenes, gallery, Deno wgpu, measure.py test/            render tests against Dawn references
```

- `npm test` compares hq, js and wasm against the Dawn references in `test/ref/`, and runs per-backend regression tests (`test/hq.test.mjs`, `test/raster.test.mjs`, `test/job.test.mjs`).
- `npm run build:wasm` rebuilds the wasm (Rust with the `wasm32-unknown-unknown` target).
