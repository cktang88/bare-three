# bare-three: report

**Goal.** Many AI agents on a shared CPU-only Linux box (4 vCPU Xeon, AVX-512, 15 GB RAM, no GPU) want to:

- spin up a three.js scene,
- step through a few animation states or camera angles,
- save screenshots.

**Target.** 100k vertices in under 1 s and under 100 MB of RAM per shot (first ask: 50 MB). The same scenes should keep working in Chromium with a real GPU.

This report records everything we tried, with the measurements. Numbers are wall time from process spawn to exit and peak RSS, measured with `bench/measure.py` (`bench/measure_tree.py` for process trees). They come from a box shared with other agents, so expect ±15–30% noise. Medians of 3 runs unless noted.

- [FEATURES.md](FEATURES.md) lists what each backend supports.
- [research/](research/) holds the version and flag research notes.

## TL;DR

| Approach | knots: 100k verts, 3 frames | Peak memory | Verdict |
|---|---|---|---|
| **Chromium + Playwright, WebGL** (what agents do today) | 1.1–1.7 s | 334–409 MB PSS (589–651 MB summed RSS, 7 processes) | baseline |
| **Chromium + Playwright, WebGPU** (SwiftShader) | 2.0 s | 381–473 MB PSS | needs non-obvious flags, see below |
| Chromium via a vite dev server | 2.1–2.8 s | 466–640 MB PSS | what a scaffolded agent typically does |
| three WebGPURenderer on **Dawn in Node** + SwiftShader | 1.1 s (first frame 1.8 s on hard) | 257–364 MB | exact, heavy |
| same, on **Mesa lavapipe** (`dawn` backend) | 0.53 s | 231–368 MB | 2× faster than SwiftShader; exact; TSL |
| three on **Deno's wgpu** + lavapipe | 0.40–0.49 s | 194–283 MB | works; first frame 1.9 s on hard |
| **`wasm`**: Rust/WASM SIMD Gouraud rasterizer | **0.16–0.31 s** | **62–97 MB** | fastest; untextured |
| **`js`**: JS Gouraud rasterizer with textures | 0.29–0.46 s | 75–101 MB | portable |
| **`hq`**: JS deferred per-pixel PBR (IBL, shadows, transmission) | 0.8–1.2 s | 95–133 MB | close to three (MAE 1–3/255) |
| any backend through the **warm daemon** (curl client) | **~95 ms** per warm shot (wasm) | daemon ~170–200 MB PSS for 2 workers, shared by all agents | the agent path |

**A real game level** (the 3d-fps "Depot" map: ~170k triangles in two views, BatchedMesh, 127 WebP textures, HDR environment, shadows; 2 views at 640×360; see §8):

| approach | wall | peak memory |
|---|---|---|
| the game's own Playwright screenshot harness in headless Chromium | 116 s | 4.9 GB PSS (12 processes) |
| `dawn` (three WebGPURenderer, textures) | 15 s | 1.8 GB |
| `hq` (textures, IBL, shadows) | 6.4–6.9 s | 735–745 MB |
| `js` (textures, Gouraud) | 7.2 s (3.9 s without textures) | 722 MB (376 MB) |
| `wasm` (Gouraud, untextured) | 2.8 s | 435 MB |

So we have a ~10× faster, ~5× lighter screenshot path than Chromium for previews. The `hq` path is close to three's own PBR output, and three's real WebGPURenderer remains available via `dawn` for exactness and TSL.

## 1. Baseline: three.js in headless Chromium, the way agents do it today

`bench/chromium/shot.mjs` has two variants:

- the lean one: a 30-line `node:http` static server and an importmap;
- the common scaffold: a `vite` dev server.

Both drive Playwright's Chromium (build 1243, `chromium_headless_shell`). The page creates `WebGLRenderer` or `WebGPURenderer`, renders each frame, and takes `locator('canvas').screenshot()`. Memory is the summed PSS of the whole process tree (browser, GPU, renderer, network, …), sampled every 50 ms.

| scene | renderer | server | wall | peak PSS | summed RSS |
|---|---|---|---|---|---|
| knots100k | WebGL | static | 1.1–1.7 s | 334–350 MB | 589–603 MB |
| knots100k | WebGL | vite | 2.8 s | 573 MB | 838 MB |
| knots100k | WebGPU | static | 2.0 s | 381 MB | 644 MB |
| knots100k | WebGPU | vite | 2.1 s | 560 MB | 808 MB |
| hard | WebGL | static | 3.1 s | 409 MB | 651 MB |
| hard | WebGPU | static | 3.8 s | 473 MB | 715 MB |
| features | WebGL | static | 3.3 s | 373 MB | 629 MB |
| features | WebGPU | vite | 4.6 s | 633 MB | 884 MB |

Where the time goes (knots, WebGL, static): server 0.2 s, browser launch 0.1–0.15 s, page and three load 0.25–0.5 s, frames plus screenshots 0.5–0.6 s. Element screenshots cost ~150 ms each, because each one is a compositor round trip.

**Gotcha: WebGPU in headless Chromium without a GPU.**

- `navigator.gpu` exists only in a secure context (http://127.0.0.1 is fine; `about:blank` and `data:` are not).
- The "obvious" flags give you an adapter and a device:
  `--enable-unsafe-webgpu --use-webgpu-adapter=swiftshader --enable-unsafe-swiftshader`, optionally with `--enable-features=Vulkan`.
- But the GPU instance is dropped on the **first canvas present** (`OperationError: Instance dropped in popErrorScope`).
- What works is compositing through ANGLE on SwiftShader Vulkan:
  `--use-angle=vulkan --use-vulkan=swiftshader --enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE`.
- These combinations fail the same way: in-process GPU, no sandbox, `--disable-vulkan-surface`, Skia Graphite, ignoring the GPU blocklist, and full Chromium in new headless mode.
- WebGL needs `--enable-unsafe-swiftshader` on recent Chromium; without it there is no software GL.
- Chromium will not use the system's lavapipe: even with `--use-vulkan=native` and `VK_ICD_FILENAMES` pointing at lavapipe, the adapter is still `google/swiftshader`. In-browser WebGPU on a CPU box is therefore always SwiftShader, which is about 2× slower than lavapipe under Dawn in Node.

## 2. three's real WebGPURenderer in Node (the `dawn` backend)

- **Setup.** The npm `webgpu` package (Google's dawn.node, 0.6.2) gives Node a `navigator.gpu`, with three r186 `three/webgpu` on top. `src/dawn.mjs` installs a fake canvas and a rAF polyfill, renders into a HalfFloat `RenderTarget`, reads it back, and applies ACES and sRGB on the CPU.
- **Vulkan driver.** Chromium's **SwiftShader** ICD, or Mesa's **lavapipe** (`apt install mesa-vulkan-drivers`).
- **Driver A/B on the hard scene.** lavapipe is the default now (`pickIcd`).

  | driver | wall | first frame | steady frame | RSS |
  |---|---|---|---|---|
  | SwiftShader | 2.4–2.8 s | ~1.8 s | ~190 ms | 340–364 MB |
  | lavapipe (Mesa 25.2.8) | 1.3–1.6 s | ~0.85 s | 50–70 ms | ~335 MB |
  | lavapipe (Mesa 26.3.2 + LLVM 21, via `bin/get-mesa`) | 1.1–1.3 s | ~0.7–0.8 s | 38–48 ms | ~350 MB |

  - On knots, steady frames take 36 ms on lavapipe vs 110 ms on SwiftShader.
  - On the many-pipeline `features` scene: lavapipe 1.4 s, SwiftShader 3.1 s.
  - `LP_NUM_THREADS=2` is best on 4 vCPU.
- **The first frame is shader compilation.**
  - Mesa keeps compiled shaders on disk (`~/.cache/mesa_shader_cache`). A cold cache costs 2–3.3× more: features takes 5.2 s cold vs 1.6 s warm.
  - Even with `create(['backend=null'])` (no driver compile at all), the first frame takes 0.55–0.95 s. That remaining time is three's node builder plus Tint.
  - dawn.node has no cross-process pipeline cache.
  - `compileAsync()` made things worse on r186.
  - On a full game level (§8) the first frame takes ~12 s. Per call: `createRenderPipeline` ~90–110 ms for each of ~40 materials (lavapipe's NIR/LLVM work; the Mesa cache barely changes it, so it is not just codegen), the first render pass ~1.3 s (one-time driver setup), node building ~1 s, GC ~1.2 s.
  - **Texture uploads were the other big cost.** For data textures three r186 flips rows on the GPU (two render passes per mip level) and builds mips with one pass per level: ~1,700 render passes and 3,500 texture views for 172 textures. bare-three now flips rows and box-filters the mip chain (in linear light for sRGB) on the CPU for images it decoded itself: first frame 14.6 → 12.4 s, same image (mean diff 0.44/255).
  - SwiftShader is ~2.5× slower than lavapipe on that level (32.8 s vs 13.3 s first frame, one view), at about the same memory.
- **Things that did nothing measurable:**
  - Dawn toggles `skip_validation` and `disable_robustness`;
  - `LP_NATIVE_VECTOR_WIDTH=128` (and **512 segfaults** on Mesa 25.2);
  - `GALLIVM_PERF=nopt`, which only helps a cold cache;
  - `NODEVICE_SELECT`, `VK_LOADER_LAYERS_DISABLE`.
- **Gotchas:**
  - `VK_ICD_FILENAMES` must be set in the **main thread** before Dawn loads. A worker thread's `process.env` is a copy the native Vulkan loader never sees: in a worker, Dawn silently finds no adapter, and three falls back to its WebGL2 backend, which then fails with `getSupportedExtensions` of null.
  - Dawn keeps the event loop alive, so call `process.exit` when done.
  - Each Dawn device holds ~7 MB of native memory that is not freed when a worker thread ends, and a game level can hold ~2 GB until exit. The daemon runs dawn jobs in one child process, kept warm under limits (§6).
  - Half-float vertex attributes (`Float16BufferAttribute`, common in compacted glTF) make three r186's WebGPU backend request the invalid vertex format `float16x3`. bare-three widens them to Float32 for every backend (the CPU backends read raw half bits before: white speckles on the depot's metal parts).
  - In r186, `renderer.init()` starts an internal frame loop that, through a rAF polyfill, resets `renderer.info` every tick, so triangle counts read as 0. Stop it (`renderer._animation.stop()`), or on r188 set `frameAutoUpdate = false`.
  - Render targets get no tone mapping or output colour-space transform (a three convention). An UnsignedByte target stores linear values, so encode to sRGB on readback.
  - lavapipe prints `maxDynamicUniformBuffersPerPipelineLayout artificially reduced` warnings; they are harmless.

### Deno's built-in WebGPU (wgpu) instead of Dawn

`bench/deno-webgpu.mjs` runs three's `WebGPURenderer` on Deno 2.9's `navigator.gpu` (wgpu) with lavapipe.

| scene | wall | RSS | frames |
|---|---|---|---|
| knots | 0.40–0.49 s | 194–203 MB | 146–225 ms, then 40–47 ms |
| hard | 2.3 s | 283 MB | first frame 1.9 s |

- It is pixel-identical within MAE 0.42 of the Dawn reference.
- It needs a rAF polyfill and an sRGB encode on readback.
- Deno 2.9 no longer needs `--unstable-webgpu`.

It is lighter than Dawn in Node, but the first-frame compile is slower, and the scene ecosystem (tsx, project imports) is Node's.

## 3. Lighter runtimes

Bare runtimes and with three imported:

| runtime | bare | + three | + three/webgpu |
|---|---|---|---|
| Node 22 | 36 MB | 46–47 MB | 57 MB |
| Bun 1.4 | 13 MB | 33 MB | |
| Deno 2.9 | 30 MB | 79 MB | 99 MB |

Full renders, 512×384, 3 frames:

| scene/backend | Node 22 | Bun 1.4 | Deno 2.9 |
|---|---|---|---|
| knots wasm | 0.24 s, 71 MB | 0.27 s, 68 MB | 0.23 s, 82 MB |
| knots js | 0.38 s, 75 MB | 0.28 s, 69 MB | 0.26 s, 83 MB |
| knots hq | 0.88 s, 83 MB | 0.68 s, 92 MB | 0.52 s, 98 MB |
| hard wasm | 0.28 s, 81 MB | 0.25 s, 82 MB | 0.20 s, 91 MB |
| hard js | 0.46 s, 89 MB | 0.34 s, 74 MB | 0.31 s, 101 MB |
| hard hq | 1.63 s, 125 MB | 1.44 s, 128 MB | 1.17 s, 136 MB |

Newest versions (Node 26.15.1 LTS, Bun 1.5.0), measured under load:

- **Node 26** is 15–25% faster on the per-pixel `hq` path (hard: 1.35–1.47 s vs 1.61–1.79 s), the same on wasm and js, and uses 10–15 MB more RSS.
- **Bun 1.5** is faster than 1.4 (hq hard 1.39 s) and still the lightest.
- See [research/runtimes.md](research/runtimes.md).

**V8 and runtime flags:**

- `--max-semi-space-size=1` trims a few MB. The daemon uses it.
- `--single-threaded` trims more on Node 22 but makes Node 26 **slower** (wasm 233 → 307 ms).
- `--jitless` and `--lite-mode` disable WebAssembly (the process exits) and make JS ~20× slower: unusable.
- `--v8-pool-size=0` is slower.
- `bun --smol` helps light jobs (knots wasm 78 MB) but slows hq by 30%.
- For Deno: `DENO_V8_FLAGS=--max-semi-space-size=1,--single-threaded` cuts 107 → 65 MB.

**Startup tricks:**

- An esbuild tree-shaken bundle of three with Node flags: 56 MB, 0.33 s.
- `NODE_COMPILE_CACHE`: no gain on unbundled ESM in our runs; 113 → 81 ms once three is bundled (Node 26).
- A Node user-land **startup snapshot** with three preloaded (`--build-snapshot` from a CJS bundle) imports three in 63 ms vs 134 ms. The constraints make it a poor fit for arbitrary scene modules:
  - no dynamic `import()`;
  - scenes must be `require`d;
  - the blob is tied to one Node binary.
- `bun build --compile --bytecode`: 52 ms, 41 MB to a ready three.
- The **daemon** makes all of these moot for repeated shots (see §6).
- tsx adds ~20 MB, and Node's own TypeScript stripping (amaro) also ~20 MB.

## 4. Custom CPU rasterizers

The renderers walk three's scene graph directly: matrices, `getVertexPosition` for skinning and morphs, instancing, groups, lights and materials.

### `js`: Gouraud in plain JS (`src/softrender.mjs`)

- Per-vertex lighting in three's physical units: Lambert/π plus GGX specular, hemisphere, ambient, directional, point and spot lights.
- An edge-function rasterizer that solves each row's covered span analytically (no per-pixel inside test).
- Zero allocations in the hot paths; textures and alpha blending.
- knots100k steady frames:

  | resolution | frame |
  |---|---|
  | 512×384 | 35–40 ms |
  | 1280×720 | ~50 ms |
  | 2560×1440 | ~90 ms |

### `wasm`: Rust no_std + SIMD128 (`rust/src/lib.rs`, 14 KB `.wasm`)

- Vertex transform and shading plus raster in WebAssembly.
- 4-pixel spans with `v128_bitselect` for the depth and colour writes.
- Geometry is uploaded once per attribute version.
- knots100k steady frames:

  | resolution | frame |
  |---|---|
  | 512×384 | 18–20 ms |
  | 1280×720 | ~31 ms |
  | 2560×1440 | ~70 ms |

- First frame 25 ms, vs 123 ms for JS.
- One-shot wall time is 0.24 s at 62 MB with lean Node flags.
- Gotchas:
  - `__heap_base` is not exported from a Rust cdylib, so the JS allocator must start at the initial memory size, or it overwrites Rust statics (we hit an out-of-bounds access in `shade` from exactly this).
  - Relaxed SIMD ships unflagged in V8 but was not needed.

### `hq`: deferred per-pixel PBR in JS (`src/hq.mjs` + `src/texture.mjs`)

The pipeline is shadow maps → G-buffer → full-screen shading → forward pass (transparency, transmission) → tone map:

- **Direct lighting:** three's `BRDF_GGX`, `DFGApprox` and multi-scattering, physical light units, and PCF shadows with normal-offset bias.
- **IBL from `scene.environment`:** SH9 irradiance plus a 6-level prefiltered equirect radiance stack. This approximates three's PMREM and is slightly darker at high roughness.
- **Transmission:** screen-space, sampling the opaque HDR image along a refracted ray, the same approach as three.
- **Textures:** trilinear mips, all wrap modes, `texture.matrix`, `channel`/uv1, and normal maps (three's `perturbNormal2Arb`).
- **Also drawn:** clearcoat, lines, points, sprites and helpers.

The first version took ~620 ms per frame on the hard scene. Moving closures out of loops and removing per-pixel allocations brought it to ~270 ms.

**Fidelity against three's real WebGPURenderer on Dawn** (MAE in 8-bit levels; % of pixels off by more than 32):

| scene | hq | js | wasm |
|---|---|---|---|
| knots | 1.19 | 1.50 | 1.50 (0.07%) |
| features | 2.36 (1.63%) | – | 7.74 (10.3%) |
| hard | 3.15 (1.88%) | – | – |

The big remaining hq difference is TSL node graphs, which are not evaluated; `auto` routes those scenes to `dawn`.

## 5. Ideas researched but not built

- **headless-gl** (WebGL1 only; a WebGL2 release candidate exists) with three's WebGLRenderer. It needs Mesa GL (llvmpipe), so the cost is similar to lavapipe. It doesn't help with WebGPU or TSL.
- **Rust wgpu or Filament/bgfx ports.** This would mean rewriting three's renderer, and we would lose fidelity with three.
- **three-software-renderer / CanvasRenderer.** Unmaintained, and far from today's materials.
- **A TSL → JS compiler** (a NodeBuilder that emits JS for the CPU backends). This is the way to get TSL without Dawn; future work.
- **Porting hq's shading to WASM SIMD.** Expected ~5× faster; future work.
- **Measuring PSS vs RSS.** RSS double counts shared pages (Chromium's processes share a lot), so we report PSS for process trees.

## 6. The warm daemon

`bin/bare-three` is a bash + curl client talking to `bin/daemon.mjs` over a unix socket. The daemon holds a pool of pre-warmed `worker_threads`, each with three, tsx and the wasm module loaded.

**Freshness without re-imports.** Every job needs a fresh copy of the scene and of the project's own source, because agents edit files between shots. A synchronous `module.registerHooks` resolve hook (Node ≥ 22.15) appends `?bt=<job>` to every `file:` URL outside `node_modules`. Each job therefore gets a new graph for scene and project code, while three and tsx stay loaded. Workers are retired after 25 jobs, or once their heap grows, because old graphs can't be unloaded.

Before this, each job used a new worker. The warm-up then cost ~220 ms of CPU per shot.

| | before | after |
|---|---|---|
| warm sequential shot (knots wasm 256×192) | ~195 ms | **~95 ms** wall |

**Other measurements:**
- With the tower-defense game's own `.mts` scene, which imports game code through tsx, jobs take 300–350 ms; most of that is the scene's own code.
- dawn jobs run one at a time in a child process, so the daemon's own RSS stays at ~125–175 MB. The child is now **kept warm**: three's program and pipeline caches and Dawn's device survive between jobs. A repeat dawn render of the hard scene drops from ~1.25 s to ~0.64 s, with identical output. The child is replaced after 12 jobs (`BARE_THREE_DAWN_REUSE`), above 1 GB RSS (`BARE_THREE_DAWN_RSS_MB`), after an error or a `fresh` job, and it exits after 60 s idle (`BARE_THREE_DAWN_IDLE`), so a big level never parks 2 GB on a shared box.
- Gotcha found on the way: three's uniform struct layout for the first scene a renderer ever builds differs from later builds of the same materials (the order of `cameraWorldMatrix` in the render uniform group). A second render of the depot recompiled 27 of 62 programs; from the third render on, none.
- Workers kept the undecoded image placeholders of old jobs alive (a leak with reuse); they are now dropped after every job.
- Before the review fixes, 6 concurrent requests on pool 3 took 1.19 s.

**Hardening from code review:**
- One daemon per project root (the socket name hashes the root).
- An `flock` stops two first calls from starting rival daemons.
- The daemon never unlinks another daemon's socket.
- When a worker crashes, the job fails at once instead of after the 60 s timeout.
- The queue is capped, and a job whose client went away is dropped.
- Shutdown is graceful.
- Jobs are capped at a pixel budget.
- PNG writes are atomic.

**Tried and rejected: tsx's `tsImport` to re-import scenes in a long-lived worker.** It took 330 ms per import, it leaks 15–40 MB per import, and it does not refresh transitive imports.

## 7. Code review

Three reviewers read every file. Each finding was reproduced or traced before it was fixed; the fixes are in the git history. Highlights:

**JS and WASM rasterizers:**
- They ignored WebGPU's z∈[0,1] clip convention (cameras used by WebGPURenderer carry `coordinateSystem = 2001`).
- BackSide and mirrored flat-shaded normals were wrong.
- Textures ignored `material.color`.
- The wasm cache never refreshed interleaved attributes, and the wasm allocator never freed memory.
- There was no top-left fill rule.
- wasm did no frustum culling.

**hq:**
- Material-id overflow at 65,535 instances.
- Lines vanished when near-clipped.
- Environment and background rotation were inverted.
- `receiveShadow` was ignored.
- Skinned normals stayed in the bind pose.
- The ortho view vector was wrong.
- `flipY` was ignored on HDR environments.
- Fog used Euclidean distance.
- The light falloff clamp differed from three's.
- Per-instance overhead was ~7 µs.

**Daemon:** see §6.

**PNG:**
- A SWAR Up filter.
- `zlib.crc32`.
- Deflate level 1 is about 2× faster than level 3, for ~7% bigger files.

**Second round, after the review fixes** (two agents on the renderers, test suites `test/raster.test.mjs` (33 tests) and `test/hq.test.mjs` (18), each failing on the old code):

- js/wasm: WebGPU depth convention everywhere, far-plane rejection, LessEqual; BackSide/DoubleSide normals and back colour; skinned/morphed normals; watertight top-left fill in f32; perspective-correct vertex colour; MirroredRepeat, `texture.matrix`, float textures; `polygonOffset`; per-draw light culling (SIMD pre-test in Rust); per-instance culling; BatchedMesh. wasm heap growth over 300 frames of new geometry: 22.9 MB → ~7 MB.
- hq: instancing past 65,535; lines clipped against all six planes; env/background rotation for every Euler order; shadows honour layers, `drawRange`, alphaTest, [0,1] depth; AgX and Cineon; MeshDepthMaterial; Red/RG/half/Uint16 textures; 8-bit texture storage with an sRGB LUT and lazy mips; shadow-map reuse; front-to-back opaque order; BatchedMesh.
- Timing at 512×384 (warm frames): wasm knots 18.8 → 16.1 ms, hard 13.4 → 9.2 ms; js hard 32.6 → 23.5 ms; hq ~1.2–1.5× faster on hard, ~2× on knots. Fidelity vs Dawn: hq features 2.36 → 2.26, hard 3.15 → 3.11; wasm features 7.74 → 7.79.

**Compatibility fixes from rendering a real game (§8):** half-float attributes on every backend, LOD levels on the CPU backends (they drew every level), three's loaders on local files without a DOM (`FileLoader`, so `GLTFLoader` and `HDRLoader` work; `blob:` URLs for embedded glTF images), sharp loaded only when a texture is decoded, missing sharp → grey textures and a warning instead of a failed job.

## 8. A real game: the 3d-fps "Depot" map

`bench/scenes/external/fps-depot.mjs` builds a level of the 3d-fps game (a separate repo, three r186) with the game's own code: asset loader, physics, level builder and materials. It overrides only the game's GLB/texture loading with bare-three's Node loaders, and adds the game's HDR environment, sun with a 2048² shadow map, hemisphere light and fog. Two camera views at 640×360. The CPU rasterizers draw ~170k triangles for the two views; WebGPU counts 1.36M (shadow passes included, no per-object culling for the 2048² sun shadow), 37 BatchedMeshes with 288 instances, 127 WebP textures (2k), a DataArrayTexture detail layer and ~40 distinct materials. Some materials patch shaders with `onBeforeCompile`, which WebGPURenderer and all our backends ignore.

**Baseline.** The game's own screenshot tool (Playwright + Chromium + vite, WebGPU on SwiftShader) took **115.8 s** and **4.9 GB PSS** across 12 processes for the same two views; 55.8 s of that is loading the level.

**bare-three** (wall from spawn to exit, peak RSS; level build ~2.3–2.7 s of each):

| backend | first frame | second view | wall | peak RSS | notes |
|---|---|---|---|---|---|
| wasm | 0.21–0.27 s | 57–87 ms | 2.8–3.3 s | 435 MB (410 without textures) | no textures, no sky (Gouraud, no IBL) |
| js | 0.78 s | 0.27 s | 7.2 s (3.9 s without textures) | 722 MB (376 MB) | textures sampled nearest, no IBL |
| hq | 1.3–1.6 s | 0.56–0.7 s | 6.4–6.9 s | 735–745 MB (418 MB) | IBL, shadows, BatchedMesh |
| dawn | 9.0 s | 1.5 s | 15.3 s | 1.84 GB | three itself; most of the first frame is pipeline compilation |

![](img/depot-dawn.png)
![](img/depot-hq.png)

How we got there:

- **Lazy, downscaled texture decoding** (`src/node-images.mjs`). Loaders return placeholders with the size read from the file header. Before rendering, only textures of visible materials are decoded, capped at `maxtex` (half the output size, rounded to a power of two). Eager full-size decoding of the 127 2k WebPs cost 1.1 GB of pixels and 5.2 s; lazy decoding cost ~100 MB and ~1.9 s (4 at a time through sharp).
- **hq**: 8-bit texture storage instead of float (3.75 GB → 0.74 GB), BatchedMesh support (the batched buildings were missing), shadow-map reuse between views (117 ms → 0.5 ms), first frame 10.5 s → 1.3–1.6 s.
- **js/wasm**: per-object overhead (1.4 s per frame) went into culling, multi-material ranges and lazy shading; wasm first frame 1.7 s → 0.2 s. wasm no longer loads sharp at all (578 → 435 MB).
- **dawn**: Float16 vertex data fix (it crashed before), CPU flip and mip chain (14.6 → 12.4 s first frame), uploaded pixels freed right after upload, the game's light pool (12.4 → 9.0 s, below), the warm daemon child for repeat shots. three **r188** did not change the first frame (18.5 s on that run vs 16 s on r186, within noise).

**Lights are the hidden cost of WebGPU shaders.** three's WebGPU backend compiles every visible light into every lit material's shader. The game has 24 point lights in the depot and 97 in tideway. With all 97, each pipeline took ~400 ms on lavapipe (vs ~100 ms), and tideway's first frame took **61 s at 3.2 GB**.
- The game never renders them all: `render/LightPool.js` copies the 8 most relevant lit lights in or near the view into 8 fixed physical lights each frame. The scene module now does the same (`FPS_LIGHTS=8`, the default; `all` to disable). Tideway's first frame drops to **11.3 s**, its second view from 15.5 s to **0.14 s** (the light set, and so every shader, stays the same), and peak memory to **1.84 GB**.
- For any scene, dawn now hides point and spot lights whose range sphere misses the view frustum. This is exact (bit-identical on tideway), but it changes the light set from view to view, which forces recompiles. So it only applies above 16 ranged lights (`BARE_THREE_CULL_LIGHTS`). With the pool, the culling cost the second view 5 s.
- **three's `DynamicLighting` addon, with a fix, is the real answer** (`src/dynlights.mjs`). It puts lights without shadows into uniform arrays read in a loop, so a lit shader no longer depends on how many lights there are, or which. Above 16 batchable lights dawn now switches to it automatically (`BARE_THREE_DYN_LIGHTS=0|1` forces it off or on).
  - **The darkening was an upstream bug.** A first try rendered tideway's hall 35/255 darker. Bisecting on small scenes showed every light type, shadows, fog and physical materials match exactly, but adding `scene.environment` reproduced it: with the addon, the image-based light disappears completely. three's base `LightsNode.setupLightsNode()` merges `builder.context.materialLightings` into its list: the material's environment (IBL), light map, AO map and GI nodes. In r184–r186, `DynamicLightsNode` overrides that method and builds its list from the scene's lights only, so they are dropped. r187 rewrote the method to call `super.setupLightsNode()`, which fixed it (unannounced). bare-three subclasses the node and adds missing material lightings back, a no-op on r187+.
  - **Result**, tideway with all 97 lights, 2 views at 480×270: **60 s / 3.2 GB → 16.9 s / 1.86 GB**, pixels identical; the second view takes **0.24 s** instead of 20.7 s, because view-dependent light culling no longer recompiles anything. That beats the game's 8-light pool (19 s) while lighting with every light. With only 8 lights the loop is slower than unrolled code (first frame 17.9 s vs 13.6 s), hence the threshold.
  - `test/dawn.test.mjs` renders a scene with 24 point lights, an environment map, a light map, a shadowed sun and fog both ways (max 6 levels apart, mean 0.02: the loop sums in another float order). Pointed at a r186 install (`THREE_R186_ROOT`), it fails without the fix (mean 35.7).

**All six maps** (480×270, 2 views, one run at a time; wall time from spawn to exit including the 1.5–7 s level build, and peak RSS; `sharp` and `@napi-rs/canvas` installed):

| map | point lights | wasm | js | hq | dawn |
|---|---|---|---|---|---|
| depot | 24 | 4.1 s, 496 MB | 5.7 s, 644 MB | 7.0 s, 658 MB | 15.6 s, 1.53 GB |
| orchard | | 2.6 s, 388 MB | 3.8 s, 488 MB | 4.8 s, 502 MB | 10.1 s, 1.25 GB |
| keel | | 2.2 s, 318 MB | 3.1 s, 407 MB | 3.9 s, 417 MB | 9.4 s, 1.14 GB |
| caldera | | 2.2 s, 368 MB | 3.2 s, 460 MB | 4.5 s, 485 MB | 9.9 s, 1.20 GB |
| saffron | | 2.7 s, 389 MB | 4.0 s, 485 MB | 4.6 s, 520 MB | 11.1 s, 1.29 GB |
| tideway | 97 | 8.6 s, 822 MB | 9.4 s, 973 MB | 9.8 s, 946 MB | 20.5 s, 1.95 GB (light pool); 16.9 s, 1.86 GB with all 97 lights via `DynamicLighting` (was 69 s, 3.2 GB) |

![](img/fps-maps.jpg)

Every map renders on every CPU backend. Canvas-2D textures (saffron's banners and rugs) need `@napi-rs/canvas`. Without it they are blank, which is what showed up as white rectangles.

