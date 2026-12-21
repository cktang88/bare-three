# What each backend supports

bare-three has four ways to turn a three.js scene into pixels. Three of them are CPU renderers we wrote, which walk three's scene graph themselves. The fourth is three's own `WebGPURenderer`.

| backend | what it is | use it for |
|---|---|---|
| `wasm` | Gouraud (per-vertex lighting) rasterizer, Rust → WASM SIMD | fastest previews: framing, poses, silhouettes, colours, light direction |
| `js` | the same model in plain JS, plus textures and alpha blending | textured previews, anywhere JS runs (browser, Bun, Deno, workers) |
| `hq` | deferred per-pixel PBR in JS: shadows, IBL, transmission | the default: close to three's look (mean error 1–3/255 on our scenes) |
| `dawn` | three's real `WebGPURenderer` on Dawn + Vulkan on the CPU (lavapipe) | TSL / node materials, custom shaders, anything the CPU backends do not model, exact pixels |

`backend=auto` (the default) picks `dawn` when it finds TSL nodes and `webgpu` is installed: on materials (`colorNode`, `positionNode`, …) or on the scene (`backgroundNode`, `environmentNode`, `fogNode`). Otherwise it picks `hq`. The result's `autoReason` says why.

Versions: three r186 and r188 are tested (Dawn references for both in `test/ref/`). hq follows the lighting model of the three version the scene was given (`THREE.REVISION`): r188 changed ambient/hemisphere lighting, multi-bounce AO and LightProbe; anything ≥ 0.170 should work on the CPU backends. dawn needs npm `webgpu` (0.6.x) and a Vulkan driver (see the README).

## Support matrix

✅ supported · ≈ approximated · ❌ ignored (the object or property is skipped; nothing crashes) · — not applicable

### Objects and geometry

| | wasm | js | hq | dawn |
|---|---|---|---|---|
| Mesh, indexed and non-indexed, groups / multi-material, `drawRange` | ✅ | ✅ | ✅ | ✅ |
| InstancedMesh (matrices, colours; per-instance culling) | ✅ | ✅ | ✅ | ✅ |
| BatchedMesh (r186 matrices/colour textures, visibility, geometry ranges) | ✅ | ✅ | ✅ | ✅ |
| SkinnedMesh (positions and normals) | ✅ | ✅ | ✅ | ✅ |
| Morph targets (relative and absolute) | ✅ | ✅ | ✅ | ✅ |
| Interleaved attributes | ✅ | ✅ | ✅ | ✅ |
| Float16BufferAttribute (half-float vertex data) | ✅¹ | ✅¹ | ✅¹ | ✅¹ |
| Line, LineSegments, LineLoop, helpers | ❌ | ❌ | ✅ (1 px, frustum-clipped) | ✅ |
| Points | ❌ | ❌ | ✅ (`points=webgpu` 1 px / `webgl` sized) | ✅ (1 px, as WebGPU) |
| Sprite | ❌ | ❌ | ✅ | ✅ |
| Wireframe materials | ❌ | ❌ | ✅ | ✅ |
| Layers, `visible`, `frustumCulled` | ✅ | ✅ | ✅ | ✅ |
| LOD (`autoUpdate`) | ✅² | ✅² | ✅² | ✅ |
| Clipping planes | ❌ | ❌ | ❌ | ✅ |

¹ bare-three widens them to Float32 once per geometry. three r186 keeps raw half bits in a `Uint16Array` (its WebGPU backend asks for the invalid vertex format `float16x3`, and the CPU backends would read the bits as numbers); r187+ keeps the values in a `Float16Array` (a `Float32Array` where the runtime has none, e.g. Node 22).
² `runJob` calls three's `LOD.update(camera)` before every render, as three's renderers do while projecting.

### Materials

| | wasm | js | hq | dawn |
|---|---|---|---|---|
| MeshBasic | ✅ | ✅ | ✅ | ✅ |
| MeshLambert, MeshPhong | ≈ (as physical) | ≈ | ≈ (as physical, roughness from shininess) | ✅ |
| MeshStandard, MeshPhysical (metalness / roughness) | ≈ (Gouraud GGX) | ≈ | ✅ | ✅ |
| `color`, `emissive`, `opacity`, vertex colours, `flatShading` | ✅ | ✅ | ✅ | ✅ |
| `side` Front / Back / Double (back faces flip the normal) | ✅ | ✅ | ✅ | ✅ |
| `transparent` blending (normal) | ✅ | ✅ | ✅ (back to front, Double: back faces first) | ✅ |
| Other blend modes, `premultipliedAlpha` | ❌ | ❌ | ❌ | ✅ |
| `alphaTest`, `alphaMap` | ❌ | ❌ | ✅ | ✅ |
| `polygonOffset` | ✅ | ✅ | ❌ | ✅ |
| `depthTest`, `depthWrite`, `colorWrite` | ✅ | ✅ | ✅ | ✅ |
| Clearcoat | ❌ | ❌ | ✅ (shaded normal, not the clearcoat normal) | ✅ |
| Transmission, thickness, IOR, attenuation | ❌ | ❌ | ✅ (screen-space, like three) | ✅ |
| Sheen, iridescence, anisotropy, dispersion | ❌ | ❌ | ❌ | ✅ |
| MeshNormalMaterial, MeshDepthMaterial, MeshMatcapMaterial | ❌ | ❌ | ✅ | ✅ |
| ShaderMaterial / RawShaderMaterial (GLSL) | ❌ | ❌ | ❌ | ❌ (WebGPURenderer does not run GLSL) |
| `onBeforeCompile` shader patches | ❌ | ❌ | ❌ | ❌ (ignored by node materials) |
| **TSL / NodeMaterial** (`colorNode`, `positionNode`, `outputNode`, …) | ❌³ | ❌³ | ❌³ | ✅ |

³ The CPU backends fall back to the classic properties (`.color`, `.map`, …). `auto` routes such scenes to dawn.

### Textures

| | wasm | js | hq | dawn |
|---|---|---|---|---|
| `map` | ❌ (base colour only) | ✅ | ✅ | ✅ |
| `normalMap`, `roughnessMap`, `metalnessMap`, `aoMap`, `emissiveMap` | ❌ | ❌ | ✅ | ✅ |
| `bumpMap`, `displacementMap`, `lightMap`, `specularMap` | ❌ | ❌ | ❌ | ✅ |
| Wrap modes (repeat, clamp, mirrored), `texture.matrix` (offset/repeat/rotation), `channel` / uv1 | — | ✅ | ✅ | ✅ |
| Mipmaps / filtering | — | ❌ (nearest texel, level 0) | ✅ trilinear | ✅ |
| Formats: RGBA8 / sRGB, Red, RG, half and float data | — | RGBA8, float | ✅ | ✅ |
| Compressed textures (KTX2, Basis) | ❌ | ❌ | ❌ | ✅ if the scene transcodes them |
| CanvasTexture / 2D canvas drawing | ❌ (base colour only) | ✅ with `@napi-rs/canvas` | ✅ with `@napi-rs/canvas` | ✅ with `@napi-rs/canvas` |
| VideoTexture | ❌ | ❌ | ❌ | ❌ |

### Lights, shadows and environment

| | wasm | js | hq | dawn |
|---|---|---|---|---|
| Ambient, Hemisphere, Directional, Point, Spot (three's physical units and falloff) | ✅ per vertex | ✅ per vertex | ✅ per pixel | ✅ |
| Ambient/Hemisphere specular on Standard/Physical (three r188+) | ❌ (diffuse only) | ❌ (diffuse only) | ✅ on r188+ scenes (no horizon box filter) | ✅ |
| RectAreaLight | ❌ | ❌ | ≈ (as a point light) | ✅ (needs `RectAreaLightTexturesLib.init()`) |
| LightProbe (SH; three r188 deprecated it and no longer evaluates it) | ❌ | ❌ | ✅ on r186/r187 scenes, ignored on r188+ (as three) | r186/r187 only |
| Shadows: directional and spot (PCF, bias, normal bias) | ❌ | ❌ | ✅ | ✅ |
| Shadows: point lights, VSM, shadow intensity | ❌ | ❌ | ❌ | ✅ |
| `scene.environment` IBL (equirect or cube; rotation, intensity) | ❌ | ❌ | ≈ (SH9 irradiance + prefiltered equirect, slightly darker at high roughness than PMREM) | ✅ |
| `scene.background`: colour | ✅ | ✅ | ✅ | ✅ |
| `scene.background`: texture or equirect/cube (blurriness, intensity, rotation) | ❌ (black) | ❌ (black) | ✅ | ✅ |
| Fog, FogExp2 | ✅ | ✅ | ✅ (view-space depth, three's formulas) | ✅ |

### Output

| | wasm | js | hq | dawn |
|---|---|---|---|---|
| Tone mapping (`tm=`) | none, aces | none, aces | none, aces, agx, neutral, reinhard (and linear, cineon via the library) | none, aces |
| Supersampling (`ss=2..4`, averaged in linear light) | ✅ | ✅ | ✅ | ✅ |
| MSAA (`antialias: true`) | — | — | — | ❌ (use `ss`) |
| Post-processing (`PostProcessing`/`RenderPipeline`, bloom, SSR, GTAO, …) | ❌ | ❌ | ❌ | ❌⁴ |
| Compute shaders (`renderer.compute`) | ❌ | ❌ | ❌ | ⁴ |

⁴ bare-three calls `renderer.render(scene, camera)` into a render target. A scene module cannot run its own post chain or compute passes through bare-three yet. If you need that, use the library API (`createDawnRenderer`), which exposes `renderer`.

## Differences from three in a real browser

These apply to **every** backend, dawn included, unless noted otherwise.

- **No tone mapping or output transform from the renderer.** bare-three renders into a render target. three skips the renderer's `toneMapping` and output colour space there, so `renderer.toneMapping` set by game code has no effect. Pass `tm=aces` (or another value) and `exposure=` per job instead. The output is always sRGB-encoded.
- **No DOM.** `runJob` installs Node versions of three's loaders before importing the scene (`src/node-images.mjs`):
  - `TextureLoader`, `ImageLoader`, `ImageBitmapLoader` and `createImageBitmap` decode PNG themselves, and JPEG/WebP/AVIF through `sharp` when the scene's project has it (`npm i sharp`). Without sharp those images are drawn grey, with one warning.
  - `FileLoader` reads local paths, `file:` and `blob:` URLs, so `GLTFLoader` (embedded and external images), `HDRLoader`/`RGBELoader` and `OBJLoader` work on local files.
  - Relative URLs resolve against the caller's cwd, then the scene's folder. In a browser they would resolve against the page.
  - **Decoding is lazy and downscaled.** Only textures used by visible materials are decoded, right before rendering. They are capped at `maxtex` (default: half the output's longest side, rounded up to a power of two, between 256 and 2048). A 640×360 shot never decodes 4k textures. Set `maxtex=4096` if you need texel-exact close-ups.
  - `document.createElement('canvas')` and `OffscreenCanvas` get a real 2D context (Skia) when `@napi-rs/canvas` is installed in the scene's project or in bare-three; CanvasTextures are snapshotted right before rendering. Without it, canvases draw nothing (a stub context, so scenes still load).
- **Animation time.** There is no real clock. Drive state from the scene module's `frames: [{ t, before(t) }]` (call `mixer.setTime(t)`, set uniforms, move bones), not from `requestAnimationFrame`. dawn has a 16 ms `setTimeout` rAF polyfill only so three's internals don't crash.
- **devicePixelRatio is 1** and the canvas is fake. Use `w`/`h`/`ss` for size and quality.
- **Lighting scale** matches three's physically based units (`useLegacyLights` is gone since r165). Old scenes tuned for legacy intensities look dark everywhere, including in the browser.
- **Precision.** dawn on lavapipe computes in IEEE float like a GPU. three on Deno's wgpu (a different WebGPU implementation) matched it within MAE 0.42 on our scenes. Real GPUs can differ slightly (derivatives, `fwidth`, mip selection at grazing angles).
- **In headless Chromium**, WebGPU without a GPU always runs on SwiftShader, which is about 2× slower than lavapipe, and needs special flags (see REPORT §1).

## dawn specifics

- **The first frame is shader compilation.** On a game level with ~40 materials that is ~12 s on lavapipe, ~100 ms per pipeline. Repeat renders are faster:
  - **Mesa's disk cache** (`~/.cache/mesa_shader_cache`) speeds up later processes 2–3×. Do not point `XDG_CACHE_HOME` at a throwaway directory.
  - **The daemon's warm dawn child** keeps three's pipeline cache: a repeat render of the hard scene goes from ~1.25 s to ~0.64 s. Because of three's uniform layout, a second render of a new scene still recompiles about half its pipelines; from the third render on, everything is cached.
- **Textures we decoded** are uploaded as data textures with a CPU-built mip chain and rows pre-flipped. three r186 would otherwise run two render passes per mip level to flip them on the GPU, plus one per level for mips; that saved 2+ s on the depot level.
- **Memory.** Dawn plus lavapipe costs 250–400 MB for small scenes and up to ~2 GB on a full game level, and only process exit gives it back. The daemon runs dawn in one child process at a time. It recycles the child above `BARE_THREE_DAWN_RSS_MB` (1024) or after `BARE_THREE_DAWN_REUSE` (12) jobs, and the child exits after `BARE_THREE_DAWN_IDLE` (60 s) idle.
- **r186:** `renderer.init()` starts a frame loop that resets `renderer.info` every tick; bare-three stops it. **r188:** bare-three sets `frameAutoUpdate = false` and calls `updateFrame()` per render.
- **Lights cost compile time.** three's WebGPU backend compiles every visible light into every lit shader; ~100 point lights made each pipeline 4× slower (tideway: 61 s first frame). Above 16 lights without shadows, dawn switches to three's `DynamicLighting` addon (r184+; lights in uniform arrays read in a loop, one shader for any light set; `BARE_THREE_DYN_LIGHTS=0|1` forces it) and hides ranged point/spot lights whose range misses the view (`BARE_THREE_CULL_LIGHTS`); both are exact. tideway with 97 lights: 60 s → 17 s. **Gotcha if you use `DynamicLighting` yourself on r184–r186**: it drops the material's environment (IBL), light map, AO map and GI, so scenes with `scene.environment` render much darker. Fixed upstream in r187; `src/dynlights.mjs` has a drop-in fix. Below 16 lights the unrolled default is faster.
- `BARE_THREE_DAWN_FLAGS` passes Dawn toggles, e.g. `enable-dawn-features=skip_validation`. None helped measurably.
- lavapipe prints `maxDynamicUniformBuffersPerPipelineLayout artificially reduced` warnings; they are harmless.

## CPU backend specifics

- **hq**:
  - Five passes: shadow maps, G-buffer, shading, forward (transparent/transmissive, lines), tone map.
  - Textures are stored 8-bit and sampled through an sRGB lookup table; mips are built on first use.
  - Shadow maps are reused while lights and casters do not move.
  - Opaque objects are drawn front to back, and meshes and instances are culled by bounding sphere.
  - Steady frames: ~250 ms on the hard scene at 512×384, ~0.5–0.7 s on the full depot level at 640×360.
- **js / wasm**:
  - Lighting is per vertex, so specular highlights are only as sharp as the mesh is dense.
  - There are no shadows or environment lighting: scenes lit mostly by IBL look dark, and the depot's sky is black.
  - `stats.triangles` counts only triangles that were drawn (front-facing and on screen).
- **The wasm heap** compacts itself. Geometry is uploaded once per attribute version; skinned and morphed meshes are re-uploaded each frame.

## Known gaps worth knowing

- TSL on the CPU (a NodeBuilder that emits JS) is not built; TSL scenes need dawn.
- Point-light shadows, sheen, iridescence, anisotropy, clipping planes and post-processing exist only on dawn, and post-processing not even there yet.
- Lines, points and sprites are not drawn by js/wasm.
