# three / Dawn / Vulkan versions and tuning (research, 2026-12-21)

## Versions

| Component | Was | Latest | Notes |
|---|---|---|---|
| three | 0.186.1 | 0.188.0 | r187: 30 Oct; r188: 21 Dec |
| npm `webgpu` (dawn.node) | 0.6.2 | 0.6.2 | latest, released 2 Oct |
| Mesa (lavapipe) | 25.2.8 with LLVM 20 (Ubuntu 24.04) | 26.3.2 (9 Dec) | kisak-mesa PPA ships 26.3.2 for noble with LLVM 21; the oibaf PPA is suspended |
| SwiftShader | Chromium-1243 build (Subzero) | no releases | build from source |
| Vulkan loader | 1.3.275 | 1.4.372 | |

## Findings

- **The first Dawn frame is mostly shader compilation.**
  - Lavapipe stores its LLVM output in Mesa's on-disk shader cache (`~/.cache/mesa_shader_cache`), so later processes skip codegen.
  - Measured cold vs warm:

    | Scene | Cold cache | Warm cache |
    |---|---|---|
    | features, 512×384 | 5.2 s | 1.6 s |
    | hard, 720p | 2.4–2.6 s | 1.1–1.3 s |

  - Keep the cache enabled and persistent with `MESA_SHADER_CACHE_DIR`; never set `MESA_SHADER_CACHE_DISABLE`.
  - A new Mesa build invalidates the cache.
- **Even with no driver at all, the first frame takes 0.55–0.95 s** (`create(['backend=null'])`).
  - That time is three's node builder plus Dawn/Tint, roughly 60–70% of the warm first frame.
  - Only a long-lived process helps there.
- **`compileAsync()` on r186 made things worse:** 2.7–3.0 s for the compile, and the first frame still took 1.3–1.4 s. Lavapipe compiles fragment variants lazily at draw time anyway.
- **dawn.node `create([...])` options:**
  - `backend=vulkan|null|opengl` (also the `DAWNNODE_BACKEND` env var)
  - `adapter=<substring>`
  - `validate=1`, `verbose`, `print-run-info`
  - `enable-dawn-features=a,b` and `disable-dawn-features=a,b`

  The toggles `skip_validation` and `disable_robustness` changed nothing measurable (0–5%, within noise). `use_tint_ir` no longer exists.
- **There is no cross-process pipeline cache.** dawn.node passes no caching interface, so Dawn's blob cache, VkPipelineCache included, lives only in memory.
- **Lavapipe settings:**
  - `LP_NUM_THREADS=2` is best on 4 vCPU.
  - Leave `LP_NATIVE_VECTOR_WIDTH` unset. The default is min(cpu, 256); **512 segfaults** on 25.2.8, and 128 was not faster.
  - `GALLIVM_PERF=nopt` cut the cold first frame from 2.6 to 2.2 s, with no change when warm.
  - Before Mesa 26.3, the vector width is not part of the cache key, so don't share one cache directory across different widths.
- **Vulkan loader:** pinning one ICD with `VK_ICD_FILENAMES` stops the loader probing the other 8 installed ICDs. `NODEVICE_SELECT=1` and `VK_LOADER_LAYERS_DISABLE` did nothing.

## three r186 → r188

1. `readRenderTargetPixelsAsync` returns tightly packed rows since r187. dawn.mjs already handles both packed and padded rows.
2. The animation loop no longer starts in `init()`; it starts on the first `render()` (r187).
   - r188 adds `renderer.frameAutoUpdate` and `renderer.updateFrame()`.
   - On r186, `init()` starts a loop that calls `info.reset()` every rAF tick, which can zero `info.render.triangles`.
3. PMREM moved to cube render targets, and `CubeUVReflectionMapping` was removed (r187). This changes IBL output.
4. r188 lighting changes:
   - ambient and hemisphere lights now add specular;
   - AO is multi-bounce;
   - `LightProbe` is deprecated and no longer lights anything;
   - `iblIrradiance` was removed.
5. Smaller changes:
   - `trackTimestamp` is deprecated in favour of `GPUTimer`;
   - `three.webgpu.nodes.js` was removed;
   - renames: `fragmentNode` → `colorNode` in some nodes, and `getProjectionDepth` → `projectionDepth`.
6. Performance work in these releases:
   - r187: node build performance, sharing node builds across call depths, parallel `compileAsync`;
   - r188: dead-code elimination, and avoiding redundant pipeline lookups.
