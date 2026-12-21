# Runtime versions and flags (research, 2026-12-21)

All numbers below were measured on this box: a shared 4-vCPU Xeon with AVX-512 and 15 GB of RAM. Each figure is the best of 5 runs, with about ±15% noise.

## Versions

| Runtime | Was | Latest | Engine |
|---|---|---|---|
| Node | 22.23.5 (V8 12.4) | 26.15.1 "Lithium" (Active LTS since 26.13.0, 2026-10-28) | V8 14.6. 24.x (V8 13.6) and 22.x are maintenance LTS; 27.0.0-alpha exists. |
| Bun | 1.4.4 | 1.5.0 (2026-12-18) | JSC |
| Deno | 2.9.9 | 2.9.9 | V8 15.8 |

### What changed

**Node 26**
- Memory: about +10 MB RSS at idle (`-e 0`: 46 vs 37 MB), and +12–28 MB on real renders.
- Speed: wall time is equal or up to 15% faster. The hq hard scene took 1.35 s vs 1.61 s.
- Maglev is on by default. On Node 22 it is off, and `--maglev` there gave no gain.
- Float16Array is native.
- Snapshots and the compile cache are stable. `NODE_COMPILE_CACHE_READONLY` arrived in 26.8.
- TypeScript stripping is stable.

**Bun 1.5**
- zlib is now zlib-ng/libdeflate: gzip is about 6× faster, and level-1 deflate about 2× faster than Node.
- New AOT compile.
- Bytecode is about 3× the source size, down from 9×.
- Worker was ported to Rust: 19% less memory and faster postMessage.
- `BUN_JSC_useSharedArrayBuffer` was renamed, and Bun refuses to start if the old name is set.

**Deno 2.9**
- Cold start dropped from 34 to 17 ms.
- `navigator.gpu` and Float16Array need no flag: `--unstable-webgpu` is no longer needed.

**All three runtimes:** relaxed SIMD ships unflagged in every V8 here.

## Experiments, ranked

1. **Node user-land startup snapshot with three pre-loaded.** Saves about 55–70 ms per one-shot job (63 ms vs 134 ms to import three/webgpu + tsl and build a mesh; `node -e 0` is 30 ms).
   - Build:
     ```
     esbuild entry.mjs --bundle --format=cjs --platform=node --outfile=builder.cjs
     node --snapshot-blob three.blob --build-snapshot builder.cjs
     ```
   - The blob is 13–15 MB, or 10 MB with `{"withoutCodeCache":true}`.
   - Constraints:
     - The input must be a single bundled CJS file.
     - `new WebAssembly.Module` fails at build time, so compile it at runtime (about 0.5 ms).
     - Dynamic `import()` in the deserialized main throws `ERR_VM_DYNAMIC_IMPORT_CALLBACK_MISSING`.
     - Loading a scene with `createRequire(path)(scene.mjs)` works, but scenes then can't use top-level await, and a scene that imports three itself gets a second copy.
     - It is not verified in worker_threads.
     - The blob only runs on the exact Node binary that built it.
2. **`bun build --compile --bytecode`** on a bundled entry: 52 ms and 41 MB.
3. **PNG:**
   - deflate level 1 instead of 3: 21 vs 42 ms, for 8% bigger files;
   - `zlib.crc32`: 8.5 ms → 0.8 ms;
   - the JS Up filter costs 13–20 ms per 11 MB frame;
   - Z_RLE was no faster and larger.
4. **`bun --smol`:** better for light jobs (knots100k wasm took 218 ms / 78 MB vs 248 ms / 83 MB), but the hq scene got slower (1.75 vs 1.32 s).
5. **Compile cache:** worth it only once three is bundled (113 → 81 ms on Node 26). Unbundled ESM gained less (135 → 92 ms on 26). Use `NODE_COMPILE_CACHE_PORTABLE=1`, plus `NODE_COMPILE_CACHE_READONLY=1` on 26.8+.
6. **V8 flags:**
   - `--single-threaded` on Node 26 made renders slower (wasm 233 → 307 ms, js 412 → 543 ms) with no RSS gain. Drop it on 26.
   - `--v8-pool-size=0` was also slower.
   - These are already on by default: `--wasm-lazy-compilation`, `--wasm-dynamic-tiering`, `--liftoff`.
   - Not yet tried: `--max-lazy`, `--wasm-tiering-budget`, `--optimize-for-size`, and Node 26's `--memory-saver-mode`.
7. **Deno:**
   - `DENO_V8_FLAGS=--max-semi-space-size=1,--single-threaded` cut RSS to 65 MB from 107 MB.
   - `deno compile` gave no gain (134 ms, 69 MB).
   - `WGPU_BACKEND` and `WGPU_ADAPTER_NAME` are wgpu's own variables; it is unverified whether Deno reads them.

Not verified: `BUN_JSC_forceRAMSize` and `BUN_JSC_useJIT`; whether Deno LTS still exists.
