//! softraster: the hot loops of softrender (vertex transform + shading + rasterization) as no_std
//! WebAssembly with simd128. JS owns all memory layout (a compacting bump allocator above __heap_base);
//! this module only reads/writes the pointers it is handed. Single-threaded, no allocation.
//!
//! Per mesh (or instance) JS calls `transform` once on the vertex range it draws, then `raster_tris` per material
//! and triangle range. Vertices are shaded lazily, the first time a visible triangle uses them in a pass (one
//! pass = one draw × material, numbered by JS), so off-screen and back-facing parts of big meshes cost nothing.
#![no_std]
#![allow(static_mut_refs, clippy::missing_safety_doc, clippy::too_many_arguments)]

use core::arch::wasm32::*;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { core::arch::wasm32::unreachable() }

const INV_PI: f32 = 1.0 / core::f32::consts::PI;

// ---- tiny libm replacements (no_std) -------------------------------------------------------------
#[inline(always)] fn sqrt(x: f32) -> f32 { f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x))) }
#[inline(always)] fn floor(x: f32) -> f32 { f32x4_extract_lane::<0>(f32x4_floor(f32x4_splat(x))) }
#[inline(always)] fn ceil(x: f32) -> f32 { f32x4_extract_lane::<0>(f32x4_ceil(f32x4_splat(x))) }
#[inline(always)] fn maxf(a: f32, b: f32) -> f32 { if a > b { a } else { b } }
#[inline(always)] fn minf(a: f32, b: f32) -> f32 { if a < b { a } else { b } }
fn exp(x: f32) -> f32 { // range-reduced polynomial, ~1e-6 rel error, plenty for fog
    if x < -80.0 { return 0.0; }
    let k = floor(x * core::f32::consts::LOG2_E + 0.5);
    let r = x - k * core::f32::consts::LN_2;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    p * f32::from_bits(((k as i32 + 127) as u32) << 23)
}
fn powf(x: f32, y: f32) -> f32 { if x <= 0.0 { 0.0 } else { exp(y * ln(x)) } }
fn ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = f32::from_bits((bits & 0x7fffff) | 0x3f800000); // [1,2)
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    2.0 * t * (1.0 + t2 * (1.0 / 3.0 + t2 * (0.2 + t2 * (1.0 / 7.0 + t2 / 9.0)))) + e as f32 * core::f32::consts::LN_2
}

// ---- global state (set from JS) ------------------------------------------------------------------
static mut W: i32 = 0;
static mut H: i32 = 0;
static mut COLOR: *mut u32 = core::ptr::null_mut();
static mut DEPTH: *mut f32 = core::ptr::null_mut();
static mut VP: [f32; 16] = [0.0; 16];
static mut CAM: [f32; 3] = [0.0; 3];
static mut LIGHTS: *const f32 = core::ptr::null();
static mut FOG: [f32; 6] = [0.0; 6]; // type(0 none,1 linear,2 exp2), near|density, far, r, g, b
static mut TM: i32 = 0; // 0 none, 1 aces
static mut EXPOSURE: f32 = 1.0;
static mut ZMIN: f32 = -1.0; // NDC near depth: -1 (WebGL convention) or 0 (WebGPU)
static mut SRGB: [u8; 4097] = [0; 4097];
// the mesh (or instance) prepared by the last `transform`
static mut XM: [f32; 16] = [0.0; 16];
static mut XNM: [f32; 9] = [0.0; 9];
static mut XV0: usize = 0;
static mut XV1: usize = 0;
static mut XMIRROR: bool = false;

#[no_mangle]
pub unsafe extern "C" fn setup(w: i32, h: i32, color: *mut u32, depth: *mut f32) {
    W = w; H = h; COLOR = color; DEPTH = depth;
    for i in 0..=4096 {
        let v = i as f32 / 4096.0;
        let e = if v <= 0.0031308 { v * 12.92 } else { 1.055 * powf(v, 1.0 / 2.4) - 0.055 };
        SRGB[i] = (255.0 * e + 0.5) as u8;
    }
}

#[no_mangle]
pub unsafe extern "C" fn set_view(vp: *const f32, cam: *const f32, lights: *const f32, fog: *const f32, tm: i32, exposure: f32, zmin: f32) {
    for i in 0..16 { VP[i] = *vp.add(i); }
    for i in 0..3 { CAM[i] = *cam.add(i); }
    for i in 0..6 { FOG[i] = *fog.add(i); }
    LIGHTS = lights; TM = tm; EXPOSURE = exposure; ZMIN = zmin;
}

/// Point the shader at another light block (JS rewrites the per-draw subset of point/spot lights).
#[no_mangle]
pub unsafe extern "C" fn set_lights(lights: *const f32) { LIGHTS = lights; }

#[no_mangle]
pub unsafe extern "C" fn clear(px: u32) {
    let n = (W * H) as usize;
    let c = u32x4_splat(px);
    let d = f32x4_splat(f32::INFINITY);
    let mut i = 0;
    while i < n { v128_store(COLOR.add(i) as *mut v128, c); v128_store(DEPTH.add(i) as *mut v128, d); i += 4; }
}

#[inline(always)]
fn enc(v: f32) -> f32 {
    let i = if v <= 0.0 { 0 } else if v >= 1.0 { 4096 } else { (v * 4096.0 + 0.5) as usize };
    unsafe { SRGB[i] as f32 / 255.0 }
}

#[inline(always)]
fn aces(r: f32, g: f32, b: f32, exposure: f32) -> (f32, f32, f32) {
    let k = exposure / 0.6;
    let (r, g, b) = (r * k, g * k, b * k);
    let x = 0.59719 * r + 0.35458 * g + 0.04823 * b;
    let y = 0.07600 * r + 0.90834 * g + 0.01566 * b;
    let z = 0.02840 * r + 0.13383 * g + 0.83777 * b;
    let f = |v: f32| (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
    let (x, y, z) = (f(x), f(y), f(z));
    (1.60475 * x - 0.53108 * y - 0.07367 * z, -0.10208 * x + 1.10813 * y - 0.00605 * z, -0.00327 * x - 0.07276 * y + 1.07602 * z)
}

// material block (f32): 0-2 colour, 3 k=(1-metal), 4 alpha2, 5-7 F0, 8-10 emissive, 11 opacity, 12 flags, 13 side
// (0 front, 1 back, 2 double), 14 polygonOffset factor, 15 polygonOffset units
const F_UNLIT: u32 = 1; const F_SPEC: u32 = 2; const F_FLAT: u32 = 4; const F_VCOL: u32 = 8;
const F_BLEND: u32 = 16; const F_DTEST: u32 = 32; const F_DWRITE: u32 = 64; const F_FOG: u32 = 128;
const F_DLE: u32 = 256; // depth test passes on equal (three's default LessEqualDepth)

struct Mat { c: [f32; 3], k: f32, a2: f32, f0: [f32; 3], em: [f32; 3], opacity: f32, flags: u32, side: i32, po: (f32, f32) }

unsafe fn read_mat(p: *const f32) -> Mat {
    let g = |i| *p.add(i);
    Mat { c: [g(0), g(1), g(2)], k: g(3), a2: g(4), f0: [g(5), g(6), g(7)], em: [g(8), g(9), g(10)], opacity: g(11), flags: g(12) as u32, side: g(13) as i32, po: (g(14), g(15)) }
}

/// three's getDistanceAttenuation: 1 / max(d^decay, 0.01), windowed to 0 at `cutoff` when cutoff > 0.
#[inline(always)]
fn dist_atten(d: f32, cutoff: f32, decay: f32) -> f32 {
    let p = if decay == 2.0 { d * d } else if decay == 0.0 { 1.0 } else { powf(d, decay) };
    let mut f = 1.0 / maxf(p, 0.01);
    if cutoff > 0.0 { let r = d / cutoff; let r2 = r * r; let s = maxf(0.0, minf(1.0, 1.0 - r2 * r2)); f *= s * s; }
    f
}

/// three's physical model per vertex: Lambert/π · E + GGX specular, then fog, tone map, sRGB encode.
/// Returns display-space rgb in 0..1.
unsafe fn shade(m: &Mat, alb: [f32; 3], p: [f32; 3], n: [f32; 3], v: [f32; 3], vd: f32) -> [f32; 3] {
    let mut out;
    if m.flags & F_UNLIT != 0 {
        out = [alb[0] + m.em[0], alb[1] + m.em[1], alb[2] + m.em[2]];
    } else {
        let d = [alb[0] * m.k, alb[1] * m.k, alb[2] * m.k];
        let l = LIGHTS;
        let mut e = [*l, *l.add(1), *l.add(2)];
        let (nh, nd, np, ns) = (*l.add(3) as usize, *l.add(4) as usize, *l.add(5) as usize, *l.add(6) as usize);
        let mut q = l.add(7);
        for _ in 0..nh {
            let w = 0.5 * (n[0] * *q + n[1] * *q.add(1) + n[2] * *q.add(2)) + 0.5;
            for c in 0..3 { let sky = *q.add(3 + c); let gnd = *q.add(6 + c); e[c] += gnd + (sky - gnd) * w; }
            q = q.add(9);
        }
        let mut acc = [e[0] * d[0] * INV_PI, e[1] * d[1] * INV_PI, e[2] * d[2] * INV_PI];
        let nv = maxf(n[0] * v[0] + n[1] * v[1] + n[2] * v[2], 1e-4);
        let spec = m.flags & F_SPEC != 0;
        let mut direct = |lx: f32, ly: f32, lz: f32, cr: f32, cg: f32, cb: f32| {
            let nl = n[0] * lx + n[1] * ly + n[2] * lz;
            if nl <= 0.0 { return; }
            acc[0] += nl * cr * d[0] * INV_PI; acc[1] += nl * cg * d[1] * INV_PI; acc[2] += nl * cb * d[2] * INV_PI;
            if !spec { return; }
            let (mut hx, mut hy, mut hz) = (lx + v[0], ly + v[1], lz + v[2]);
            let hl = sqrt(hx * hx + hy * hy + hz * hz); let hl = if hl > 0.0 { 1.0 / hl } else { 1.0 };
            hx *= hl; hy *= hl; hz *= hl;
            let nhh = maxf(n[0] * hx + n[1] * hy + n[2] * hz, 0.0);
            let vh = maxf(v[0] * hx + v[1] * hy + v[2] * hz, 0.0);
            let a2 = m.a2;
            let dd = nhh * nhh * (a2 - 1.0) + 1.0;
            let dg = a2 * INV_PI / (dd * dd);
            let gv = nl * sqrt(nv * nv * (1.0 - a2) + a2);
            let gl = nv * sqrt(nl * nl * (1.0 - a2) + a2);
            let vis = 0.5 / maxf(gv + gl, 1e-6);
            let t = 1.0 - vh; let t2 = t * t; let fw = t2 * t2 * t;
            let k = nl * dg * vis;
            acc[0] += cr * k * (m.f0[0] + (1.0 - m.f0[0]) * fw);
            acc[1] += cg * k * (m.f0[1] + (1.0 - m.f0[1]) * fw);
            acc[2] += cb * k * (m.f0[2] + (1.0 - m.f0[2]) * fw);
        };
        for _ in 0..nd { direct(*q, *q.add(1), *q.add(2), *q.add(3), *q.add(4), *q.add(5)); q = q.add(6); }
        // point lights: a SoA copy (x4 y4 z4 cutoff²4 per group of 4, after the spot records) rejects lights out of
        // range 4 at a time; only lights in range get the full evaluation
        let pts = q;
        let soa = pts.add(np * 8 + ns * 13);
        let (px4, py4, pz4) = (f32x4_splat(p[0]), f32x4_splat(p[1]), f32x4_splat(p[2]));
        for gi in 0..(np + 3) / 4 {
            let g = soa.add(gi * 16);
            let dx = f32x4_sub(v128_load(g as *const v128), px4);
            let dy = f32x4_sub(v128_load(g.add(4) as *const v128), py4);
            let dz = f32x4_sub(v128_load(g.add(8) as *const v128), pz4);
            let d2 = f32x4_add(f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)), f32x4_mul(dz, dz));
            let mut bits = i32x4_bitmask(f32x4_lt(d2, v128_load(g.add(12) as *const v128))) as u32;
            while bits != 0 {
                let li = gi * 4 + bits.trailing_zeros() as usize; bits &= bits - 1;
                let q = pts.add(li * 8);
                let (mut lx, mut ly, mut lz) = (*q - p[0], *q.add(1) - p[1], *q.add(2) - p[2]);
                let dl = maxf(sqrt(lx * lx + ly * ly + lz * lz), 1e-6); lx /= dl; ly /= dl; lz /= dl;
                let f = dist_atten(dl, *q.add(6), *q.add(7));
                direct(lx, ly, lz, *q.add(3) * f, *q.add(4) * f, *q.add(5) * f);
            }
        }
        q = pts.add(np * 8);
        for _ in 0..ns {
            let (mut lx, mut ly, mut lz) = (*q - p[0], *q.add(1) - p[1], *q.add(2) - p[2]);
            let d2 = lx * lx + ly * ly + lz * lz; let cut = *q.add(6);
            if cut > 0.0 && d2 >= cut * cut { q = q.add(13); continue; }
            let dl = maxf(sqrt(d2), 1e-6); lx /= dl; ly /= dl; lz /= dl;
            let cos_a = lx * *q.add(8) + ly * *q.add(9) + lz * *q.add(10);
            let (co, ci) = (*q.add(11), *q.add(12));
            if cos_a > co {
                let t = minf(1.0, (cos_a - co) / maxf(ci - co, 1e-4)); let sc = t * t * (3.0 - 2.0 * t);
                let f = dist_atten(dl, *q.add(6), *q.add(7)) * sc;
                direct(lx, ly, lz, *q.add(3) * f, *q.add(4) * f, *q.add(5) * f);
            }
            q = q.add(13);
        }
        out = [acc[0] + m.em[0], acc[1] + m.em[1], acc[2] + m.em[2]];
    }
    if m.flags & F_FOG != 0 && FOG[0] != 0.0 {
        let f = if FOG[0] == 2.0 { let x = FOG[1] * vd; 1.0 - exp(-x * x) } else { maxf(0.0, minf(1.0, (vd - FOG[1]) / (FOG[2] - FOG[1]))) };
        for c in 0..3 { out[c] += (FOG[3 + c] - out[c]) * f; }
    }
    if TM == 1 { let (r, g, b) = aces(out[0], out[1], out[2], EXPOSURE); out = [r, g, b]; }
    [enc(out[0]), enc(out[1]), enc(out[2])]
}

// per-vertex scratch (f32 × 8): screen x y z(ndc) 1/w | r g b a. World and clip positions are recomputed from the
// positions when needed (shading, flat normals, near clipping), which keeps the scratch at 64 bytes per vertex.
const VS: usize = 8;
// per-vertex aux (32-bit words × 8): outcode (u32) | front pass stamp (u32) | back pass stamp (u32) | back rgb (f32, DoubleSide) | -
const AS: usize = 8;
static mut XMVP: [f32; 16] = [0.0; 16];

/// Transform vertices [v0, v1) (tightly packed f32×3 positions) by `model`: outcode, and screen position when in
/// front of the near plane.
#[no_mangle]
pub unsafe extern "C" fn transform(pos: *const f32, v0: i32, v1: i32, model: *const f32, scratch: *mut f32, aux: *mut u32) {
    let w = core::slice::from_raw_parts(model, 16);
    for i in 0..16 { XM[i] = w[i]; }
    // normal matrix = inverse-transpose of the upper 3x3
    let (a, b, c, d, e, f, g, h, i) = (w[0], w[1], w[2], w[4], w[5], w[6], w[8], w[9], w[10]);
    let (ca, cb, cc) = (e * i - f * h, -(d * i - f * g), d * h - e * g);
    let det = a * ca + b * cb + c * cc;
    let k = if det != 0.0 { 1.0 / det } else { 1.0 };
    XNM = [ca * k, cb * k, cc * k, -(b * i - c * h) * k, (a * i - c * g) * k, -(a * h - b * g) * k, (b * f - c * e) * k, -(a * f - c * d) * k, (a * e - b * d) * k];
    XMIRROR = det < 0.0;
    XV0 = v0 as usize; XV1 = v1 as usize;
    let (wf, hf) = (W as f32, H as f32);
    let vp = &VP;
    let zmin = ZMIN;
    // model-view-projection in SIMD columns for the clip transform
    for cidx in 0..4 { for r in 0..4 {
        XMVP[cidx * 4 + r] = vp[r] * w[cidx * 4] + vp[4 + r] * w[cidx * 4 + 1] + vp[8 + r] * w[cidx * 4 + 2] + vp[12 + r] * w[cidx * 4 + 3];
    } }
    let mvp = &XMVP;
    let c0 = v128_load(mvp.as_ptr() as *const v128); let c1 = v128_load(mvp.as_ptr().add(4) as *const v128);
    let c2 = v128_load(mvp.as_ptr().add(8) as *const v128); let c3 = v128_load(mvp.as_ptr().add(12) as *const v128);
    for vi in v0 as usize..v1 as usize {
        let (lx, ly, lz) = (f32x4_splat(*pos.add(vi * 3)), f32x4_splat(*pos.add(vi * 3 + 1)), f32x4_splat(*pos.add(vi * 3 + 2)));
        let clipv = f32x4_add(f32x4_add(f32x4_mul(c0, lx), f32x4_mul(c1, ly)), f32x4_add(f32x4_mul(c2, lz), c3));
        let (cx, cy, cz, cw) = (f32x4_extract_lane::<0>(clipv), f32x4_extract_lane::<1>(clipv), f32x4_extract_lane::<2>(clipv), f32x4_extract_lane::<3>(clipv));
        let near_out = cz < zmin * cw;
        let oc = (cx < -cw) as u32 | ((cx > cw) as u32) << 1 | ((cy < -cw) as u32) << 2 | ((cy > cw) as u32) << 3 | (near_out as u32) << 4 | ((cz > cw) as u32) << 5;
        *aux.add(vi * AS) = oc;
        if !near_out {
            let iw = 1.0 / cw;
            v128_store(scratch.add(vi * VS) as *mut v128, f32x4((cx * iw * 0.5 + 0.5) * wf, (0.5 - cy * iw * 0.5) * hf, cz * iw, iw));
        }
    }
}

#[inline(always)]
unsafe fn world_pos(pos: *const f32, vi: usize) -> [f32; 3] {
    let w = &XM;
    let (x, y, z) = (*pos.add(vi * 3), *pos.add(vi * 3 + 1), *pos.add(vi * 3 + 2));
    [w[0] * x + w[4] * y + w[8] * z + w[12], w[1] * x + w[5] * y + w[9] * z + w[13], w[2] * x + w[6] * y + w[10] * z + w[14]]
}
#[inline(always)]
unsafe fn clip_pos(pos: *const f32, vi: usize) -> [f32; 4] {
    let m = &XMVP;
    let (x, y, z) = (*pos.add(vi * 3), *pos.add(vi * 3 + 1), *pos.add(vi * 3 + 2));
    [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14], m[3] * x + m[7] * y + m[11] * z + m[15]]
}
/// World normal of vertex `vi` (normal matrix, normalised; negated for BackSide as three's FLIP_SIDED).
#[inline(always)]
unsafe fn world_normal(nrm: *const f32, vi: usize, side: i32) -> [f32; 3] {
    let nm = &XNM;
    let (nx, ny, nz) = (*nrm.add(vi * 3), *nrm.add(vi * 3 + 1), *nrm.add(vi * 3 + 2));
    let (tx, ty, tz) = (nm[0] * nx + nm[3] * ny + nm[6] * nz, nm[1] * nx + nm[4] * ny + nm[7] * nz, nm[2] * nx + nm[5] * ny + nm[8] * nz);
    let nl = sqrt(tx * tx + ty * ty + tz * tz); let nl = if nl > 0.0 { 1.0 / nl } else { 1.0 };
    let nl = if side == 1 { -nl } else { nl };
    [tx * nl, ty * nl, tz * nl]
}
#[inline(always)]
unsafe fn shade_at(m: &Mat, alb: [f32; 3], p: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let (vx, vy, vz) = (CAM[0] - p[0], CAM[1] - p[1], CAM[2] - p[2]);
    let vd = maxf(sqrt(vx * vx + vy * vy + vz * vz), 1e-6);
    shade(m, alb, p, n, [vx / vd, vy / vd, vz / vd], vd)
}

/// Albedo and alpha of vertex `vi` for material `m` (vertex colours when enabled).
#[inline(always)]
unsafe fn albedo(m: &Mat, col: *const f32, col_size: i32, vi: usize) -> ([f32; 3], f32) {
    let mut alb = m.c; let mut alpha = m.opacity;
    if m.flags & F_VCOL != 0 && !col.is_null() {
        let cp = col.add(vi * col_size as usize);
        alb = [alb[0] * *cp, alb[1] * *cp.add(1), alb[2] * *cp.add(2)];
        if col_size == 4 { alpha *= *cp.add(3); }
    }
    (alb, alpha)
}

struct Src { pos: *const f32, nrm: *const f32, col: *const f32, col_size: i32 }

/// Shade vertex `vi` for the current pass if it has not been: alpha, and Gouraud colour (or the albedo for flat
/// shading, which is lit per face).
#[inline(always)]
unsafe fn ensure_vert(m: &Mat, flat: bool, src: &Src, vi: usize, s: *mut f32, aux: *mut u32, pass: u32) {
    let stamp = aux.add(vi * AS + 1);
    if *stamp == pass { return; }
    *stamp = pass;
    let (alb, alpha) = albedo(m, src.col, src.col_size, vi);
    *s.add(7) = alpha;
    let rgb = if flat { alb } else { shade_at(m, alb, world_pos(src.pos, vi), world_normal(src.nrm, vi, m.side)) };
    *s.add(4) = rgb[0]; *s.add(5) = rgb[1]; *s.add(6) = rgb[2];
}

/// DoubleSide back face: vertex `vi` shaded with its normal negated (three's faceDirection), once per pass.
#[inline(always)]
unsafe fn back_colour(m: &Mat, src: &Src, vi: usize, aux: *mut u32, pass: u32) -> [f32; 3] {
    let a = aux.add(vi * AS);
    let bc = a.add(3) as *mut f32;
    if *a.add(2) != pass {
        *a.add(2) = pass;
        let (alb, _) = albedo(m, src.col, src.col_size, vi);
        let n = world_normal(src.nrm, vi, 0);
        let rgb = shade_at(m, alb, world_pos(src.pos, vi), [-n[0], -n[1], -n[2]]);
        *bc = rgb[0]; *bc.add(1) = rgb[1]; *bc.add(2) = rgb[2];
    }
    [*bc, *bc.add(1), *bc.add(2)]
}

/// Rasterize triangles [tri_start, tri_end) of the transformed mesh, shading vertices on first use in `pass`.
/// Positions/normals are tightly packed f32×3, colours f32×col_size, indices u16 or u32 (idx = 0: non-indexed);
/// indices outside the transformed range skip the triangle. Returns triangles that reached setup.
#[no_mangle]
pub unsafe extern "C" fn raster_tris(idx: *const u8, idx32: i32, tri_start: i32, tri_end: i32, pos: *const f32, nrm: *const f32, col: *const f32, col_size: i32,
                                     mat: *const f32, scratch: *mut f32, aux: *mut u32, pass: u32) -> i32 {
    let m = read_mat(mat);
    let src = Src { pos, nrm, col, col_size };
    let (v0, span) = (XV0, XV1 - XV0);
    let flat = m.flags & F_FLAT != 0 || nrm.is_null();
    let (wf, hf) = (W as f32, H as f32);
    let zmin = ZMIN;
    let blend = m.flags & F_BLEND != 0;
    let mirror = XMIRROR;
    let mut drawn = 0;
    let mut tri = [[0f32; 8]; 3];
    for t in tri_start as usize..tri_end as usize {
        let (i0, i1, i2) = if idx.is_null() { (t * 3, t * 3 + 1, t * 3 + 2) }
            else if idx32 != 0 { let p = idx as *const u32; (*p.add(t * 3) as usize, *p.add(t * 3 + 1) as usize, *p.add(t * 3 + 2) as usize) }
            else { let p = idx as *const u16; (*p.add(t * 3) as usize, *p.add(t * 3 + 1) as usize, *p.add(t * 3 + 2) as usize) };
        if i0.wrapping_sub(v0) >= span || i1.wrapping_sub(v0) >= span || i2.wrapping_sub(v0) >= span { continue; }
        let (o0, o1, o2) = (*aux.add(i0 * AS), *aux.add(i1 * AS), *aux.add(i2 * AS));
        if o0 & o1 & o2 != 0 { continue; }
        let (s0, s1, s2) = (scratch.add(i0 * VS), scratch.add(i1 * VS), scratch.add(i2 * VS));
        let near_ok = (o0 | o1 | o2) & 16 == 0;
        let ccw;
        let mut cp = [[0f32; 4]; 3];
        if near_ok { // screen-space winding (y down: counter-clockwise has negative area)
            let area = (*s1 - *s0) * (*s2.add(1) - *s0.add(1)) - (*s2 - *s0) * (*s1.add(1) - *s0.add(1));
            if !(area > 0.0 || area < 0.0) { continue; }
            ccw = area < 0.0;
        } else {
            // clip-space (x, y, w) determinant: > 0 is counter-clockwise; the part in front of the near plane keeps the sign
            cp = [clip_pos(pos, i0), clip_pos(pos, i1), clip_pos(pos, i2)];
            let ([x0, y0, _, w0], [x1, y1, _, w1], [x2, y2, _, w2]) = (cp[0], cp[1], cp[2]);
            let det = x0 * (y1 * w2 - y2 * w1) - y0 * (x1 * w2 - x2 * w1) + w0 * (x1 * y2 - x2 * y1);
            if !(det > 0.0 || det < 0.0) { continue; }
            ccw = det > 0.0;
        }
        let front = ccw != mirror; // mirrored transforms flip the front face, as in three
        if (m.side == 0 && !front) || (m.side == 1 && front) { continue; }
        drawn += 1;
        ensure_vert(&m, flat, &src, i0, s0, aux, pass);
        ensure_vert(&m, flat, &src, i1, s1, aux, pass);
        ensure_vert(&m, flat, &src, i2, s2, aux, pass);
        let mut rgb = [[0f32; 3]; 3];
        let sp = [s0, s1, s2];
        let ii = [i0, i1, i2];
        if flat {
            // face normal from world positions, turned towards the viewer like three's derivative normal
            let p = [world_pos(pos, i0), world_pos(pos, i1), world_pos(pos, i2)];
            let (ux, uy, uz) = (p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]);
            let (vx, vy, vz) = (p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]);
            let (mut nx, mut ny, mut nz) = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
            let nl = sqrt(nx * nx + ny * ny + nz * nz); let nl = if nl > 0.0 { 1.0 / nl } else { 1.0 };
            let nl = if ccw { nl } else { -nl };
            nx *= nl; ny *= nl; nz *= nl;
            for k in 0..3 { let s = sp[k]; rgb[k] = shade_at(&m, [*s.add(4), *s.add(5), *s.add(6)], p[k], [nx, ny, nz]); }
        } else if m.side == 2 && !front {
            for k in 0..3 { rgb[k] = back_colour(&m, &src, ii[k], aux, pass); }
        } else {
            for k in 0..3 { let s = sp[k]; rgb[k] = [*s.add(4), *s.add(5), *s.add(6)]; }
        }
        if near_ok {
            for k in 0..3 {
                let s = sp[k]; let q = *s.add(3);
                tri[k] = [*s, *s.add(1), *s.add(2), q, rgb[k][0] * q, rgb[k][1] * q, rgb[k][2] * q, *s.add(7) * q];
            }
            raster(&tri, blend, m.flags, m.po);
        } else {
            // clip against z >= zmin·w (homogeneous), then project the fan
            let mut inp = [[0f32; 8]; 3];
            for k in 0..3 { let c = cp[k]; inp[k] = [c[0], c[1], c[2], c[3], rgb[k][0], rgb[k][1], rgb[k][2], *sp[k].add(7)]; }
            let mut outp = [[0f32; 8]; 4]; let mut no = 0;
            for k in 0..3 {
                let (va, vb) = (&inp[k], &inp[(k + 1) % 3]);
                let (da, db) = (va[2] - zmin * va[3], vb[2] - zmin * vb[3]);
                if da >= 0.0 { outp[no] = *va; no += 1; }
                if (da >= 0.0) != (db >= 0.0) {
                    // interpolate from the inside vertex so neighbours sharing the edge get identical points
                    let (vi, vo, di, dout) = if da >= 0.0 { (va, vb, da, db) } else { (vb, va, db, da) };
                    let t = di / (di - dout); let mut o = [0f32; 8];
                    for j in 0..8 { o[j] = vi[j] + (vo[j] - vi[j]) * t; }
                    o[2] = zmin * o[3];
                    outp[no] = o; no += 1;
                }
            }
            if no < 3 { continue; }
            for o in outp.iter_mut().take(no) {
                let iw = 1.0 / o[3];
                o[0] = (o[0] * iw * 0.5 + 0.5) * wf; o[1] = (0.5 - o[1] * iw * 0.5) * hf; o[2] *= iw; o[3] = iw;
                for j in 4..8 { o[j] *= iw; }
            }
            for k in 1..no - 1 { tri[0] = outp[0]; tri[1] = outp[k]; tri[2] = outp[k + 1]; raster(&tri, blend, m.flags, m.po); }
        }
    }
    drawn
}

/// Rasterize one screen-space triangle: x y z(ndc) 1/w, then r g b a premultiplied by 1/w (perspective-correct).
/// Top-left fill rule: edges are kept as (anchor at the endpoint of smaller y, dx/dy) so triangles sharing an
/// edge compute bitwise-identical crossings; centres exactly on a left (or horizontal top) edge are inside.
#[inline(always)]
unsafe fn raster(t: &[[f32; 8]; 3], blend: bool, flags: u32, po: (f32, f32)) {
    let mut area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]);
    if area == 0.0 || area.is_nan() { return; }
    let (a, mut b, mut c) = (&t[0], &t[1], &t[2]);
    if area < 0.0 { core::mem::swap(&mut b, &mut c); area = -area; }
    let (ax, ay, bx, by, cx, cy) = (a[0], a[1], b[0], b[1], c[0], c[1]);
    let (w, h) = (W, H);
    let min_x = maxf(ceil(minf(ax, minf(bx, cx)) - 0.5), 0.0) as i32;
    let max_x = minf(floor(maxf(ax, maxf(bx, cx)) - 0.5), (w - 1) as f32) as i32;
    let mut y_lo = ceil(minf(ay, minf(by, cy)) - 0.5);
    let mut y_hi = floor(maxf(ay, maxf(by, cy)) - 0.5);
    if min_x > max_x { return; }
    // edges P→Q with the interior where (py-qy)·x + (qx-px)·y + c >= 0: kind 0 left, 1 right, 2 horizontal
    let mut eg = [(2u32, 0f32, 0f32, 0f32); 3];
    let verts = [(bx, by, cx, cy), (cx, cy, ax, ay), (ax, ay, bx, by)];
    for (k, &(px, py, qx, qy)) in verts.iter().enumerate() {
        if py == qy {
            if qx > px { y_lo = maxf(y_lo, ceil(py - 0.5)); } else { y_hi = minf(y_hi, ceil(py - 0.5) - 1.0); }
        } else if py < qy { eg[k] = (1, px, py, (qx - px) / (qy - py)); }
        else { eg[k] = (0, qx, qy, (px - qx) / (py - qy)); }
    }
    let min_y = maxf(y_lo, 0.0) as i32;
    let max_y = minf(y_hi, (h - 1) as f32) as i32;
    if min_y > max_y { return; }
    let inv = 1.0 / area;
    let (l1dx, l1dy, l2dx, l2dy) = ((cy - ay) * inv, -(cx - ax) * inv, -(by - ay) * inv, (bx - ax) * inv);
    let plane = |k: usize| { let (d1, d2) = (b[k] - a[k], c[k] - a[k]); (a[k], d1 * l1dx + d2 * l2dx, d1 * l1dy + d2 * l2dy) };
    let (mut z0, zdx, zdy) = plane(2); let (q0, qdx, qdy) = plane(3);
    // polygonOffset as GPUs apply it: factor · max depth slope + units · r (depth resolution over the NDC range)
    if po.0 != 0.0 || po.1 != 0.0 { z0 += po.0 * maxf(zdx.abs(), zdy.abs()) + po.1 * (1.0 - ZMIN) * 5.96e-8; }
    let (r0, rdx, rdy) = plane(4); let (g0, gdx, gdy) = plane(5); let (b0, bdx, bdy) = plane(6); let (a0, adx, ady) = plane(7);
    let zmin = ZMIN;
    // per-pixel depth range test only when a vertex lies outside [zmin, 1] (far plane, or near-clip rounding)
    let zr = minf(a[2], minf(b[2], c[2])) < zmin || maxf(a[2], maxf(b[2], c[2])) > 1.0;
    let dtest = flags & F_DTEST != 0; let dwrite = flags & F_DWRITE != 0 && !blend; let dle = flags & F_DLE != 0;
    let lane = f32x4(0.0, 1.0, 2.0, 3.0); let lane_i = i32x4(0, 1, 2, 3);
    let (zdx4, qdx4, rdx4, gdx4, bdx4) = (f32x4_splat(zdx), f32x4_splat(qdx), f32x4_splat(rdx), f32x4_splat(gdx), f32x4_splat(bdx));
    let k255 = f32x4_splat(255.0); let half = f32x4_splat(0.5);
    let (zminv, onev) = (f32x4_splat(zmin), f32x4_splat(1.0));
    let alpha_bits = u32x4_splat(0xff000000);
    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let (mut lo, mut hi) = (min_x, max_x);
        for &(kind, x0, y0, s) in eg.iter() {
            if kind == 2 { continue; }
            let tf = ceil(x0 + (py - y0) * s - 0.5);
            if kind == 0 { let tt = tf as i32; if tt > lo { lo = tt; } } else { let tt = (tf - 1.0) as i32; if tt < hi { hi = tt; } }
        }
        if lo > hi { continue; }
        let dy = py - ay; let dx0 = lo as f32 + 0.5 - ax;
        let z = z0 + zdx * dx0 + zdy * dy; let q = q0 + qdx * dx0 + qdy * dy; let r = r0 + rdx * dx0 + rdy * dy;
        let g = g0 + gdx * dx0 + gdy * dy; let bb = b0 + bdx * dx0 + bdy * dy;
        let row = (y * w) as usize;
        if blend {
            let mut a = a0 + adx * dx0 + ady * dy; let (mut z, mut q, mut r, mut g, mut bb) = (z, q, r, g, bb);
            for x in lo..=hi {
                let ix = row + x as usize;
                if (!dtest || z < *DEPTH.add(ix) || (dle && z == *DEPTH.add(ix))) && (!zr || (z >= zmin && z <= 1.0)) {
                    let wq = 1.0 / q; let al = a * wq; let k = al * 255.0 * wq; let ia = 1.0 - al;
                    let p = COLOR.add(ix) as *mut u8;
                    *p = (r * k + *p as f32 * ia + 0.5) as u8;
                    *p.add(1) = (g * k + *p.add(1) as f32 * ia + 0.5) as u8;
                    *p.add(2) = (bb * k + *p.add(2) as f32 * ia + 0.5) as u8;
                }
                z += zdx; q += qdx; r += rdx; g += gdx; bb += bdx; a += adx;
            }
            continue;
        }
        // SIMD span: 4 pixels per step; buffers are padded so a partial tail can load/store whole vectors
        let mut zv = f32x4_add(f32x4_splat(z), f32x4_mul(lane, zdx4));
        let mut qv = f32x4_add(f32x4_splat(q), f32x4_mul(lane, qdx4));
        let mut rv = f32x4_add(f32x4_splat(r), f32x4_mul(lane, rdx4));
        let mut gv = f32x4_add(f32x4_splat(g), f32x4_mul(lane, gdx4));
        let mut bv = f32x4_add(f32x4_splat(bb), f32x4_mul(lane, bdx4));
        let four = f32x4_splat(4.0);
        let (z4, q4, r4, g4, b4) = (f32x4_mul(zdx4, four), f32x4_mul(qdx4, four), f32x4_mul(rdx4, four), f32x4_mul(gdx4, four), f32x4_mul(bdx4, four));
        let mut x = lo;
        while x <= hi {
            let ix = row + x as usize;
            let valid = i32x4_lt(lane_i, i32x4_splat(hi - x + 1));
            let dptr = DEPTH.add(ix) as *mut v128;
            let d = v128_load(dptr);
            let mut mask = valid;
            if dtest { mask = v128_and(mask, if dle { f32x4_le(zv, d) } else { f32x4_lt(zv, d) }); }
            if zr { mask = v128_and(mask, v128_and(f32x4_ge(zv, zminv), f32x4_le(zv, onev))); }
            if v128_any_true(mask) {
                let wq = f32x4_div(k255, qv);
                let ri = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(rv, wq), half));
                let gi = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(gv, wq), half));
                let bi = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(bv, wq), half));
                let clamp = |v: v128| i32x4_min(i32x4_max(v, i32x4_splat(0)), i32x4_splat(255));
                let px = v128_or(v128_or(alpha_bits, i32x4_shl(clamp(bi), 16)), v128_or(i32x4_shl(clamp(gi), 8), clamp(ri)));
                let cptr = COLOR.add(ix) as *mut v128;
                v128_store(cptr, v128_bitselect(px, v128_load(cptr), mask));
                if dwrite { v128_store(dptr, v128_bitselect(zv, d, mask)); }
            }
            zv = f32x4_add(zv, z4); qv = f32x4_add(qv, q4); rv = f32x4_add(rv, r4); gv = f32x4_add(gv, g4); bv = f32x4_add(bv, b4);
            x += 4;
        }
    }
}
