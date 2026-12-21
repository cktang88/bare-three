//! softraster: the hot loops of softrender (vertex transform + shading + rasterization) as no_std
//! WebAssembly with simd128. JS owns all memory layout (a bump allocator above __heap_base); this
//! module only reads/writes the pointers it is handed. Single-threaded, no allocation.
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
static mut SRGB: [u8; 4097] = [0; 4097];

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
pub unsafe extern "C" fn set_view(vp: *const f32, cam: *const f32, lights: *const f32, fog: *const f32, tm: i32, exposure: f32) {
    for i in 0..16 { VP[i] = *vp.add(i); }
    for i in 0..3 { CAM[i] = *cam.add(i); }
    for i in 0..6 { FOG[i] = *fog.add(i); }
    LIGHTS = lights; TM = tm; EXPOSURE = exposure;
}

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

// material block (f32): 0-2 colour, 3 k=(1-metal), 4 alpha2, 5-7 F0, 8-10 emissive, 11 opacity, 12 flags, 13 cull
const F_UNLIT: u32 = 1; const F_SPEC: u32 = 2; const F_FLAT: u32 = 4; const F_VCOL: u32 = 8;
const F_BLEND: u32 = 16; const F_DTEST: u32 = 32; const F_DWRITE: u32 = 64; const F_FOG: u32 = 128; const F_DOUBLE: u32 = 256;

struct Mat { c: [f32; 3], k: f32, a2: f32, f0: [f32; 3], em: [f32; 3], opacity: f32, flags: u32, cull: i32 }

unsafe fn read_mat(p: *const f32) -> Mat {
    let g = |i| *p.add(i);
    Mat { c: [g(0), g(1), g(2)], k: g(3), a2: g(4), f0: [g(5), g(6), g(7)], em: [g(8), g(9), g(10)], opacity: g(11), flags: g(12) as u32, cull: g(13) as i32 }
}

#[inline(always)]
fn dist_atten(d: f32, cutoff: f32, decay: f32) -> f32 {
    let mut f = powf(maxf(d, 0.01), -decay);
    if cutoff > 0.0 { let r = d / cutoff; let s = maxf(0.0, minf(1.0, 1.0 - r * r * r * r)); f *= s * s; }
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
        for _ in 0..np {
            let (mut lx, mut ly, mut lz) = (*q - p[0], *q.add(1) - p[1], *q.add(2) - p[2]);
            let dl = maxf(sqrt(lx * lx + ly * ly + lz * lz), 1e-6); lx /= dl; ly /= dl; lz /= dl;
            let f = dist_atten(dl, *q.add(6), *q.add(7));
            direct(lx, ly, lz, *q.add(3) * f, *q.add(4) * f, *q.add(5) * f);
            q = q.add(8);
        }
        for _ in 0..ns {
            let (mut lx, mut ly, mut lz) = (*q - p[0], *q.add(1) - p[1], *q.add(2) - p[2]);
            let dl = maxf(sqrt(lx * lx + ly * ly + lz * lz), 1e-6); lx /= dl; ly /= dl; lz /= dl;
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

// per-vertex scratch layout (f32 × 16): clip xyzw | screen x y z 1/w | rgb a | world xyz | outcode
const VS: usize = 16;

/// Transform, shade and rasterize one mesh. Positions/normals are tightly packed f32×3, colours f32×col_size,
/// indices u16 or u32 (idx=0 → non-indexed). Returns triangles that reached setup.
#[no_mangle]
pub unsafe extern "C" fn draw(pos: *const f32, nrm: *const f32, col: *const f32, col_size: i32, idx: *const u8, idx32: i32,
                              nverts: i32, tri_start: i32, tri_end: i32, model: *const f32, mat: *const f32, scratch: *mut f32) -> i32 {
    let m = read_mat(mat);
    let w = core::slice::from_raw_parts(model, 16);
    // normal matrix = inverse-transpose of the upper 3x3
    let (a, b, c, d, e, f, g, h, i) = (w[0], w[1], w[2], w[4], w[5], w[6], w[8], w[9], w[10]);
    let (ca, cb, cc) = (e * i - f * h, -(d * i - f * g), d * h - e * g);
    let det = a * ca + b * cb + c * cc;
    let k = if det != 0.0 { 1.0 / det } else { 1.0 };
    let nm = [ca * k, cb * k, cc * k, -(b * i - c * h) * k, (a * i - c * g) * k, -(a * h - b * g) * k, (b * f - c * e) * k, -(a * f - c * d) * k, (a * e - b * d) * k];
    let flat = m.flags & F_FLAT != 0 || nrm.is_null();
    let vcol = m.flags & F_VCOL != 0 && !col.is_null();
    let (wf, hf) = (W as f32, H as f32);
    let vp = &VP;
    let cam = CAM;
    // model-view-projection in SIMD columns for the clip transform
    let mut mvp = [0f32; 16];
    for cidx in 0..4 { for r in 0..4 {
        mvp[cidx * 4 + r] = vp[r] * w[cidx * 4] + vp[4 + r] * w[cidx * 4 + 1] + vp[8 + r] * w[cidx * 4 + 2] + vp[12 + r] * w[cidx * 4 + 3];
    } }
    let c0 = v128_load(mvp.as_ptr() as *const v128); let c1 = v128_load(mvp.as_ptr().add(4) as *const v128);
    let c2 = v128_load(mvp.as_ptr().add(8) as *const v128); let c3 = v128_load(mvp.as_ptr().add(12) as *const v128);
    let mut all_in = true;
    for vi in 0..nverts as usize {
        let (lx, ly, lz) = (*pos.add(vi * 3), *pos.add(vi * 3 + 1), *pos.add(vi * 3 + 2));
        let s = scratch.add(vi * VS);
        let clipv = f32x4_add(f32x4_add(f32x4_mul(c0, f32x4_splat(lx)), f32x4_mul(c1, f32x4_splat(ly))), f32x4_add(f32x4_mul(c2, f32x4_splat(lz)), c3));
        v128_store(s as *mut v128, clipv);
        let (cx, cy, cz, cw) = (f32x4_extract_lane::<0>(clipv), f32x4_extract_lane::<1>(clipv), f32x4_extract_lane::<2>(clipv), f32x4_extract_lane::<3>(clipv));
        let oc = (cx < -cw) as u32 | ((cx > cw) as u32) << 1 | ((cy < -cw) as u32) << 2 | ((cy > cw) as u32) << 3 | ((cz < -cw) as u32) << 4 | ((cz > cw) as u32) << 5;
        *s.add(15) = oc as f32;
        if cz + cw < 0.0 { all_in = false; } else {
            let iw = 1.0 / cw;
            *s.add(4) = (cx * iw * 0.5 + 0.5) * wf; *s.add(5) = (0.5 - cy * iw * 0.5) * hf; *s.add(6) = cz * iw; *s.add(7) = iw;
        }
        let wx = w[0] * lx + w[4] * ly + w[8] * lz + w[12];
        let wy = w[1] * lx + w[5] * ly + w[9] * lz + w[13];
        let wz = w[2] * lx + w[6] * ly + w[10] * lz + w[14];
        *s.add(12) = wx; *s.add(13) = wy; *s.add(14) = wz;
        let mut alb = m.c; let mut alpha = m.opacity;
        if vcol {
            let cp = col.add(vi * col_size as usize);
            alb = [alb[0] * *cp, alb[1] * *cp.add(1), alb[2] * *cp.add(2)];
            if col_size == 4 { alpha *= *cp.add(3); }
        }
        *s.add(11) = alpha;
        if flat { *s.add(8) = alb[0]; *s.add(9) = alb[1]; *s.add(10) = alb[2]; continue; }
        let (nx, ny, nz) = (*nrm.add(vi * 3), *nrm.add(vi * 3 + 1), *nrm.add(vi * 3 + 2));
        let (mut tx, mut ty, mut tz) = (nm[0] * nx + nm[3] * ny + nm[6] * nz, nm[1] * nx + nm[4] * ny + nm[7] * nz, nm[2] * nx + nm[5] * ny + nm[8] * nz);
        let nl = sqrt(tx * tx + ty * ty + tz * tz); let nl = if nl > 0.0 { 1.0 / nl } else { 1.0 };
        tx *= nl; ty *= nl; tz *= nl;
        let (vx, vy, vz) = (cam[0] - wx, cam[1] - wy, cam[2] - wz);
        let vd = maxf(sqrt(vx * vx + vy * vy + vz * vz), 1e-6);
        if m.flags & F_DOUBLE != 0 && tx * vx + ty * vy + tz * vz < 0.0 { tx = -tx; ty = -ty; tz = -tz; }
        let rgb = shade(&m, alb, [wx, wy, wz], [tx, ty, tz], [vx / vd, vy / vd, vz / vd], vd);
        *s.add(8) = rgb[0]; *s.add(9) = rgb[1]; *s.add(10) = rgb[2];
    }
    let mut cull = m.cull;
    if det < 0.0 && cull != 2 { cull = 1 - cull; }
    let blend = m.flags & F_BLEND != 0;
    let mut drawn = 0;
    let mut tri = [[0f32; 8]; 3];
    for t in tri_start as usize..tri_end as usize {
        let (i0, i1, i2) = if idx.is_null() { (t * 3, t * 3 + 1, t * 3 + 2) }
            else if idx32 != 0 { let p = idx as *const u32; (*p.add(t * 3) as usize, *p.add(t * 3 + 1) as usize, *p.add(t * 3 + 2) as usize) }
            else { let p = idx as *const u16; (*p.add(t * 3) as usize, *p.add(t * 3 + 1) as usize, *p.add(t * 3 + 2) as usize) };
        let (s0, s1, s2) = (scratch.add(i0 * VS), scratch.add(i1 * VS), scratch.add(i2 * VS));
        if (*s0.add(15) as u32) & (*s1.add(15) as u32) & (*s2.add(15) as u32) != 0 { continue; }
        drawn += 1;
        let mut face = [[0f32; 3]; 3];
        if flat {
            let (ux, uy, uz) = (*s1.add(12) - *s0.add(12), *s1.add(13) - *s0.add(13), *s1.add(14) - *s0.add(14));
            let (vx, vy, vz) = (*s2.add(12) - *s0.add(12), *s2.add(13) - *s0.add(13), *s2.add(14) - *s0.add(14));
            let (mut nx, mut ny, mut nz) = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
            let nl = sqrt(nx * nx + ny * ny + nz * nz); let nl = if nl > 0.0 { 1.0 / nl } else { 1.0 };
            nx *= nl; ny *= nl; nz *= nl;
            for (k, sp) in [s0, s1, s2].iter().enumerate() {
                let p = [*sp.add(12), *sp.add(13), *sp.add(14)];
                let (vx, vy, vz) = (cam[0] - p[0], cam[1] - p[1], cam[2] - p[2]);
                let vd = maxf(sqrt(vx * vx + vy * vy + vz * vz), 1e-6);
                let sg = if m.flags & F_DOUBLE != 0 && nx * vx + ny * vy + nz * vz < 0.0 { -1.0 } else { 1.0 };
                face[k] = shade(&m, [*sp.add(8), *sp.add(9), *sp.add(10)], p, [nx * sg, ny * sg, nz * sg], [vx / vd, vy / vd, vz / vd], vd);
            }
        }
        let near_ok = all_in || (*s0.add(2) + *s0.add(3) >= 0.0 && *s1.add(2) + *s1.add(3) >= 0.0 && *s2.add(2) + *s2.add(3) >= 0.0);
        if near_ok {
            for (k, sp) in [s0, s1, s2].iter().enumerate() {
                let rgb = if flat { face[k] } else { [*sp.add(8), *sp.add(9), *sp.add(10)] };
                tri[k] = [*sp.add(4), *sp.add(5), *sp.add(6), *sp.add(7), rgb[0], rgb[1], rgb[2], *sp.add(11)];
            }
            raster(&tri, cull, blend, m.flags);
        } else {
            // clip against w+z >= 0 (homogeneous), then project the fan
            let mut inp = [[0f32; 8]; 3];
            for (k, sp) in [s0, s1, s2].iter().enumerate() {
                let rgb = if flat { face[k] } else { [*sp.add(8), *sp.add(9), *sp.add(10)] };
                inp[k] = [**sp, *sp.add(1), *sp.add(2), *sp.add(3), rgb[0], rgb[1], rgb[2], *sp.add(11)];
            }
            let mut outp = [[0f32; 8]; 4]; let mut n = 0;
            for k in 0..3 {
                let (va, vb) = (inp[k], inp[(k + 1) % 3]);
                let (da, db) = (va[3] + va[2], vb[3] + vb[2]);
                if da >= 0.0 { outp[n] = va; n += 1; }
                if (da >= 0.0) != (db >= 0.0) {
                    let t = da / (da - db); let mut o = [0f32; 8];
                    for j in 0..8 { o[j] = va[j] + (vb[j] - va[j]) * t; }
                    outp[n] = o; n += 1;
                }
            }
            if n < 3 { continue; }
            for o in outp.iter_mut().take(n) {
                let iw = 1.0 / o[3];
                o[0] = (o[0] * iw * 0.5 + 0.5) * wf; o[1] = (0.5 - o[1] * iw * 0.5) * hf; o[2] *= iw; o[3] = iw;
            }
            for k in 1..n - 1 { tri[0] = outp[0]; tri[1] = outp[k]; tri[2] = outp[k + 1]; raster(&tri, cull, blend, m.flags); }
        }
    }
    drawn
}

#[inline(always)]
unsafe fn raster(t: &[[f32; 8]; 3], cull: i32, blend: bool, flags: u32) {
    let mut area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]);
    if area == 0.0 || area.is_nan() { return; }
    let front = area < 0.0; // screen y down: CCW in NDC is negative here
    if (cull == 0 && !front) || (cull == 1 && front) { return; }
    let (a, mut b, mut c) = (&t[0], &t[1], &t[2]);
    if area < 0.0 { core::mem::swap(&mut b, &mut c); area = -area; }
    let (ax, ay, bx, by, cx, cy) = (a[0], a[1], b[0], b[1], c[0], c[1]);
    let (w, h) = (W, H);
    let min_x = maxf(ceil(minf(ax, minf(bx, cx)) - 0.5), 0.0) as i32;
    let max_x = minf(floor(maxf(ax, maxf(bx, cx)) - 0.5), (w - 1) as f32) as i32;
    let min_y = maxf(ceil(minf(ay, minf(by, cy)) - 0.5), 0.0) as i32;
    let max_y = minf(floor(maxf(ay, maxf(by, cy)) - 0.5), (h - 1) as f32) as i32;
    if min_x > max_x || min_y > max_y { return; }
    let inv = 1.0 / area;
    let (ex1, ey1, ex2, ey2) = (bx - ax, by - ay, cx - ax, cy - ay);
    let (l1dx, l1dy, l2dx, l2dy) = (ey2 * inv, -ex2 * inv, -ey1 * inv, ex1 * inv);
    let plane = |k: usize| { let (d1, d2) = (b[k] - a[k], c[k] - a[k]); (a[k], d1 * l1dx + d2 * l2dx, d1 * l1dy + d2 * l2dy) };
    let (z0, zdx, zdy) = plane(2);
    let (r0, rdx, rdy) = plane(4); let (g0, gdx, gdy) = plane(5); let (b0, bdx, bdy) = plane(6); let (a0, adx, ady) = plane(7);
    let e = [(-(cy - by), cx - bx, (cy - by) * bx - (cx - bx) * by), (-(ay - cy), ax - cx, (ay - cy) * cx - (ax - cx) * cy), (-(by - ay), bx - ax, (by - ay) * ax - (bx - ax) * ay)];
    let dtest = flags & F_DTEST != 0; let dwrite = flags & F_DWRITE != 0 && !blend;
    let lane = f32x4(0.0, 1.0, 2.0, 3.0); let lane_i = i32x4(0, 1, 2, 3);
    let (zdx4, rdx4, gdx4, bdx4) = (f32x4_splat(zdx), f32x4_splat(rdx), f32x4_splat(gdx), f32x4_splat(bdx));
    let k255 = f32x4_splat(255.0); let half = f32x4_splat(0.5); let neg1 = f32x4_splat(-1.0);
    let alpha_bits = u32x4_splat(0xff000000);
    'row: for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let (mut lo, mut hi) = (min_x, max_x);
        for &(ex, ey, ec) in e.iter() {
            let cc = ey * py + ec;
            if ex > 0.0 { let tt = ceil(-cc / ex - 0.5) as i32; if tt > lo { lo = tt; } }
            else if ex < 0.0 { let tt = floor(-cc / ex - 0.5) as i32; if tt < hi { hi = tt; } }
            else if cc < 0.0 { continue 'row; }
        }
        if lo > hi { continue; }
        let dy = py - ay; let dx0 = lo as f32 + 0.5 - ax;
        let z = z0 + zdx * dx0 + zdy * dy; let r = r0 + rdx * dx0 + rdy * dy;
        let g = g0 + gdx * dx0 + gdy * dy; let bb = b0 + bdx * dx0 + bdy * dy;
        let row = (y * w) as usize;
        if blend {
            let mut a = a0 + adx * dx0 + ady * dy; let (mut z, mut r, mut g, mut bb) = (z, r, g, bb);
            for x in lo..=hi {
                let ix = row + x as usize;
                if !dtest || (z < *DEPTH.add(ix) && z >= -1.0) {
                    let p = COLOR.add(ix) as *mut u8; let ia = 1.0 - a;
                    *p = (r * a * 255.0 + *p as f32 * ia) as u8;
                    *p.add(1) = (g * a * 255.0 + *p.add(1) as f32 * ia) as u8;
                    *p.add(2) = (bb * a * 255.0 + *p.add(2) as f32 * ia) as u8;
                }
                z += zdx; r += rdx; g += gdx; bb += bdx; a += adx;
            }
            continue;
        }
        // SIMD span: 4 pixels per step; buffers are padded so a partial tail can load/store whole vectors
        let mut zv = f32x4_add(f32x4_splat(z), f32x4_mul(lane, zdx4));
        let mut rv = f32x4_add(f32x4_splat(r), f32x4_mul(lane, rdx4));
        let mut gv = f32x4_add(f32x4_splat(g), f32x4_mul(lane, gdx4));
        let mut bv = f32x4_add(f32x4_splat(bb), f32x4_mul(lane, bdx4));
        let (z4, r4, g4, b4) = (f32x4_mul(zdx4, f32x4_splat(4.0)), f32x4_mul(rdx4, f32x4_splat(4.0)), f32x4_mul(gdx4, f32x4_splat(4.0)), f32x4_mul(bdx4, f32x4_splat(4.0)));
        let mut x = lo;
        while x <= hi {
            let ix = row + x as usize;
            let valid = i32x4_lt(lane_i, i32x4_splat(hi - x + 1));
            let dptr = DEPTH.add(ix) as *mut v128;
            let d = v128_load(dptr);
            let mut mask = valid;
            if dtest { mask = v128_and(mask, v128_and(f32x4_lt(zv, d), f32x4_ge(zv, neg1))); }
            if v128_any_true(mask) {
                let ri = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(rv, k255), half));
                let gi = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(gv, k255), half));
                let bi = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(bv, k255), half));
                let clamp = |v: v128| i32x4_min(i32x4_max(v, i32x4_splat(0)), i32x4_splat(255));
                let px = v128_or(v128_or(alpha_bits, i32x4_shl(clamp(bi), 16)), v128_or(i32x4_shl(clamp(gi), 8), clamp(ri)));
                let cptr = COLOR.add(ix) as *mut v128;
                v128_store(cptr, v128_bitselect(px, v128_load(cptr), mask));
                if dwrite { v128_store(dptr, v128_bitselect(zv, d, mask)); }
            }
            zv = f32x4_add(zv, z4); rv = f32x4_add(rv, r4); gv = f32x4_add(gv, g4); bv = f32x4_add(bv, b4);
            x += 4;
        }
    }
}
