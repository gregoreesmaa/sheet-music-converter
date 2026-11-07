//! Resident-buffer single-submit execution for the GPU degradation chain.
//!
//! Pipeline integration: the photo-degrade `--gpu` path runs this chain via
//! `GpuContext::chain_full` (same device, one submit per call) — twice per
//! file, split at the CPU framing seam (pre: grain/bend/persp, post:
//! rot/blur/light/CA/noise), because framing must stay between the
//! perspective warp and the rotation. `ResidentChain` below is the
//! own-device proof executor its tests compare against.
#![allow(dead_code)]
//!
//! The photo-degrade `--gpu` path runs the dense stages in this order
//! (see `photo-degrade/src/main.rs` + `gpu_backend.rs`):
//! grain -> bend -> perspective-resample -> rotation-resample ->
//! blur -> lighting -> chromatic -> noise.
//! Each `GpuContext` method today does its own upload / submit / download
//! round-trip (the fused `bend_persp` / `light_ca` pairs merge two each).
//! This module uploads once into resident ping-pong buffers, runs all
//! eight stages buffer-to-buffer in ONE encoder / submit, and downloads
//! once at the end.
//!
//! Dim-change choice: only rotation changes dims (perspective keeps the
//! canvas; every other stage is same-dims). Instead of chaining only the
//! fixed-dims suffix, the resident buffers are allocated at max-dims
//! (input vs rotated canvas) and every kernel keeps its explicit
//! src/dst dims uniforms, so each pass touches only its active region.
//! Overallocation is bounded: +/-10 deg rotation grows pixel count by at
//! most ~1.35x (square image; less for page aspect ratios). One submit
//! for the whole chain beats a suffix-only chain that would leave the
//! grain/bend/persp/rotation round-trips on the table.
//!
//! Numerics: the dispatches below use WGSL identical to the kernels in
//! `gpu.rs`, the same param packing as the matching `GpuContext` methods,
//! and the same stage order, so the chained path is BIT-EXACT vs the
//! current separate-call path (proven by `chained_is_bit_exact` and, on the
//! shared device, by `shared_chain_bit_exact_vs_separate_calls`). The blur
//! kernel carries an additional tilt-blend branch (uniform mode is bit-exact
//! vs `blur()`; tilt mode blends in-kernel); `GpuContext::chain_full` runs
//! the tilt-capable copy while the single-call `blur()` keeps the pure
//! kernel.
//! The WGSL is embedded here verbatim for the own-device proof executor.
//! Production runs on the shared device via `GpuContext::chain_full`, which
//! reuses `gpu.rs` pipelines for every stage except blur (tilt-capable copy
//! above); the triple-proof test fails if the two copies drift.
//!
//! Round-trips for the 8-stage sequence: 8 -> 1 vs naive separate calls
//! (7 round-trips eliminated); 6 -> 1 vs the current best fused pairs
//! (`bend_persp` + `light_ca`), i.e. 5 round-trips (5 uploads, 5
//! downloads, 5 device syncs) eliminated per image.

use super::gpu::{rotscale_prm, BendKnobs, LightingKnobs};
use wgpu::util::DeviceExt;

// ---------------------------------------------------------------------------
// WGSL kernels: verbatim copies of the kernels in `gpu.rs` (see module docs
// for why they live here). Any edit must be mirrored in both files.
// ---------------------------------------------------------------------------

const CHAIN_RESAMPLE: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Params { row0 : vec4<f32>, row1 : vec4<f32>, row2 : vec4<f32>, fill : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Params;

fn tap(ix : i32, iy : i32) -> vec3<f32> {
    if (ix < 0 || iy < 0 || ix >= i32(dims.src_w) || iy >= i32(dims.src_h)) {
        return vec3<f32>(prm.fill[0], prm.fill[1], prm.fill[2]);
    }
    let i = (u32(iy) * dims.src_w + u32(ix)) * 3u;
    return vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let fx = f32(x);
    let fy = f32(y);
    let ww = prm.row2.x * fx + prm.row2.y * fy + prm.row2.z;
    let sx = (prm.row0.x * fx + prm.row0.y * fy + prm.row0.z) / ww;
    let sy = (prm.row1.x * fx + prm.row1.y * fy + prm.row1.z) / ww;
    let x0 = i32(floor(sx));
    let y0 = i32(floor(sy));
    let tx = sx - f32(x0);
    let ty = sy - f32(y0);
    let top = tap(x0, y0) * (1.0 - tx) + tap(x0 + 1, y0) * tx;
    let bot = tap(x0, y0 + 1) * (1.0 - tx) + tap(x0 + 1, y0 + 1) * tx;
    let out = top * (1.0 - ty) + bot * ty;
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = out.x;
    dst[i + 1u] = out.y;
    dst[i + 2u] = out.z;
}
"#;

const CHAIN_GRAIN: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Grn { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Grn;

fn pcg01(seed : u32, x : u32, y : u32, n : u32) -> f32 {
    var state = (seed ^ (x * 374761393u) ^ (y * 668265263u) ^ (n * 2246822519u))
        * 747796405u + 2891336453u;
    let word = ((state >> (u32(state >> 28u) + 4u)) ^ state) * 277803737u;
    let out = (word >> 22u) ^ word;
    return f32(out) / 4294967295.0;
}

fn ih4(seed : u32, x : u32, y : u32, b : u32) -> f32 {
    let s = pcg01(seed, x, y, b) + pcg01(seed, x, y, b + 1u)
          + pcg01(seed, x, y, b + 2u) + pcg01(seed, x, y, b + 3u);
    return (s - 2.0) * 1.7320508075688772;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let sigma = prm.a.x;
    let seed = bitcast<u32>(prm.a.y);
    let prob = prm.a.z;
    let s = prm.a.w;
    let g0 = ih4(seed, x, y, 0u);
    let g1 = ih4(seed, x, y, 4u);
    let g2 = ih4(seed, x, y, 8u);
    var dd = 0.0;
    if (pcg01(seed, x, y, 12u) < prob) {
        dd = (10.0 + 25.0 * pcg01(seed, x, y, 13u)) * s;
    }
    let i = (y * dims.src_w + x) * 3u;
    dst[i] = clamp(src[i] + g0 * sigma + prm.b.x - dd, 0.0, 255.0);
    dst[i + 1u] = clamp(src[i + 1u] + g1 * sigma + prm.b.y - dd, 0.0, 255.0);
    dst[i + 2u] = clamp(src[i + 2u] + g2 * sigma + prm.b.z - dd, 0.0, 255.0);
}
"#;
const CHAIN_BEND: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Bnd { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Bnd;

fn tap(ix : i32, iy : i32) -> vec3<f32> {
    if (ix < 0 || iy < 0 || ix >= i32(dims.src_w) || iy >= i32(dims.src_h)) {
        return vec3<f32>(246.0, 243.0, 236.0);
    }
    let i = (u32(iy) * dims.src_w + u32(ix)) * 3u;
    return vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let fx = f32(x);
    let fy = f32(y);
    let wf = prm.d.x;
    let hf = prm.d.y;
    let curl_px = prm.a.y;
    let curl_shade = prm.a.z;
    var sx = fx;
    var sy = fy;
    var shade = 1.0;
    let mode = u32(prm.a.x);
    if (mode == 0u) {
        // Book-spine gutter: smooth squeeze + shade, continuous across fold.
        let t = (fx - prm.b.x) / max(prm.b.y, 1.0);
        let g = exp(-t * t);
        sx = prm.b.x + (fx - prm.b.x) * (1.0 - prm.b.z * g);
        shade = 1.0 - curl_shade * g;
    } else if (mode == 1u) {
        // Hand-held ripple: sinusoidal offsets, mild brightness roll.
        let p1 = 6.283185307179586 * prm.c.x * fy / hf + prm.c.z;
        let p2 = 6.283185307179586 * prm.c.y * fx / wf + prm.c.z;
        sx = fx + curl_px * 0.5 * sin(p1);
        sy = fy + curl_px * 0.3 * cos(p2);
        shade = 1.0 - curl_shade * 0.4 * abs(sin(p1));
    } else {
        // Edge curl toward one side.
        let eid = u32(prm.a.w);
        var edge = 0.0;
        var along = 0.0;
        if (eid == 0u) {
            edge = 1.0 - fx / wf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * fy / hf);
            sx = fx + curl_px * edge * edge * along;
        } else if (eid == 1u) {
            edge = fx / wf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * fy / hf);
            sx = fx - curl_px * edge * edge * along;
        } else if (eid == 2u) {
            edge = 1.0 - fy / hf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * fx / wf);
            sy = fy + curl_px * edge * edge * along;
        } else {
            edge = fy / hf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * fx / wf);
            sy = fy - curl_px * edge * edge * along;
        }
        shade = 1.0 - curl_shade * edge * edge;
    }
    let x0 = i32(floor(sx));
    let y0 = i32(floor(sy));
    let tx = sx - f32(x0);
    let ty = sy - f32(y0);
    let top = tap(x0, y0) * (1.0 - tx) + tap(x0 + 1, y0) * tx;
    let bot = tap(x0, y0 + 1) * (1.0 - tx) + tap(x0 + 1, y0 + 1) * tx;
    let out = (top * (1.0 - ty) + bot * ty) * shade;
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = out.x;
    dst[i + 1u] = out.y;
    dst[i + 2u] = out.z;
}
"#;

pub(crate) const CHAIN_BLUR: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Blr { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Blr;

fn tap(ix : i32, iy : i32) -> vec3<f32> {
    let cx = clamp(ix, 0, i32(dims.src_w) - 1);
    let cy = clamp(iy, 0, i32(dims.src_h) - 1);
    let i = (u32(cy) * dims.src_w + u32(cx)) * 3u;
    return vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let r = i32(prm.a.y);
    if (r <= 0) {
        let i = (y * dims.src_w + x) * 3u;
        dst[i] = src[i];
        dst[i + 1u] = src[i + 1u];
        dst[i + 2u] = src[i + 2u];
        return;
    }
    let s2 = 2.0 * prm.a.x * prm.a.x;
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var norm = 0.0;
    for (var ky = -r; ky <= r; ky++) {
        for (var kx = -r; kx <= r; kx++) {
            let wgt = exp(-f32(kx * kx + ky * ky) / s2);
            acc += tap(i32(x) + kx, i32(y) + ky) * wgt;
            norm += wgt;
        }
    }
    // Tilt-shift focus blend (same formula as the `photo-degrade` focus
    // stage): sharp center tap blended with the blurred value under a
    // smoothstep band in y. Uniform mode (`b.x == 0`) skips the blend and
    // stays bit-exact vs the separate blur call.
    let blurred = acc / norm;
    var out = blurred;
    if (prm.b.x > 0.5) {
        let hgt = max(f32(dims.dst_h), 1.0);
        let d = abs(f32(y) / hgt - prm.a.z);
        var m = clamp((d - prm.a.w) / 0.08, 0.0, 1.0);
        m = m * m * (3.0 - 2.0 * m);
        let sharp = tap(i32(x), i32(y));
        out = sharp * (1.0 - m) + blurred * m;
    }
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = out.x;
    dst[i + 1u] = out.y;
    dst[i + 2u] = out.z;
}
"#;
const CHAIN_LIGHTING: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Lit { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Lit;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let fx = f32(x);
    let fy = f32(y);
    let gdx = fx - prm.a.x;
    let gdy = fy - prm.a.y;
    let gd = sqrt(gdx * gdx + gdy * gdy);
    let g = 1.0 - gd / max(prm.a.z, 1e-6);
    let add = prm.a.w * 255.0 * max(g, 0.0) * max(g, 0.0);
    let t = ((fx - prm.c.x) * prm.b.x + (fy - prm.c.y) * prm.b.y) / max(prm.c.z, 1e-6) + 0.5;
    let shadow = 1.0 - prm.b.z * clamp(t, 0.0, 1.0);
    let cdx = fx - prm.c.x;
    let cdy = fy - prm.c.y;
    let cd = sqrt(cdx * cdx + cdy * cdy) / max(prm.c.w, 1e-6);
    let vig = 1.0 - prm.b.w * cd * cd;
    let m = max(shadow * vig, 0.0);
    let i = (y * dims.src_w + x) * 3u;
    dst[i] = clamp(src[i] * m + add, 0.0, 255.0);
    dst[i + 1u] = clamp(src[i + 1u] * m + add, 0.0, 255.0);
    dst[i + 2u] = clamp(src[i + 2u] * m + add, 0.0, 255.0);
}
"#;

const CHAIN_CA: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Ca { a : vec4<f32>, b : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Ca;

fn tap(ix : i32, iy : i32) -> vec3<f32> {
    if (ix < 0 || iy < 0 || ix >= i32(dims.src_w) || iy >= i32(dims.src_h)) {
        return vec3<f32>(prm.b.x, prm.b.y, prm.b.z);
    }
    let i = (u32(iy) * dims.src_w + u32(ix)) * 3u;
    return vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
}

fn sample_at(sx : f32, sy : f32) -> vec3<f32> {
    let x0 = i32(floor(sx));
    let y0 = i32(floor(sy));
    let tx = sx - f32(x0);
    let ty = sy - f32(y0);
    let top = tap(x0, y0) * (1.0 - tx) + tap(x0 + 1, y0) * tx;
    let bot = tap(x0, y0 + 1) * (1.0 - tx) + tap(x0 + 1, y0 + 1) * tx;
    return top * (1.0 - ty) + bot * ty;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let fx = f32(x);
    let fy = f32(y);
    let dx = (fx - prm.a.x) / max(prm.a.z, 1.0);
    let dy = (fy - prm.a.y) / max(prm.a.w, 1.0);
    let k = prm.b.w;
    let r = sample_at(fx - dx * k, fy - dy * k);
    let b = sample_at(fx + dx * k, fy + dy * k);
    let i = (y * dims.src_w + x) * 3u;
    dst[i] = clamp(r.x, 0.0, 255.0);
    dst[i + 1u] = clamp(src[i + 1u], 0.0, 255.0);
    dst[i + 2u] = clamp(b.z, 0.0, 255.0);
}
"#;

const CHAIN_NOISE: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Nse { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Nse;

fn pcg01(seed : u32, x : u32, y : u32, n : u32) -> f32 {
    var state = (seed ^ (x * 374761393u) ^ (y * 668265263u) ^ (n * 2246822519u))
        * 747796405u + 2891336453u;
    let word = ((state >> (u32(state >> 28u) + 4u)) ^ state) * 277803737u;
    let out = (word >> 22u) ^ word;
    return f32(out) / 4294967295.0;
}

fn ih4(seed : u32, x : u32, y : u32, b : u32) -> f32 {
    let s = pcg01(seed, x, y, b) + pcg01(seed, x, y, b + 1u)
          + pcg01(seed, x, y, b + 2u) + pcg01(seed, x, y, b + 3u);
    return (s - 2.0) * 1.7320508075688772;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let sigma = prm.a.x;
    let seed = bitcast<u32>(prm.a.y);
    // One independent Irwin-Hall-4 Gaussian per channel (base b = 0).
    let g0 = ih4(seed, x, y, 0u);
    let g1 = ih4(seed, x, y, 4u);
    let g2 = ih4(seed, x, y, 8u);
    let i = (y * dims.src_w + x) * 3u;
    dst[i] = clamp(src[i] + g0 * sigma, 0.0, 255.0);
    dst[i + 1u] = clamp(src[i + 1u] + g1 * sigma, 0.0, 255.0);
    dst[i + 2u] = clamp(src[i + 2u] + g2 * sigma, 0.0, 255.0);
}
"#;

// Verbatim mirror of `gpu.rs::AFFINE_SHADER` (fused rotate+downscale). Any
// edit must be mirrored in both files; the affine agreement test fails on
// drift. Packing: `super::gpu::rotscale_prm` (shared, not mirrored).
const CHAIN_AFFINE: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Aff { r0 : vec4<f32>, r1 : vec4<f32>, aux : vec4<f32>, fill : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Aff;

fn tap(ix : i32, iy : i32) -> vec3<f32> {
    if (ix < 0 || iy < 0 || ix >= i32(dims.src_w) || iy >= i32(dims.src_h)) {
        return vec3<f32>(prm.fill[0], prm.fill[1], prm.fill[2]);
    }
    let i = (u32(iy) * dims.src_w + u32(ix)) * 3u;
    return vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let xr = f32(x) * prm.aux.z;
    let yr = f32(y) * prm.aux.w;
    var out : vec3<f32>;
    if (xr < 0.0 || yr < 0.0 || xr >= prm.aux.x || yr >= prm.aux.y) {
        out = vec3<f32>(prm.fill[0], prm.fill[1], prm.fill[2]);
    } else {
        let sx_ = prm.r0.x * xr + prm.r0.y * yr + prm.r0.z;
        let sy_ = prm.r1.x * xr + prm.r1.y * yr + prm.r1.z;
        let x0 = i32(floor(sx_));
        let y0 = i32(floor(sy_));
        let tx = sx_ - f32(x0);
        let ty = sy_ - f32(y0);
        let top = tap(x0, y0) * (1.0 - tx) + tap(x0 + 1, y0) * tx;
        let bot = tap(x0, y0 + 1) * (1.0 - tx) + tap(x0 + 1, y0 + 1) * tx;
        out = top * (1.0 - ty) + bot * ty;
    }
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = out.x;
    dst[i + 1u] = out.y;
    dst[i + 2u] = out.z;
}
"#;

// Verbatim mirror of `gpu.rs::MOTION_SHADER` (directional box blur). The
// resident chain previously had no motion stage; this mirror backs the
// extended light+CA+motion fusion below.
const CHAIN_MOTION: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Mot { a : vec4<f32>, b : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Mot;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let dx = prm.a.x;
    let dy = prm.a.y;
    let r = i32(prm.a.z);
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var taps = 0u;
    for (var k = -r; k <= r; k++) {
        let nx = clamp(i32(x) + i32(round(dx * f32(k))), 0, i32(dims.src_w) - 1);
        let ny = clamp(i32(y) + i32(round(dy * f32(k))), 0, i32(dims.src_h) - 1);
        let j = (u32(ny) * dims.src_w + u32(nx)) * 3u;
        acc += vec3<f32>(src[j], src[j + 1u], src[j + 2u]);
        taps += 1u;
    }
    let i = (y * dims.src_w + x) * 3u;
    let inv = 1.0 / f32(taps);
    dst[i] = acc.x * inv;
    dst[i + 1u] = acc.y * inv;
    dst[i + 2u] = acc.z * inv;
}
"#;

// Verbatim mirror of `gpu.rs::BEND_PERSP_SAMPLE_SHADER` (single-pass
// bend+perspective via the hardware bilinear sampler). Any edit must be
// mirrored in both files; the sample-path agreement test fails on drift.
const CHAIN_BEND_PERSP_SAMPLE: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Bnd { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }
struct Prsp { row0 : vec4<f32>, row1 : vec4<f32>, row2 : vec4<f32>, fill : vec4<f32> }

@group(0) @binding(0) var src_tex : texture_2d<f32>;
@group(0) @binding(1) var samp : sampler;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> bnd : Bnd;
@group(0) @binding(4) var<uniform> prm : Prsp;
@group(0) @binding(5) var<storage, read_write> dst : array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let fx = f32(x);
    let fy = f32(y);
    // B o H^-1 (see `gpu.rs` for the order rationale): homography inverse
    // first, then the bend displacement evaluated at the mapped point.
    let ww = prm.row2.x * fx + prm.row2.y * fy + prm.row2.z;
    let qx = (prm.row0.x * fx + prm.row0.y * fy + prm.row0.z) / ww;
    let qy = (prm.row1.x * fx + prm.row1.y * fy + prm.row1.z) / ww;
    let wf = bnd.d.x;
    let hf = bnd.d.y;
    let curl_px = bnd.a.y;
    let curl_shade = bnd.a.z;
    var sx = qx;
    var sy = qy;
    var shade = 1.0;
    let mode = u32(bnd.a.x);
    if (mode == 0u) {
        let t = (qx - bnd.b.x) / max(bnd.b.y, 1.0);
        let g = exp(-t * t);
        sx = bnd.b.x + (qx - bnd.b.x) * (1.0 - bnd.b.z * g);
        shade = 1.0 - curl_shade * g;
    } else if (mode == 1u) {
        let p1 = 6.283185307179586 * bnd.c.x * qy / hf + bnd.c.z;
        let p2 = 6.283185307179586 * bnd.c.y * qx / wf + bnd.c.z;
        sx = qx + curl_px * 0.5 * sin(p1);
        sy = qy + curl_px * 0.3 * cos(p2);
        shade = 1.0 - curl_shade * 0.4 * abs(sin(p1));
    } else {
        let eid = u32(bnd.a.w);
        var edge = 0.0;
        var along = 0.0;
        if (eid == 0u) {
            edge = 1.0 - qx / wf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * qy / hf);
            sx = qx + curl_px * edge * edge * along;
        } else if (eid == 1u) {
            edge = qx / wf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * qy / hf);
            sx = qx - curl_px * edge * edge * along;
        } else if (eid == 2u) {
            edge = 1.0 - qy / hf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * qx / wf);
            sy = qy + curl_px * edge * edge * along;
        } else {
            edge = qy / hf;
            along = 0.6 + 0.4 * sin(3.141592653589793 * qx / wf);
            sy = qy - curl_px * edge * edge * along;
        }
        shade = 1.0 - curl_shade * edge * edge;
    }
    let tw = f32(dims.src_w) + 2.0;
    let th = f32(dims.src_h) + 2.0;
    let v = textureSampleLevel(src_tex, samp, vec2<f32>((sx + 1.5) / tw, (sy + 1.5) / th), 0.0);
    let out = v * 255.0 * shade;
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = out.x;
    dst[i + 1u] = out.y;
    dst[i + 2u] = out.z;
}
"#;
/// Knobs for one resident-chain run, mirroring the photo-degrade `--gpu`
/// stage order: grain -> bend -> perspective -> rotation -> blur ->
/// lighting -> chromatic -> noise. Knob structs are the shared `gpu.rs`
/// types so callers pass exactly what the separate calls take.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct ChainConfig {
    pub grain_sigma: f32,
    pub grain_seed: u32,
    pub grain_speckle_prob: f32,
    pub grain_strength: f32,
    pub grain_warm: [f32; 3],
    pub bend: BendKnobs,
    /// Row-major 3x3 inverse map for the perspective warp (same convention
    /// as `GpuContext::resample`).
    pub persp_inv: [f32; 9],
    /// Rotation degrees (same sign convention as `rotation_frame`:
    /// positive = clockwise in image coordinates). The canvas expands.
    pub rot_deg: f32,
    pub blur_sigma: f32,
    pub light: LightingKnobs,
    pub ca_px: f32,
    pub noise_sigma: f32,
    pub noise_seed: u32,
    /// Per-stage run flags (false = skip the pass; the resident buffer is
    /// untouched, exactly as if the stage gate failed in `photo-degrade`).
    /// The two chain segments (`photo-degrade` pre/post CPU framing seam)
    /// set only their stages' flags. `run_light` is normally true: the
    /// lighting stage has no gate in the pipeline.
    pub run_grain: bool,
    pub run_bend: bool,
    pub run_persp: bool,
    pub run_rot: bool,
    pub run_blur: bool,
    pub run_light: bool,
    pub run_ca: bool,
    pub run_noise: bool,
    /// Tilt-shift focus blend for the blur pass: when true, each pixel
    /// blends sharp/blurred with a smoothstep band (`focus_y`, `focus_h`
    /// in fractions of height, same formula as the `photo-degrade` focus
    /// stage); when false the pass is a pure blur, bit-exact vs the
    /// separate `GpuContext::blur` call.
    pub tilt_active: bool,
    pub focus_y: f32,
    pub focus_h: f32,
}

/// Resident-buffer chain runner: own device/queue plus one pipeline per
/// stage. Pipelines are created once; `run` uploads once, dispatches all
/// eight stages into ping-pong buffers in a single encoder/submit, and
/// downloads once.
#[allow(dead_code)]
pub struct ResidentChain {
    device: wgpu::Device,
    queue: wgpu::Queue,
    grain_pipe: wgpu::ComputePipeline,
    bend_pipe: wgpu::ComputePipeline,
    resample_pipe: wgpu::ComputePipeline,
    blur_pipe: wgpu::ComputePipeline,
    light_pipe: wgpu::ComputePipeline,
    ca_pipe: wgpu::ComputePipeline,
    noise_pipe: wgpu::ComputePipeline,
    affine_pipe: wgpu::ComputePipeline,
    motion_pipe: wgpu::ComputePipeline,
    bend_persp_sample_pipe: wgpu::ComputePipeline,
}

#[allow(dead_code)]
fn make_pipe(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ComputePipeline {
    let sh = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &sh,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

#[allow(dead_code)]
impl ResidentChain {
    /// Fallible constructor (mirrors `GpuContext::try_new` adapter setup).
    pub async fn try_new() -> Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::all();
        let instance = wgpu::Instance::new(desc);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no GPU adapter: {e:?}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .map_err(|e| format!("request_device failed: {e:?}"))?;
        Ok(Self {
            grain_pipe: make_pipe(&device, "chain-grain", CHAIN_GRAIN),
            bend_pipe: make_pipe(&device, "chain-bend", CHAIN_BEND),
            resample_pipe: make_pipe(&device, "chain-resample", CHAIN_RESAMPLE),
            blur_pipe: make_pipe(&device, "chain-blur", CHAIN_BLUR),
            light_pipe: make_pipe(&device, "chain-light", CHAIN_LIGHTING),
            ca_pipe: make_pipe(&device, "chain-ca", CHAIN_CA),
            noise_pipe: make_pipe(&device, "chain-noise", CHAIN_NOISE),
            affine_pipe: make_pipe(&device, "chain-affine", CHAIN_AFFINE),
            motion_pipe: make_pipe(&device, "chain-motion", CHAIN_MOTION),
            bend_persp_sample_pipe: make_pipe(
                &device,
                "chain-bend-persp-sample",
                CHAIN_BEND_PERSP_SAMPLE,
            ),
            device,
            queue,
        })
    }

    /// Bind one stage: src/dst resident buffers plus fresh dims/prm
    /// uniforms. Returns the bind group and the two uniform buffers; the
    /// caller must keep all three alive until after `queue.submit`.
    fn bind_stage(
        &self,
        pipe: &wgpu::ComputePipeline,
        tag: &str,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        dims: [u32; 4],
        prm: [f32; 16],
    ) -> (wgpu::BindGroup, wgpu::Buffer, wgpu::Buffer) {
        let dims_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&dims),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let prm_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&prm),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(tag),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: prm_buf.as_entire_binding() },
            ],
        });
        (bind, dims_buf, prm_buf)
    }
}

/// Canvas expansion for `rot_deg`, same formula as `rotation_frame` and
/// `GpuContext::fused`: smallest ceil canvas that fits the rotated page.
#[allow(dead_code)]
pub(crate) fn rotation_dims(rot_deg: f32, w: u32, h: u32) -> (u32, u32) {
    let th = rot_deg.to_radians();
    let (sn, cs) = (th.sin().abs(), th.cos().abs());
    (
        ((w as f32) * cs + (h as f32) * sn).ceil().max(1.0) as u32,
        ((w as f32) * sn + (h as f32) * cs).ceil().max(1.0) as u32,
    )
}

/// Inverse map (dst -> src) for the expanded rotation canvas, same
/// convention as `rotation_frame`: positive degrees rotate clockwise in
/// image coordinates; desk-tone fill outside the source.
#[allow(dead_code)]
pub(crate) fn rotation_inv(rot_deg: f32, w: u32, h: u32, w2: u32, h2: u32) -> [f32; 9] {
    let th = rot_deg.to_radians();
    let (snt, cst) = (th.sin(), th.cos());
    let (cx0, cy0) = (w as f32 / 2.0, h as f32 / 2.0);
    let (cx1, cy1) = (w2 as f32 / 2.0, h2 as f32 / 2.0);
    [
        cst,
        snt,
        cx0 - cst * cx1 - snt * cy1,
        -snt,
        cst,
        cy0 + snt * cx1 - cst * cy1,
        0.0,
        0.0,
        1.0,
    ]
}

// Param packing mirrors the matching `GpuContext` methods exactly.
#[allow(dead_code)]
fn grain_prm(cfg: &ChainConfig) -> [f32; 16] {
    [
        cfg.grain_sigma,
        f32::from_bits(cfg.grain_seed),
        cfg.grain_speckle_prob,
        cfg.grain_strength,
        cfg.grain_warm[0],
        cfg.grain_warm[1],
        cfg.grain_warm[2],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
}

#[allow(dead_code)]
fn bend_prm(b: &BendKnobs, w: u32, h: u32) -> [f32; 16] {
    [
        b.mode as f32,
        b.curl_px,
        b.curl_shade,
        b.edge_id as f32,
        b.spine_cx,
        b.spine_w,
        b.depth,
        0.0,
        b.rip_fx,
        b.rip_fy,
        b.rip_ph,
        0.0,
        w as f32,
        h as f32,
        0.0,
        0.0,
    ]
}

#[allow(dead_code)]
fn resample_prm(inv: [f32; 9], fill: [f32; 3]) -> [f32; 16] {
    [
        inv[0], inv[1], inv[2], 0.0,
        inv[3], inv[4], inv[5], 0.0,
        inv[6], inv[7], inv[8], 0.0,
        fill[0], fill[1], fill[2], 0.0,
    ]
}

#[allow(dead_code)]
fn blur_prm(sigma: f32, tilt_active: bool, focus_y: f32, focus_h: f32) -> [f32; 16] {
    let radius = (3.0 * sigma).ceil().max(0.0);
    [
        sigma, radius, focus_y, focus_h,
        if tilt_active { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]
}

#[allow(dead_code)]
fn light_prm(k: &LightingKnobs, cw: u32, ch: u32) -> [f32; 16] {
    let wf = cw as f32;
    let hf = ch as f32;
    [
        k.gx, k.gy, k.glare_radius, k.glare_alpha,
        k.sh_dx, k.sh_dy, k.shadow_strength, k.vignette_strength,
        wf / 2.0, hf / 2.0,
        (wf * wf + hf * hf).sqrt().max(1.0),
        ((wf / 2.0).powi(2) + (hf / 2.0).powi(2)).sqrt().max(1.0),
        0.0, 0.0, 0.0, 0.0,
    ]
}

#[allow(dead_code)]
fn ca_prm(cw: u32, ch: u32, ca_px: f32) -> [f32; 16] {
    [
        cw as f32 / 2.0, ch as f32 / 2.0, cw as f32, ch as f32,
        246.0, 243.0, 236.0, ca_px,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]
}

#[allow(dead_code)]
fn noise_prm(sigma: f32, seed: u32) -> [f32; 16] {
    [
        sigma, f32::from_bits(seed), 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]
}

#[allow(dead_code)]
fn motion_prm(theta_deg: f32, radius: u32) -> [f32; 16] {
    let th = theta_deg.to_radians();
    [
        th.cos(), th.sin(), radius as f32, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]
}
#[allow(dead_code)]
impl ResidentChain {
    /// Run the full chain — grain -> bend -> perspective -> rotation ->
    /// blur -> lighting -> chromatic -> noise — with ONE upload, ONE
    /// encoder/submit (one compute pass per stage), and ONE download.
    /// Returns `(pixels, out_w, out_h)`; rotation expands the canvas.
    ///
    /// Buffers are max-dims resident: perspective runs at `(w, h)`,
    /// everything from rotation on runs at `(w2, h2)`. Each pass dispatches
    /// only its active region via its dims uniform. Ordering between passes
    /// in one encoder is sequential (same guarantee the existing
    /// `bend_persp` / `light_ca` fusions rely on), so values are identical
    /// to separate calls.
    pub fn run(&self, src_host: &[f32], w: u32, h: u32, cfg: &ChainConfig) -> (Vec<f32>, u32, u32) {
        assert_eq!(src_host.len(), (w * h * 3) as usize, "chain input size");
        // A skipped rotation leaves the canvas untouched.
        let (w2, h2) = if cfg.run_rot { rotation_dims(cfg.rot_deg, w, h) } else { (w, h) };
        let nmax = ((w * h).max(w2 * h2) * 3) as usize;
        let bytes = (nmax * std::mem::size_of::<f32>()) as u64;
        let up = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chain-up"),
            contents: bytemuck::cast_slice(src_host),
            // COPY_SRC so the all-skipped fast path can download from here.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let mk_resident = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mut ping = mk_resident("chain-ping");
        let mut pong = mk_resident("chain-pong");
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        // Bind groups + uniform buffers must outlive the submit.
        let mut keep: Vec<(wgpu::BindGroup, wgpu::Buffer, wgpu::Buffer)> = Vec::new();
        // True until the first running stage consumes the upload buffer;
        // afterwards the latest output is always in `pong`.
        let mut head = true;
        {
            let mut dispatch = |pipe: &wgpu::ComputePipeline,
                                tag: &str,
                                src: &wgpu::Buffer,
                                dst: &wgpu::Buffer,
                                dims: [u32; 4],
                                prm: [f32; 16]| {
                let (bg, db, pb) = self.bind_stage(pipe, tag, src, dst, dims, prm);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(dims[2].div_ceil(16), dims[3].div_ceil(16), 1);
                keep.push((bg, db, pb));
            };
            // Stages run in pipeline order; a skipped stage leaves the
            // resident buffers untouched (each running stage writes
            // `ping` then swaps, so the latest output is in `pong`).
            // 1. grain (same dims).
            if cfg.run_grain {
                let src = if head { &up } else { &pong };
                dispatch(&self.grain_pipe, "c-grain", src, &ping, [w, h, w, h], grain_prm(cfg));
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
            // 2. bend (same dims).
            if cfg.run_bend {
                let src = if head { &up } else { &pong };
                dispatch(&self.bend_pipe, "c-bend", src, &ping, [w, h, w, h], bend_prm(&cfg.bend, w, h));
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
            // 3. perspective warp (same dims, paper-tone fill).
            if cfg.run_persp {
                let src = if head { &up } else { &pong };
                dispatch(
                    &self.resample_pipe,
                    "c-persp",
                    src,
                    &ping,
                    [w, h, w, h],
                    resample_prm(cfg.persp_inv, [246.0, 243.0, 236.0]),
                );
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
            // 4. rotation (canvas expands, desk-tone fill).
            if cfg.run_rot {
                let rinv = rotation_inv(cfg.rot_deg, w, h, w2, h2);
                let src = if head { &up } else { &pong };
                dispatch(
                    &self.resample_pipe,
                    "c-rot",
                    src,
                    &ping,
                    [w, h, w2, h2],
                    resample_prm(rinv, [25.0, 25.0, 30.0]),
                );
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
            // 5-8. fixed-dims suffix at the rotated size.
            if cfg.run_blur {
                let src = if head { &up } else { &pong };
                dispatch(&self.blur_pipe, "c-blur", src, &ping, [w2, h2, w2, h2], blur_prm(cfg.blur_sigma, cfg.tilt_active, cfg.focus_y, cfg.focus_h));
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
            if cfg.run_light {
                let src = if head { &up } else { &pong };
                dispatch(
                    &self.light_pipe,
                    "c-light",
                    src,
                    &ping,
                    [w2, h2, w2, h2],
                    light_prm(&cfg.light, w2, h2),
                );
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
            if cfg.run_ca {
                let src = if head { &up } else { &pong };
                dispatch(
                    &self.ca_pipe,
                    "c-ca",
                    src,
                    &ping,
                    [w2, h2, w2, h2],
                    ca_prm(w2, h2, cfg.ca_px),
                );
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
            if cfg.run_noise {
                let src = if head { &up } else { &pong };
                dispatch(
                    &self.noise_pipe,
                    "c-noise",
                    src,
                    &ping,
                    [w2, h2, w2, h2],
                    noise_prm(cfg.noise_sigma, cfg.noise_seed),
                );
                std::mem::swap(&mut ping, &mut pong);
                head = false;
            }
        }
        // Single download of the final resident buffer.
        let final_n = (w2 * h2 * 3) as usize;
        let final_bytes = (final_n * std::mem::size_of::<f32>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chain-staging"),
            size: final_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Final output is in `pong` once any stage ran, else the upload.
        let done = if head { &up } else { &pong };
        enc.copy_buffer_to_buffer(done, 0, &staging, 0, final_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll failed");
        let view = slice.get_mapped_range().expect("map failed");
        let out: &[f32] = bytemuck::cast_slice(&view);
        let result = out.to_vec();
        drop(view);
        staging.unmap();
        (result, w2, h2)
    }

    /// Download helper: single readback of `src` (byte-exact f32 path).
    fn download(&self, src: &wgpu::Buffer, n: usize) -> Vec<f32> {
        let bytes = (n * std::mem::size_of::<f32>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chain-stage-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll failed");
        let view = slice.get_mapped_range().expect("map failed");
        let out: &[f32] = bytemuck::cast_slice(&view);
        let result = out.to_vec();
        drop(view);
        staging.unmap();
        result
    }

    /// Fused rotate+downscale affine on the own-device executor: the
    /// chain-side entry matching `GpuContext::affine` (same kernel, same
    /// packing via `rotscale_prm`). The affine agreement test asserts
    /// bit-exactness vs the shared-device entry so the copies cannot drift.
    pub fn affine(
        &self,
        src_host: &[f32],
        w: u32,
        h: u32,
        nw: u32,
        nh: u32,
        rows: [f32; 6],
        meta: [f32; 4],
        fill: [f32; 3],
    ) -> Vec<f32> {
        assert_eq!(src_host.len(), (w * h * 3) as usize, "chain affine input size");
        let up = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("c-aff-up"),
            contents: bytemuck::cast_slice(src_host),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c-aff-dst"),
            size: ((nw * nh * 3) as usize * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut keep = Vec::new();
        {
            let (bg, db, pb) = self.bind_stage(
                &self.affine_pipe,
                "c-affine",
                &up,
                &dst,
                [w, h, nw, nh],
                rotscale_prm(rows, meta, fill),
            );
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.affine_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(nw.div_ceil(16), nh.div_ceil(16), 1);
            keep.push((bg, db, pb));
        }
        self.queue.submit(Some(enc.finish()));
        // Keep binds alive past submit, then read back (second submit is
        // exact over f32 buffers, so agreement still holds bit-exactly).
        drop(keep);
        self.download(&dst, (nw * nh * 3) as usize)
    }

    /// Extended light+CA+motion fusion on the own-device executor: three
    /// dispatches, one encoder/submit, resident buffers — the chain-side
    /// entry matching the `GpuContext::light_ca_motion` stage. Bit-exact vs
    /// the three separate calls (same kernels, same order).
    pub fn light_ca_motion(
        &self,
        src_host: &[f32],
        w: u32,
        h: u32,
        light: &LightingKnobs,
        ca_px: f32,
        theta_deg: f32,
        radius: u32,
    ) -> Vec<f32> {
        assert_eq!(src_host.len(), (w * h * 3) as usize, "chain lcm input size");
        let bytes = ((w * h * 3) as usize * std::mem::size_of::<f32>()) as u64;
        let up = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("c-lcm-up"),
            contents: bytemuck::cast_slice(src_host),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let mid = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c-lcm-mid"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut keep = Vec::new();
        {
            let mut dispatch = |pipe: &wgpu::ComputePipeline,
                                tag: &str,
                                src: &wgpu::Buffer,
                                dst: &wgpu::Buffer,
                                prm: [f32; 16]| {
                let (bg, db, pb) = self.bind_stage(pipe, tag, src, dst, [w, h, w, h], prm);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
                keep.push((bg, db, pb));
            };
            // Final output lands in `mid` (light: up->mid, ca: mid->up,
            // motion: up->mid), mirroring the shared-device stage.
            dispatch(&self.light_pipe, "c-lcm-light", &up, &mid, light_prm(light, w, h));
            dispatch(&self.ca_pipe, "c-lcm-ca", &mid, &up, ca_prm(w, h, ca_px));
            dispatch(&self.motion_pipe, "c-lcm-motion", &up, &mid, motion_prm(theta_deg, radius));
        }
        self.queue.submit(Some(enc.finish()));
        drop(keep);
        self.download(&mid, (w * h * 3) as usize)
    }

    /// Single-pass bend+perspective via the hardware sampler on the
    /// own-device executor: the chain-side entry matching
    /// `GpuContext::bend_persp_sample` (same kernel, same bordered-texture
    /// upload). The sample-path agreement test asserts bit-exactness vs the
    /// shared-device entry so the copies cannot drift.
    pub fn bend_persp_sample(
        &self,
        src_host: &[f32],
        w: u32,
        h: u32,
        bend: &BendKnobs,
        persp_inv: [f32; 9],
    ) -> Vec<f32> {
        assert_eq!(src_host.len(), (w * h * 3) as usize, "chain bps input size");
        let bw = w + 2;
        let bh = h + 2;
        let mut rgba = vec![246u8, 243, 236, 255];
        rgba = rgba.repeat((bw * bh) as usize);
        for y in 0..h {
            for x in 0..w {
                let s = ((y * w + x) * 3) as usize;
                let d = (((y + 1) * bw + (x + 1)) * 4) as usize;
                rgba[d] = (src_host[s].round() as i32).clamp(0, 255) as u8;
                rgba[d + 1] = (src_host[s + 1].round() as i32).clamp(0, 255) as u8;
                rgba[d + 2] = (src_host[s + 2].round() as i32).clamp(0, 255) as u8;
            }
        }
        let bpr = (bw * 4).div_ceil(256) * 256;
        let mut padded = vec![246u8, 243, 236, 255];
        padded = padded.repeat((bpr * bh / 4) as usize);
        let row_bytes = (bw * 4) as usize;
        for y in 0..bh {
            let s = (y * bw * 4) as usize;
            let d = (y * bpr) as usize;
            padded[d..d + row_bytes].copy_from_slice(&rgba[s..s + row_bytes]);
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("c-bps-tex"),
            size: wgpu::Extent3d { width: bw, height: bh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            tex.as_image_copy(),
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(bh),
            },
            wgpu::Extent3d { width: bw, height: bh, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("c-bps-samp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let dims: [u32; 4] = [w, h, w, h];
        let dims_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&dims),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bprm_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&bend_prm(bend, w, h)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let pprm_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&resample_prm(persp_inv, [246.0, 243.0, 236.0])),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let n = (w * h * 3) as usize;
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c-bps-dst"),
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c-bps-bind"),
            layout: &self.bend_persp_sample_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bprm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pprm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: dst.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.bend_persp_sample_pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        self.queue.submit(Some(enc.finish()));
        drop(bind);
        self.download(&dst, n)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{GrainKnobs, GpuContext};

    /// Gradient plus LCG jitter, clamped to [0, 255]: exercises in-range
    /// taps, shade factors, clamps, and the hash-stream noise paths.
    fn seeded_gradient(w: u32, h: u32, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut v = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                let base = [x as f32 * 2.5, y as f32 * 3.0, 128.0];
                for c in 0..3 {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let j = ((s >> 33) as f32 / u32::MAX as f32 - 0.5) * 16.0;
                    v[i + c] = (base[c] + j).clamp(0.0, 255.0);
                }
            }
        }
        v
    }

    fn nonzero_cfg() -> ChainConfig {
        let th = 290.0f32.to_radians();
        ChainConfig {
            grain_sigma: 3.0,
            grain_seed: 0x1234_5678,
            grain_speckle_prob: 0.001,
            grain_strength: 0.6,
            grain_warm: [4.0, 2.0, -1.0],
            bend: BendKnobs {
                mode: 1,
                edge_id: 0,
                curl_px: 6.0,
                curl_shade: 0.2,
                spine_cx: 32.0,
                spine_w: 4.0,
                depth: ((6.0f32 / 96.0) * 2.0).min(0.15),
                rip_fx: 1.5,
                rip_fy: 1.2,
                rip_ph: 0.7,
            },
            persp_inv: [1.03, 0.02, -3.0, -0.015, 0.98, 2.0, 0.00003, -0.00002, 1.0],
            rot_deg: 5.0,
            blur_sigma: 1.2,
            light: LightingKnobs {
                gx: 40.0,
                gy: 30.0,
                glare_radius: 60.0,
                glare_alpha: 0.3,
                sh_dx: th.cos(),
                sh_dy: th.sin(),
                shadow_strength: 0.24,
                vignette_strength: 0.1,
            },
            ca_px: 0.8,
            noise_sigma: 6.0,
            noise_seed: 0x9abc_def0,
            run_grain: true,
            run_bend: true,
            run_persp: true,
            run_rot: true,
            run_blur: true,
            run_light: true,
            run_ca: true,
            run_noise: true,
            tilt_active: false,
            focus_y: 0.0,
            focus_h: 0.0,
        }
    }

    /// Reference rotation frame, written out inline (not via `rotation_inv`)
    /// so the chained path and the reference share no chain code.
    fn ref_rotation_frame(rot_deg: f32, w: u32, h: u32) -> ([f32; 9], u32, u32) {
        let th = rot_deg.to_radians();
        let (sn, cs) = (th.sin().abs(), th.cos().abs());
        let w2 = ((w as f32) * cs + (h as f32) * sn).ceil().max(1.0) as u32;
        let h2 = ((w as f32) * sn + (h as f32) * cs).ceil().max(1.0) as u32;
        let (snt, cst) = (th.sin(), th.cos());
        let (cx0, cy0) = (w as f32 / 2.0, h as f32 / 2.0);
        let (cx1, cy1) = (w2 as f32 / 2.0, h2 as f32 / 2.0);
        (
            [
                cst,
                snt,
                cx0 - cst * cx1 - snt * cy1,
                -snt,
                cst,
                cy0 + snt * cx1 - cst * cy1,
                0.0,
                0.0,
                1.0,
            ],
            w2,
            h2,
        )
    }

    #[test]
    fn chained_is_bit_exact_vs_separate_calls() {
        let chain = match pollster::block_on(ResidentChain::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain bit-exact (no GPU): {e}");
                return;
            }
        };
        let ctx = match pollster::block_on(GpuContext::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain bit-exact (no GPU): {e}");
                return;
            }
        };
        let (w, h) = (96u32, 64u32);
        let cfg = nonzero_cfg();
        let src = seeded_gradient(w, h, 0x85eb_ca6b);
        let (chained, cw, ch) = chain.run(&src, w, h, &cfg);
        // Current separate-call path, same knobs, same order.
        let (rinv, w2, h2) = ref_rotation_frame(cfg.rot_deg, w, h);
        let r1 = ctx.grain(
            &src,
            w,
            h,
            GrainKnobs {
                sigma: cfg.grain_sigma,
                seed: cfg.grain_seed,
                speckle_prob: cfg.grain_speckle_prob,
                strength: cfg.grain_strength,
                warm: cfg.grain_warm,
            },
        );
        let r2 = ctx.bend(&r1, w, h, cfg.bend);
        let r3 = ctx.resample(&r2, w, h, w, h, cfg.persp_inv, [246.0, 243.0, 236.0]);
        let r4 = ctx.resample(&r3, w, h, w2, h2, rinv, [25.0, 25.0, 30.0]);
        let r5 = ctx.blur(&r4, w2, h2, cfg.blur_sigma);
        let r6 = ctx.lighting(&r5, w2, h2, cfg.light);
        let r7 = ctx.chromatic(&r6, w2, h2, cfg.ca_px);
        let seq = ctx.noise(&r7, w2, h2, cfg.noise_sigma, cfg.noise_seed);
        assert_eq!((cw, ch), (w2, h2), "chain dims must match rotation frame");
        assert_eq!(chained.len(), seq.len());
        assert_eq!(chained, seq, "chained path must be bit-exact vs separate calls");
        assert!(chained.iter().all(|&v| (0.0..=255.0).contains(&v)));
        assert_ne!(chained, src, "nonzero chain must change pixels");
    }

    #[test]
    fn chained_run_is_deterministic() {
        let chain = match pollster::block_on(ResidentChain::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain determinism (no GPU): {e}");
                return;
            }
        };
        let (w, h) = (96u32, 64u32);
        let cfg = nonzero_cfg();
        let src = seeded_gradient(w, h, 0x27d4_eb2f);
        let (a, aw, ah) = chain.run(&src, w, h, &cfg);
        let (b, bw, bh) = chain.run(&src, w, h, &cfg);
        assert_eq!((aw, ah), (bw, bh));
        assert_eq!(a, b, "same input must give same bytes");
    }

    #[test]
    fn chained_zero_knobs_is_identity() {
        let chain = match pollster::block_on(ResidentChain::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain zero-identity (no GPU): {e}");
                return;
            }
        };
        let (w, h) = (96u32, 64u32);
        let cfg = ChainConfig {
            grain_sigma: 0.0,
            grain_seed: 1,
            grain_speckle_prob: 0.0,
            grain_strength: 0.0,
            grain_warm: [0.0, 0.0, 0.0],
            // Edge mode with zero curl/shade: sx = fx + 0, shade = 1, exact.
            bend: BendKnobs {
                mode: 2,
                edge_id: 0,
                curl_px: 0.0,
                curl_shade: 0.0,
                spine_cx: 0.0,
                spine_w: 1.0,
                depth: 0.0,
                rip_fx: 0.0,
                rip_fy: 0.0,
                rip_ph: 0.0,
            },
            persp_inv: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            rot_deg: 0.0,
            blur_sigma: 0.0,
            light: LightingKnobs {
                gx: 0.0,
                gy: 0.0,
                glare_radius: 10.0,
                glare_alpha: 0.0,
                sh_dx: 1.0,
                sh_dy: 0.0,
                shadow_strength: 0.0,
                vignette_strength: 0.0,
            },
            ca_px: 0.0,
            noise_sigma: 0.0,
            noise_seed: 1,
            // All passes run but every stage is neutral: the whole chain
            // must still be bit-exact identity.
            run_grain: true,
            run_bend: true,
            run_persp: true,
            run_rot: true,
            run_blur: true,
            run_light: true,
            run_ca: true,
            run_noise: true,
            tilt_active: false,
            focus_y: 0.0,
            focus_h: 0.0,
        };
        let src = seeded_gradient(w, h, 0x1656_67b1);
        let (out, ow, oh) = chain.run(&src, w, h, &cfg);
        assert_eq!((ow, oh), (w, h), "zero rotation keeps dims");
        assert_eq!(out, src, "zero knobs must be bit-exact identity");
    }

    #[test]
    fn chain_affine_matches_shared_executor() {
        // Affine agreement (same kernel, same order, same packing): the
        // resident executor must agree bit-exactly with the shared-device
        // entry, and be deterministic. Fidelity vs the legacy sequential
        // path is tolerance-gated in `gpu.rs`, never bit-exact.
        let chain = match pollster::block_on(ResidentChain::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain affine agreement (no GPU): {e}");
                return;
            }
        };
        let ctx = match pollster::block_on(GpuContext::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain affine agreement (no GPU): {e}");
                return;
            }
        };
        let (w, h) = (96u32, 64u32);
        let src = seeded_gradient(w, h, 0xAFF1_9E5E);
        let (rows, meta, _, _, nw, nh) =
            crate::gpu::rotscale_frame(5.0, w, h, 0.75, 0.75);
        let fill = [25.0, 25.0, 30.0];
        let via_chain = chain.affine(&src, w, h, nw, nh, rows, meta, fill);
        let via_ctx = ctx.affine(&src, w, h, nw, nh, rows, meta, fill);
        assert_eq!(via_chain.len(), via_ctx.len());
        assert_eq!(via_chain, via_ctx, "affine executors must agree bit-exactly");
        let again = chain.affine(&src, w, h, nw, nh, rows, meta, fill);
        assert_eq!(via_chain, again, "chain affine must be deterministic");
    }

    #[test]
    fn chain_light_ca_motion_matches_sequential() {
        // Extended fusion on the resident executor: bit-exact vs the three
        // separate shared-device calls (same kernels, same order), the
        // chain-side half of the triple proof.
        let chain = match pollster::block_on(ResidentChain::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain lcm agreement (no GPU): {e}");
                return;
            }
        };
        let ctx = match pollster::block_on(GpuContext::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain lcm agreement (no GPU): {e}");
                return;
            }
        };
        let (w, h) = (96u32, 64u32);
        let src = seeded_gradient(w, h, 0x1CA9_0F11);
        let th = 290.0f32.to_radians();
        let light = LightingKnobs {
            gx: 40.0,
            gy: 30.0,
            glare_radius: 60.0,
            glare_alpha: 0.3,
            sh_dx: th.cos(),
            sh_dy: th.sin(),
            shadow_strength: 0.24,
            vignette_strength: 0.1,
        };
        let via_chain = chain.light_ca_motion(&src, w, h, &light, 0.8, 37.0, 2);
        let s1 = ctx.lighting(&src, w, h, light);
        let s2 = ctx.chromatic(&s1, w, h, 0.8);
        let seq = ctx.motion(&s2, w, h, 37.0, 2);
        assert_eq!(via_chain.len(), seq.len());
        assert_eq!(via_chain, seq, "chain lcm must be bit-exact vs sequential calls");
        let via_shared = ctx.light_ca_motion(&src, w, h, light, 0.8, 37.0, 2);
        assert_eq!(via_chain, via_shared, "chain and shared lcm stages must agree");
    }

    #[test]
    fn chain_bend_persp_sample_matches_shared_executor() {
        // Sample-path agreement (same kernel, same bordered upload): the
        // resident executor must agree bit-exactly with the shared-device
        // entry. Tolerance vs the manual-tap pair lives in `gpu.rs`.
        let chain = match pollster::block_on(ResidentChain::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain sample agreement (no GPU): {e}");
                return;
            }
        };
        let ctx = match pollster::block_on(GpuContext::try_new()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP chain sample agreement (no GPU): {e}");
                return;
            }
        };
        let (w, h) = (96u32, 64u32);
        let src = seeded_gradient(w, h, 0x8A19_3EED);
        let bend = BendKnobs {
            mode: 1,
            edge_id: 0,
            curl_px: 6.0,
            curl_shade: 0.2,
            spine_cx: 48.0,
            spine_w: 4.0,
            depth: 0.1,
            rip_fx: 1.5,
            rip_fy: 1.2,
            rip_ph: 0.7,
        };
        let inv = [1.03, 0.02, -3.0, -0.015, 0.98, 2.0, 0.00003, -0.00002, 1.0];
        let via_chain = chain.bend_persp_sample(&src, w, h, &bend, inv);
        let via_ctx = ctx.bend_persp_sample(&src, w, h, bend, inv);
        assert_eq!(via_chain.len(), via_ctx.len());
        assert_eq!(via_chain, via_ctx, "sample-path executors must agree bit-exactly");
        let again = chain.bend_persp_sample(&src, w, h, &bend, inv);
        assert_eq!(via_chain, again, "chain sample path must be deterministic");
    }
}
