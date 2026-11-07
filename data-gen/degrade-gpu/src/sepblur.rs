//! Separable two-pass (horizontal + vertical) Gaussian defocus blur.
//!
//! Mathematically identical to the single-pass 2D kernel behind
//! [`crate::gpu::GpuContext::blur`]: the 2D weight
//! `exp(-(kx*kx + ky*ky) / s2)` factorizes into the outer product of the
//! 1D weights `exp(-kx*kx / s2)` and `exp(-ky*ky / s2)`, and the 2D
//! normalizer equals the squared 1D normalizer, so the horizontal pass
//! followed by the vertical pass computes the same sum up to float
//! rounding (one `exp` of a sum vs a product of two `exp`s, plus a
//! different summation order). Clamped edges match too: the horizontal
//! pass clamps `x` (its `y` taps are always in range) and the vertical
//! pass clamps `y`, which composes to the 2D kernel's clamp-both tap.
//!
//! Cost per pixel drops from `(2r+1)^2` taps to `2*(2r+1)` taps at the
//! price of one extra host round-trip (each pass uploads/computes/
//! downloads via [`crate::gpu::run_pointwise`]).
//!
//! Pipeline integration pending: measured SLOWER end-to-end than the
//! single-pass kernel (6.1 s vs 4.3 s on the 10-page bench) because of the
//! second device plus the extra round-trip, so the `--gpu` path is back on
//! `blur()` and this module is test-only for now (allowed below). Revisit
//! once the resident-chain integration shares one device/submit.
#![allow(dead_code)]
//!
//! This module owns its own cached WGPU device/pipelines (built with the
//! public [`crate::gpu::make_pipeline`] helper) because `GpuContext`'s
//! fields are private to [`crate::gpu`], which this file must treat as
//! read-only. The entry point is still an `impl GpuContext` block so
//! callers keep the `ctx.blur_*` shape.

use crate::gpu::{GpuContext, make_pipeline, run_pointwise};
use std::sync::OnceLock;

/// Horizontal 1D Gaussian pass. Uniforms mirror `blur()`: A=(sigma, radius, 0, 0).
const H_SHADER: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Blr { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Blr;

fn tapH(ix : i32, y : u32) -> vec3<f32> {
    let cx = clamp(ix, 0, i32(dims.src_w) - 1);
    let i = (y * dims.src_w + u32(cx)) * 3u;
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
    for (var kx = -r; kx <= r; kx++) {
        let wgt = exp(-f32(kx * kx) / s2);
        acc += tapH(i32(x) + kx, y) * wgt;
        norm += wgt;
    }
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = acc.x / norm;
    dst[i + 1u] = acc.y / norm;
    dst[i + 2u] = acc.z / norm;
}
"#;

/// Vertical 1D Gaussian pass. Same uniforms as the horizontal pass.
const V_SHADER: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct Blr { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Blr;

fn tapV(x : u32, iy : i32) -> vec3<f32> {
    let cy = clamp(iy, 0, i32(dims.src_h) - 1);
    let i = (u32(cy) * dims.src_w + x) * 3u;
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
        let wgt = exp(-f32(ky * ky) / s2);
        acc += tapV(x, i32(y) + ky) * wgt;
        norm += wgt;
    }
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = acc.x / norm;
    dst[i + 1u] = acc.y / norm;
    dst[i + 2u] = acc.z / norm;
}
"#;

struct SepPipes {
    device: wgpu::Device,
    queue: wgpu::Queue,
    h_pipe: wgpu::ComputePipeline,
    v_pipe: wgpu::ComputePipeline,
}

/// Lazily created, shared by all threads (`Device`/`Queue`/pipelines are
/// `Send + Sync`). Separate from `GpuContext`'s device (see module docs).
fn pipes() -> &'static SepPipes {
    static SEP: OnceLock<SepPipes> = OnceLock::new();
    SEP.get_or_init(|| {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::all();
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            },
        ))
        .expect("sepblur: no GPU adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("sepblur: request_device failed");
        let h_pipe = make_pipeline(&device, "sepblur-h", H_SHADER);
        let v_pipe = make_pipeline(&device, "sepblur-v", V_SHADER);
        SepPipes { device, queue, h_pipe, v_pipe }
    })
}

impl GpuContext {
    /// Separable Gaussian defocus blur (clamped edges), two 1D passes.
    /// Same contract as [`GpuContext::blur`]: radius `ceil(3*sigma)`,
    /// radius 0 is identity. Expected to agree with `blur()` up to float
    /// noise (see the parity test below), not bit-exactly.
    pub fn blur_sep(&self, src_host: &[f32], w: u32, h: u32, sigma: f32) -> Vec<f32> {
        // Same radius derivation as `GpuContext::blur`.
        let radius = (3.0 * sigma).ceil().max(0.0);
        if radius as i32 <= 0 {
            return src_host.to_vec();
        }
        let p = pipes();
        // Same 16-float uniform block shape as `blur()`: A=(sigma, radius, 0, 0).
        let prm = [
            sigma, radius, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        let mid = run_pointwise(&p.device, &p.queue, &p.h_pipe, "sepblur-h", src_host, w, h, prm);
        run_pointwise(&p.device, &p.queue, &p.v_pipe, "sepblur-v", &mid, w, h, prm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> Vec<f32> {
        let mut v = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                v[i] = x as f32 * 3.0;
                v[i + 1] = y as f32 * 5.0;
                v[i + 2] = 128.0;
            }
        }
        v
    }

    /// Deterministic seeded texture (LCG): exercises non-smooth content the
    /// gradient never hits (cliffs, single-pixel spikes, flat runs).
    fn seeded_tex(w: u32, h: u32, seed: u64) -> Vec<f32> {
        let mut s = seed.max(1);
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (u32::MAX as f32) * 255.0
        };
        (0..w * h * 3).map(|_| next()).collect()
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    fn max_abs_u8(a: &[f32], b: &[f32]) -> u8 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let qa = x.clamp(0.0, 255.0).round() as u8;
                let qb = y.clamp(0.0, 255.0).round() as u8;
                qa.abs_diff(qb)
            })
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn sepblur_matches_current_gpu_blur() {
        let ctx = pollster::block_on(GpuContext::new());
        let (w, h) = (48u32, 32u32);
        // Seeded inputs: smooth gradient plus two pseudo-random textures.
        let inputs = [
            ("gradient", gradient(w, h)),
            ("seeded-7", seeded_tex(w, h, 7)),
            ("seeded-4242", seeded_tex(w, h, 4242)),
        ];
        for sigma in [0.0, 0.8, 1.5, 2.5] {
            for (name, src) in &inputs {
                let two_pass = ctx.blur_sep(src, w, h, sigma);
                let single = ctx.blur(src, w, h, sigma);
                let d = max_abs(&two_pass, &single);
                let du8 = max_abs_u8(&two_pass, &single);
                println!(
                    "sepblur parity input={name} sigma={sigma}: max_abs_diff={d:.3e} u8_max_diff={du8}"
                );
                // Float noise only (1-ulp `exp` products, summation order);
                // far below half an output LSB.
                assert!(d < 0.05, "input={name} sigma={sigma}: f32 drift {d}");
                // Wiring gate: separable must round to the same bytes (±1).
                assert!(du8 <= 1, "input={name} sigma={sigma}: u8 drift {du8}");
            }
        }
        // Radius 0 is identity, exactly like `blur()`.
        let src = gradient(w, h);
        assert_eq!(ctx.blur_sep(&src, w, h, 0.0), src, "radius 0 must be identity");
        // Deterministic across calls.
        let a = ctx.blur_sep(&src, w, h, 1.5);
        let b = ctx.blur_sep(&src, w, h, 1.5);
        assert_eq!(a, b, "sepblur must be deterministic");
        // Flat field is preserved (kernel is normalized).
        let flat = vec![200.0f32; (w * h * 3) as usize];
        let g = ctx.blur_sep(&flat, w, h, 1.5);
        assert!(
            g.iter().all(|&v| (v - 200.0).abs() < 1e-3),
            "flat field must survive"
        );
    }

    #[test]
    #[ignore]
    fn bench_sep_vs_single_800() {
        // Direct wall-clock probe: single-pass `blur` vs separable
        // `blur_sep` on the bench-harness page size. Run explicitly:
        // cargo test --release --manifest-path data-gen/degrade-gpu/Cargo.toml
        //   sepblur -- --ignored --nocapture --test-threads=1
        let ctx = pollster::block_on(GpuContext::new());
        let (w, h) = (800u32, 1100u32);
        let src = seeded_tex(w, h, 7);
        // Warmup (pipeline + allocator hot on both paths).
        let _ = ctx.blur(&src, w, h, 0.8);
        let _ = ctx.blur_sep(&src, w, h, 0.8);
        for sigma in [0.8, 1.5] {
            let t0 = std::time::Instant::now();
            let single = ctx.blur(&src, w, h, sigma);
            let t_single = t0.elapsed();
            let t0 = std::time::Instant::now();
            let sep = ctx.blur_sep(&src, w, h, sigma);
            let t_sep = t0.elapsed();
            let d = max_abs(&single, &sep);
            println!(
                "sigma={sigma}: single={t_single:?} sep={t_sep:?} max_abs_diff={d:.3e}"
            );
        }
    }
}
