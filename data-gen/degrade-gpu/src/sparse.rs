//! GPU ports of the dense halves of photo-degrade's sparse stages.
//!
//! The sparse stages (`degrade_ink`, `degrade_wear`, `degrade_capture`) mix
//! cheap-per-pixel closed-form fields with RNG-drawn sparse damage (dropout
//! clusters, gap strokes, toner flakes, eraser swirls, stains, tape,
//! fingerprints, holes). Only the dense, data-parallel halves live here:
//!
//! * `ink_dense` — fade blotches + toner unevenness + brown aging +
//!   bleed-through ghost (the per-pixel loop of `degrade_ink`; dropout
//!   clusters and broken-stroke gaps stay on CPU).
//! * `wear_dense` — heavy-ink-loss zones + printer banding + clogged-nozzle
//!   streaks + low-toner columns + misregistration echo (the full-frame
//!   passes of `degrade_wear`; flake clusters, eraser abrasion and organic
//!   stains stay on CPU).
//! * `capture_dense` — exposure lift/compress + sensor banding (the
//!   full-frame passes of `degrade_capture`; motion blur already lives in
//!   `gpu.rs`, everything margin-local stays on CPU).
//!
//! No ChaCha draws happen on GPU: knobs are sampled on CPU and passed in, and
//! the luminance snapshot each dense half needs is derived deterministically
//! from the input pixels. Same `(seed, stage, key)` knobs therefore give
//! identical bytes every run (determinism per backend). Cross-backend parity
//! vs an independent CPU transcription is bounded, not bit-exact: the GPU and
//! CPU use different `exp`/`sin` implementations and the GPU compiler may
//! contract multiply-adds. Measured bounds are asserted in the tests below.
//!
//! Pipeline integration pending: this module is exercised by its own tests
//! only, so non-test builds report dead code (allowed below) until the
//! photo-degrade `--gpu` path calls into `SparseContext`.
#![allow(dead_code)]

use wgpu::util::DeviceExt;

use super::gpu::make_pipeline;

const PAPER: [f32; 3] = [244.0, 241.0, 235.0];
const PAPER_LUM: f32 = 241.19;
const TAU: f32 = std::f32::consts::TAU;

/// Knobs for [`SparseContext::ink_dense`], mirroring the dense fields of
/// `degrade_ink::InkParams`. `blotches` entries are
/// `(cx_norm, cy_norm, sigma_norm, amp)`; coordinates are normalized by the
/// image width/height exactly like the CPU stage.
#[derive(Clone, Copy)]
pub struct InkDenseKnobs {
    pub fade_amount: f32,
    pub blotches: [[f32; 4]; 3],
    pub ghost_alpha: f32,
    pub ghost_radius: u32,
    pub toner_amp: f32,
    pub toner_fx: f32,
    pub toner_fy: f32,
    pub toner_phase: f32,
    pub brown_amount: f32,
}

/// Knobs for [`SparseContext::wear_dense`], mirroring the dense passes of
/// `degrade_wear::WearParams`. `heavy_zones` entries are
/// `(cx_norm, cy_norm, sigma_norm, amp)`; `streaks` entries are
/// `(x0_px, lift)` with at most 4 used; `toner_cols` entries are
/// `(cx_px, half_width_px)` with at most 2 used.
#[derive(Clone, Copy)]
pub struct WearDenseKnobs {
    pub heavy_zones: [[f32; 4]; 3],
    pub heavy_lift: f32,
    pub band_period: f32,
    pub band_amp: f32,
    pub band_phase: f32,
    pub strength: f32,
    pub streaks: [[f32; 2]; 4],
    pub streak_count: u32,
    pub toner_cols: [[f32; 2]; 2],
    pub toner_count: u32,
    pub misreg: [i32; 2],
}

/// Knobs for [`SparseContext::capture_dense`], mirroring the full-frame
/// passes of `degrade_capture::CaptureParams`.
#[derive(Clone, Copy)]
pub struct CaptureDenseKnobs {
    pub exposure_lift: f32,
    pub exposure_compress: f32,
    pub banding_amplitude: f32,
    pub banding_period: u32,
}

pub struct SparseContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    ink_pipeline: wgpu::ComputePipeline,
    wear_pipeline: wgpu::ComputePipeline,
    capture_pipeline: wgpu::ComputePipeline,
}

impl SparseContext {
    pub async fn new() -> Self {
        Self::try_new().await.expect("no GPU adapter")
    }

    /// Fallible constructor, mirroring `GpuContext::try_new`.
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
        let ink_pipeline = make_pipeline(&device, "sparse-ink", INK_SHADER);
        let wear_pipeline = make_pipeline(&device, "sparse-wear", WEAR_SHADER);
        let capture_pipeline = make_pipeline(&device, "sparse-capture", CAPTURE_SHADER);
        Ok(Self { device, queue, ink_pipeline, wear_pipeline, capture_pipeline })
    }

    /// One upload / one dispatch / one download. `snap` carries the CPU-side
    /// luminance snapshot for stages that read pre-degradation content
    /// (ink ghost, wear toner/misreg); `None` for snapshot-free stages.
    /// `prm` must hold a multiple of 4 floats (whole `vec4`s).
    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        tag: &str,
        src_host: &[f32],
        snap_host: Option<&[f32]>,
        w: u32,
        h: u32,
        prm: &[f32],
    ) -> Vec<f32> {
        let n = (w * h * 3) as usize;
        assert_eq!(src_host.len(), n, "{tag}: src len must be w*h*3");
        assert!(prm.len() % 4 == 0, "{tag}: prm must be whole vec4s");
        let src = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(src_host),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dims: [u32; 4] = [w, h, w, h];
        let dims_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&dims),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let prm_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(prm),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let snap_buf;
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: dims_buf.as_entire_binding() },
        ];
        if let Some(snap) = snap_host {
            assert_eq!(snap.len(), (w * h) as usize, "{tag}: snap len must be w*h");
            snap_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(snap),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            entries.push(wgpu::BindGroupEntry { binding: 3, resource: snap_buf.as_entire_binding() });
            entries.push(wgpu::BindGroupEntry { binding: 4, resource: prm_buf.as_entire_binding() });
        } else {
            entries.push(wgpu::BindGroupEntry { binding: 3, resource: prm_buf.as_entire_binding() });
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(tag),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&dst, 0, &staging, 0, (n * std::mem::size_of::<f32>()) as u64);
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

    /// Dense half of `degrade_ink`: uneven fade, toner patchiness, brown
    /// aging and the bleed-through ghost. Dropout speckles and broken-stroke
    /// gaps stay on CPU (RNG-drawn sparse writes).
    pub fn ink_dense(&self, src_host: &[f32], w: u32, h: u32, k: InkDenseKnobs) -> Vec<f32> {
        let snap = luminance_snap(src_host);
        let prm = [
            k.fade_amount, k.ghost_alpha, k.ghost_radius as f32, k.toner_amp,
            k.toner_fx, k.toner_fy, k.toner_phase, k.brown_amount,
            k.blotches[0][0], k.blotches[0][1], k.blotches[0][2], k.blotches[0][3],
            k.blotches[1][0], k.blotches[1][1], k.blotches[1][2], k.blotches[1][3],
            k.blotches[2][0], k.blotches[2][1], k.blotches[2][2], k.blotches[2][3],
        ];
        self.dispatch(&self.ink_pipeline, "sparse-ink", src_host, Some(&snap), w, h, &prm)
    }

    /// Dense half of `degrade_wear`: heavy-loss zones, printer banding,
    /// clogged-nozzle streaks, low-toner columns and the misregistration
    /// echo. Flakes, eraser abrasion and stains stay on CPU.
    pub fn wear_dense(&self, src_host: &[f32], w: u32, h: u32, k: WearDenseKnobs) -> Vec<f32> {
        let snap = luminance_snap(src_host);
        let prm = [
            k.heavy_lift, k.band_period, k.band_amp, k.band_phase,
            k.heavy_zones[0][0], k.heavy_zones[0][1], k.heavy_zones[0][2], k.heavy_zones[0][3],
            k.heavy_zones[1][0], k.heavy_zones[1][1], k.heavy_zones[1][2], k.heavy_zones[1][3],
            k.heavy_zones[2][0], k.heavy_zones[2][1], k.heavy_zones[2][2], k.heavy_zones[2][3],
            k.strength, k.misreg[0] as f32, k.misreg[1] as f32, k.streak_count as f32,
            k.streaks[0][0], k.streaks[0][1], k.streaks[1][0], k.streaks[1][1],
            k.streaks[2][0], k.streaks[2][1], k.streaks[3][0], k.streaks[3][1],
            k.toner_cols[0][0], k.toner_cols[0][1], k.toner_cols[1][0], k.toner_cols[1][1],
            k.toner_count as f32, 0.0, 0.0, 0.0,
        ];
        self.dispatch(&self.wear_pipeline, "sparse-wear", src_host, Some(&snap), w, h, &prm)
    }

    /// Dense half of `degrade_capture`: exposure lift/compress plus faint
    /// sensor banding. Motion blur already has a GPU kernel; tape, residue,
    /// holes, fingerprints and sticky notes stay on CPU.
    pub fn capture_dense(&self, src_host: &[f32], w: u32, h: u32, k: CaptureDenseKnobs) -> Vec<f32> {
        let prm = [k.exposure_lift, k.exposure_compress, k.banding_amplitude, k.banding_period as f32];
        self.dispatch(&self.capture_pipeline, "sparse-capture", src_host, None, w, h, &prm)
    }
}

/// Pre-degradation luminance snapshot, bit-identical to the `snap` vectors
/// the CPU stages build (`0.299*R + 0.587*G + 0.114*B` in `f32`).
fn luminance_snap(src: &[f32]) -> Vec<f32> {
    src.chunks_exact(3).map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]).collect()
}

/// Uneven ink fade + toner + brown aging + bleed-through ghost.
///
/// Ports the per-pixel loop of `degrade_ink::apply` (dropout/gap writes
/// excluded). Uniforms: A=(fade_amount, ghost_alpha, ghost_radius,
/// toner_amp), B=(toner_fx, toner_fy, toner_phase, brown_amount),
/// C/D/E=blotches (cx, cy, sigma, amp, normalized coords).
const INK_SHADER: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct InkP { a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32>, e : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<storage, read> snap : array<f32>;
@group(0) @binding(4) var<uniform> prm : InkP;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let w = dims.src_w;
    let h = dims.src_h;
    let wf = f32(w);
    let hf = f32(h);
    let i = (y * w + x) * 3u;
    var px = vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
    let paper = vec3<f32>(244.0, 241.0, 235.0);
    var d = clamp((241.19 - snap[y * w + x]) / 241.19, 0.0, 1.0);
    if (d > 0.02) {
        let nx = f32(x) / wf;
        let ny = f32(y) / hf;
        var field = 0.0;
        {
            let dx = (nx - prm.c.x) / prm.c.z;
            let dy = (ny - prm.c.y) / prm.c.z;
            field += prm.c.w * exp(-0.5 * (dx * dx + dy * dy));
        }
        {
            let dx = (nx - prm.d.x) / prm.d.z;
            let dy = (ny - prm.d.y) / prm.d.z;
            field += prm.d.w * exp(-0.5 * (dx * dx + dy * dy));
        }
        {
            let dx = (nx - prm.e.x) / prm.e.z;
            let dy = (ny - prm.e.y) / prm.e.z;
            field += prm.e.w * exp(-0.5 * (dx * dx + dy * dy));
        }
        let lift = min(prm.a.x * (0.3 + 0.7 * min(field, 1.2)), 0.85);
        let m = 1.0 + prm.a.w
            * sin(6.283185307179586 * prm.b.x * nx + prm.b.z)
            * cos(6.283185307179586 * prm.b.y * ny + 0.7 * prm.b.z);
        let d2 = clamp(d * (1.0 - lift) * m, 0.0, 1.0);
        let k = d2 / d;
        px = paper - (paper - px) * k;
        d = d2;
        let age = prm.b.w * d;
        px.x = clamp(px.x + 26.0 * age, 0.0, 255.0);
        px.y = clamp(px.y + 6.0 * age, 0.0, 255.0);
        px.z = clamp(px.z - 18.0 * age, 0.0, 255.0);
    }
    // Bleed-through: box-blurred vertically-flipped snapshot, visible
    // mainly on paper areas (same (2*gr+1)^2 clamped tap count as CPU).
    let gr = i32(prm.a.z);
    let sy = h - 1u - y;
    var acc = 0.0;
    var n = 0u;
    for (var oy = -gr; oy <= gr; oy++) {
        for (var ox = -gr; ox <= gr; ox++) {
            let sx = clamp(i32(x) + ox, 0, i32(w) - 1);
            let yy = clamp(i32(sy) + oy, 0, i32(h) - 1);
            acc += snap[u32(yy) * w + u32(sx)];
            n += 1u;
        }
    }
    let g = clamp((241.19 - acc / f32(n)) / 241.19, 0.0, 1.0);
    let gd = prm.a.y * 140.0 * g * (1.0 - d);
    if (gd > 0.01) {
        px.x = clamp(px.x - gd, 0.0, 255.0);
        px.y = clamp(px.y - gd, 0.0, 255.0);
        px.z = clamp(px.z - gd, 0.0, 255.0);
    }
    dst[i] = clamp(px.x, 0.0, 255.0);
    dst[i + 1u] = clamp(px.y, 0.0, 255.0);
    dst[i + 2u] = clamp(px.z, 0.0, 255.0);
}
"#;

/// Heavy ink loss + printer banding + streaks + low-toner columns +
/// misregistration echo.
///
/// Ports the full-frame passes of `degrade_wear::apply` (flake clusters,
/// eraser abrasion and stains excluded). Uniforms: A=(heavy_lift,
/// band_period, band_amp, band_phase), B/C/D=zones (cx, cy, sigma, amp,
/// normalized coords), E=(strength, misreg_x, misreg_y, streak_count),
/// F/G=streak (x0, lift) pairs, H=toner (cx, half-width) pairs in pixels,
/// J=(toner_count, 0, 0, 0).
const WEAR_SHADER: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct WearP {
    a : vec4<f32>, b : vec4<f32>, c : vec4<f32>, d : vec4<f32>, e : vec4<f32>,
    f : vec4<f32>, g : vec4<f32>, h : vec4<f32>, j : vec4<f32>,
}

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<storage, read> snap : array<f32>;
@group(0) @binding(4) var<uniform> prm : WearP;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let w = dims.src_w;
    let h = dims.src_h;
    let wf = f32(w);
    let hf = f32(h);
    let i = (y * w + x) * 3u;
    var px = vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
    let paper = vec3<f32>(244.0, 241.0, 235.0);
    let d = clamp((241.19 - snap[y * w + x]) / 241.19, 0.0, 1.0);
    if (d > 0.02) {
        let nx = f32(x) / wf;
        let ny = f32(y) / hf;
        var field = 0.0;
        {
            let dx = (nx - prm.b.x) / prm.b.z;
            let dy = (ny - prm.b.y) / prm.b.z;
            field += prm.b.w * exp(-0.5 * (dx * dx + dy * dy));
        }
        {
            let dx = (nx - prm.c.x) / prm.c.z;
            let dy = (ny - prm.c.y) / prm.c.z;
            field += prm.c.w * exp(-0.5 * (dx * dx + dy * dy));
        }
        {
            let dx = (nx - prm.d.x) / prm.d.z;
            let dy = (ny - prm.d.y) / prm.d.z;
            field += prm.d.w * exp(-0.5 * (dx * dx + dy * dy));
        }
        let lift = min(prm.a.x * min(field, 1.2), 0.97);
        let k = 1.0 - lift;
        px = paper - (paper - px) * k;
    }
    // Printer banding: faint horizontal density waves (whole frame).
    let bm = 1.0 - prm.a.z * (0.5 + 0.5 * sin(6.283185307179586 * f32(y) / prm.a.y + prm.a.w));
    px *= bm;
    // Clogged-nozzle streaks: pale vertical lines (bounded count on CPU,
    // unrolled here; x0 compares are exact for widths well under 2^24).
    let sc = i32(prm.e.w);
    if (sc > 0 && x == u32(prm.f.x)) { px += (vec3<f32>(255.0) - px) * prm.f.y; }
    if (sc > 1 && x == u32(prm.f.z)) { px += (vec3<f32>(255.0) - px) * prm.f.w; }
    if (sc > 2 && x == u32(prm.g.x)) { px += (vec3<f32>(255.0) - px) * prm.g.y; }
    if (sc > 3 && x == u32(prm.g.z)) { px += (vec3<f32>(255.0) - px) * prm.g.w; }
    // Low-toner columns: soft vertical bands of extra-faded ink, gated on
    // the pre-degradation snapshot exactly like the CPU pass.
    let tc = i32(prm.j.x);
    if (d > 0.02 && tc > 0) {
        let fx = f32(x);
        var tm = 1.0;
        if (tc > 0) {
            let t = min(abs((fx - prm.h.x) / prm.h.y), 1.0);
            tm = 1.0 - prm.e.x * 0.5 * (1.0 - t * t);
        }
        // Second band multiplies on top, same order as the CPU loop.
        if (tc > 1) {
            let t = min(abs((fx - prm.h.z) / prm.h.w), 1.0);
            tm *= 1.0 - prm.e.x * 0.5 * (1.0 - t * t);
        }
        px = paper - (paper - px) * tm;
    }
    // Misregistration echo: faint offset copy of dark content.
    if (prm.e.y != 0.0 || prm.e.z != 0.0) {
        let qx = clamp(i32(x) - i32(prm.e.y), 0, i32(w) - 1);
        let qy = clamp(i32(y) - i32(prm.e.z), 0, i32(h) - 1);
        let gl = snap[u32(qy) * w + u32(qx)];
        let gg = clamp((241.19 - gl) / 241.19, 0.0, 1.0);
        if (gg > 0.05) {
            px.x = clamp(px.x - gg * 18.0, 0.0, 255.0);
            px.y = clamp(px.y - gg * 18.0, 0.0, 255.0);
            px.z = clamp(px.z - gg * 18.0, 0.0, 255.0);
        }
    }
    dst[i] = clamp(px.x, 0.0, 255.0);
    dst[i + 1u] = clamp(px.y, 0.0, 255.0);
    dst[i + 2u] = clamp(px.z, 0.0, 255.0);
}
"#;

/// Exposure error + sensor banding.
///
/// Ports the two full-frame passes at the top of `degrade_capture::apply`.
/// Uniforms: A=(exposure_lift, exposure_compress, banding_amplitude,
/// banding_period). The two-stage clamp (after exposure, after banding)
/// mirrors the CPU loop exactly.
const CAPTURE_SHADER: &str = r#"
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
struct CapP { a : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : CapP;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let i = (y * dims.src_w + x) * 3u;
    var px = vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
    px = (px - vec3<f32>(128.0)) * prm.a.y + vec3<f32>(128.0) + vec3<f32>(prm.a.x);
    px.x = clamp(px.x, 0.0, 255.0);
    px.y = clamp(px.y, 0.0, 255.0);
    px.z = clamp(px.z, 0.0, 255.0);
    let off = prm.a.z * sin(6.283185307179586 * f32(y) / prm.a.w);
    px += vec3<f32>(off);
    dst[i] = clamp(px.x, 0.0, 255.0);
    dst[i + 1u] = clamp(px.y, 0.0, 255.0);
    dst[i + 2u] = clamp(px.z, 0.0, 255.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    fn mean_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
    }

    /// Staff-like synthetic page: dark bars on paper tone.
    fn synth(w: u32, h: u32) -> Vec<f32> {
        let mut buf = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let dark = y % 8 == 0 || (x > 10 && x < 20 && y > 5 && y < 20);
                let v = if dark { 20.0 } else { 244.0 };
                let j = ((y * w + x) * 3) as usize;
                buf[j] = v;
                buf[j + 1] = v;
                buf[j + 2] = v;
            }
        }
        buf
    }

    fn ink_knobs() -> InkDenseKnobs {
        InkDenseKnobs {
            fade_amount: 0.4,
            blotches: [[0.2, 0.3, 0.2, 0.8], [0.7, 0.6, 0.25, 0.6], [0.5, 0.2, 0.15, 0.9]],
            ghost_alpha: 0.1,
            ghost_radius: 1,
            toner_amp: 0.2,
            toner_fx: 2.0,
            toner_fy: 1.5,
            toner_phase: 1.0,
            brown_amount: 0.4,
        }
    }

    fn wear_knobs() -> WearDenseKnobs {
        WearDenseKnobs {
            heavy_zones: [[0.25, 0.3, 0.15, 0.8], [0.7, 0.65, 0.2, 0.7], [0.5, 0.5, 0.1, 0.9]],
            heavy_lift: 0.7,
            band_period: 12.0,
            band_amp: 0.05,
            band_phase: 0.5,
            strength: 0.7,
            streaks: [[10.0, 0.2], [40.0, 0.3], [0.0, 0.0], [0.0, 0.0]],
            streak_count: 2,
            toner_cols: [[20.0, 5.0], [45.0, 4.0]],
            toner_count: 1,
            misreg: [1, 0],
        }
    }

    fn capture_knobs() -> CaptureDenseKnobs {
        CaptureDenseKnobs {
            exposure_lift: 5.0,
            exposure_compress: 0.95,
            banding_amplitude: 2.5,
            banding_period: 4,
        }
    }

    /// Independent CPU transcription of the ink dense half (fade + toner +
    /// brown + ghost), mirroring `degrade_ink::apply`'s per-pixel loop.
    fn cpu_ink_dense(src: &[f32], w: u32, h: u32, k: &InkDenseKnobs) -> Vec<f32> {
        let (wsz, hsz) = (w as usize, h as usize);
        let snap: Vec<f32> = luminance_snap(src);
        let (wf, hf) = (w as f32, h as f32);
        let mut out = src.to_vec();
        for (i, px) in out.chunks_exact_mut(3).enumerate() {
            let x = i % wsz;
            let y = i / wsz;
            let mut d = ((PAPER_LUM - snap[i]) / PAPER_LUM).clamp(0.0, 1.0);
            if d > 0.02 {
                let nx = x as f32 / wf;
                let ny = y as f32 / hf;
                let mut field = 0.0f32;
                for b in &k.blotches {
                    let dx = (nx - b[0]) / b[2];
                    let dy = (ny - b[1]) / b[2];
                    field += b[3] * (-0.5 * (dx * dx + dy * dy)).exp();
                }
                let lift = (k.fade_amount * (0.3 + 0.7 * field.min(1.2))).min(0.85);
                let m = 1.0
                    + k.toner_amp
                        * (TAU * k.toner_fx * nx + k.toner_phase).sin()
                        * (TAU * k.toner_fy * ny + 0.7 * k.toner_phase).cos();
                let d2 = (d * (1.0 - lift) * m).clamp(0.0, 1.0);
                let kk = d2 / d;
                for c in 0..3 {
                    px[c] = PAPER[c] - (PAPER[c] - px[c]) * kk;
                }
                d = d2;
                let age = k.brown_amount * d;
                px[0] = (px[0] + 26.0 * age).clamp(0.0, 255.0);
                px[1] = (px[1] + 6.0 * age).clamp(0.0, 255.0);
                px[2] = (px[2] - 18.0 * age).clamp(0.0, 255.0);
            }
            let gr = k.ghost_radius as i32;
            let sy = hsz - 1 - y;
            let mut acc = 0.0f32;
            let mut n = 0u32;
            for oy in -gr..=gr {
                for ox in -gr..=gr {
                    let sx = (x as i32 + ox).clamp(0, wsz as i32 - 1) as usize;
                    let yy = (sy as i32 + oy).clamp(0, hsz as i32 - 1) as usize;
                    acc += snap[yy * wsz + sx];
                    n += 1;
                }
            }
            let g = ((PAPER_LUM - acc / n as f32) / PAPER_LUM).clamp(0.0, 1.0);
            let gd = k.ghost_alpha * 140.0 * g * (1.0 - d);
            if gd > 0.01 {
                for c in 0..3 {
                    px[c] = (px[c] - gd).clamp(0.0, 255.0);
                }
            }
        }
        out
    }

    /// Independent CPU transcription of the wear dense half, mirroring the
    /// full-frame passes of `degrade_wear::apply`.
    fn cpu_wear_dense(src: &[f32], w: u32, h: u32, k: &WearDenseKnobs) -> Vec<f32> {
        let (wsz, hsz) = (w as usize, h as usize);
        let snap: Vec<f32> = luminance_snap(src);
        let (wf, hf) = (w as f32, h as f32);
        let mut out = src.to_vec();
        for (i, px) in out.chunks_exact_mut(3).enumerate() {
            let d = ((PAPER_LUM - snap[i]) / PAPER_LUM).clamp(0.0, 1.0);
            if d > 0.02 {
                let nx = (i % wsz) as f32 / wf;
                let ny = (i / wsz) as f32 / hf;
                let mut field = 0.0f32;
                for z in &k.heavy_zones {
                    let dx = (nx - z[0]) / z[2];
                    let dy = (ny - z[1]) / z[2];
                    field += z[3] * (-0.5 * (dx * dx + dy * dy)).exp();
                }
                let lift = (k.heavy_lift * field.min(1.2)).min(0.97);
                let kk = (1.0 - lift).clamp(0.0, 1.0);
                for c in 0..3 {
                    px[c] = PAPER[c] - (PAPER[c] - px[c]) * kk;
                }
            }
        }
        for y in 0..hsz {
            let m = 1.0 - k.band_amp * (0.5 + 0.5 * (TAU * y as f32 / k.band_period + k.band_phase).sin());
            for x in 0..wsz {
                let j = (y * wsz + x) * 3;
                out[j] *= m;
                out[j + 1] *= m;
                out[j + 2] *= m;
            }
        }
        for s in 0..k.streak_count as usize {
            let x0 = k.streaks[s][0] as usize;
            let a = k.streaks[s][1];
            for y in 0..hsz {
                let j = (y * wsz + x0) * 3;
                for c in 0..3 {
                    out[j + c] += (255.0 - out[j + c]) * a;
                }
            }
        }
        for t in 0..k.toner_count as usize {
            let (cx, hw) = (k.toner_cols[t][0], k.toner_cols[t][1]);
            for y in 0..hsz {
                for x in 0..wsz {
                    let tt = ((x as f32 - cx) / hw).abs().min(1.0);
                    let m = 1.0 - k.strength * 0.5 * (1.0 - tt * tt);
                    let j = (y * wsz + x) * 3;
                    let d = ((PAPER_LUM - snap[j / 3]) / PAPER_LUM).clamp(0.0, 1.0);
                    if d > 0.02 {
                        for c in 0..3 {
                            out[j + c] = PAPER[c] - (PAPER[c] - out[j + c]) * m;
                        }
                    }
                }
            }
        }
        if k.misreg != [0, 0] {
            let src_snap = snap.clone();
            for y in 0..hsz {
                for x in 0..wsz {
                    let sx = (x as i32 - k.misreg[0]).clamp(0, wsz as i32 - 1) as usize;
                    let sy = (y as i32 - k.misreg[1]).clamp(0, hsz as i32 - 1) as usize;
                    let g = ((PAPER_LUM - src_snap[sy * wsz + sx]) / PAPER_LUM).clamp(0.0, 1.0);
                    if g > 0.05 {
                        let j = (y * wsz + x) * 3;
                        for c in 0..3 {
                            out[j + c] = (out[j + c] - g * 18.0).clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
        out
    }

    /// Independent CPU transcription of the capture dense half, mirroring the
    /// exposure + banding passes of `degrade_capture::apply`.
    fn cpu_capture_dense(src: &[f32], w: u32, h: u32, k: &CaptureDenseKnobs) -> Vec<f32> {
        let mut out = src.to_vec();
        for v in out.iter_mut() {
            *v = ((*v - 128.0) * k.exposure_compress + 128.0 + k.exposure_lift).clamp(0.0, 255.0);
        }
        for y in 0..h {
            let off = k.banding_amplitude * (2.0 * std::f32::consts::PI * y as f32 / k.banding_period as f32).sin();
            for x in 0..w {
                let i = (y * w + x) as usize * 3;
                for c in 0..3 {
                    out[i + c] = (out[i + c] + off).clamp(0.0, 255.0);
                }
            }
        }
        out
    }

    #[test]
    fn ink_dense_matches_cpu() {
        let ctx = pollster::block_on(SparseContext::new());
        let (w, h) = (64u32, 48u32);
        let src = synth(w, h);
        let k = ink_knobs();
        let a = ctx.ink_dense(&src, w, h, k);
        let b = ctx.ink_dense(&src, w, h, k);
        assert_eq!(a, b, "same knobs must give identical bytes");
        assert_eq!(a.len(), src.len(), "dims must agree");
        assert!(a.iter().all(|&v| (0.0..=255.0).contains(&v)), "range must hold");
        assert!(max_abs(&a, &src) > 0.5, "knobs must visibly change the image");
        let cpu = cpu_ink_dense(&src, w, h, &k);
        let d = max_abs(&a, &cpu);
        let m = mean_abs(&a, &cpu);
        println!("ink_dense: max_abs={d:.3e} mean_abs={m:.3e}");
        // exp/sin/fma differences between CPU libm and the GPU; same order
        // of bound as the paper-field port (5e-2 max).
        assert!(d < 5e-2, "ink drift {d}");
        assert!(m < 1e-3, "ink mean drift {m}");
    }

    #[test]
    fn ink_dense_zero_knobs_near_identity() {
        let ctx = pollster::block_on(SparseContext::new());
        let (w, h) = (64u32, 48u32);
        let src = synth(w, h);
        let zero = InkDenseKnobs {
            fade_amount: 0.0,
            blotches: [[0.0; 4]; 3],
            ghost_alpha: 0.0,
            ghost_radius: 1,
            toner_amp: 0.0,
            toner_fx: 1.0,
            toner_fy: 1.0,
            toner_phase: 0.0,
            brown_amount: 0.0,
        };
        let gpu = ctx.ink_dense(&src, w, h, zero);
        // Not bit-exact by design: PAPER-(PAPER-px)*1.0 round-trips through
        // two float subtractions; bound is a few ulps on 0..255 values.
        assert!(max_abs(&gpu, &src) < 1e-3, "zero knobs must be near-identity");
    }

    #[test]
    fn wear_dense_matches_cpu() {
        let ctx = pollster::block_on(SparseContext::new());
        let (w, h) = (64u32, 48u32);
        let src = synth(w, h);
        let k = wear_knobs();
        let a = ctx.wear_dense(&src, w, h, k);
        let b = ctx.wear_dense(&src, w, h, k);
        assert_eq!(a, b, "same knobs must give identical bytes");
        assert_eq!(a.len(), src.len(), "dims must agree");
        assert!(a.iter().all(|&v| (0.0..=255.0).contains(&v)), "range must hold");
        assert!(max_abs(&a, &src) > 0.5, "knobs must visibly change the image");
        let cpu = cpu_wear_dense(&src, w, h, &k);
        let d = max_abs(&a, &cpu);
        let m = mean_abs(&a, &cpu);
        println!("wear_dense: max_abs={d:.3e} mean_abs={m:.3e}");
        assert!(d < 5e-2, "wear drift {d}");
        assert!(m < 1e-3, "wear mean drift {m}");
    }

    #[test]
    fn wear_dense_zero_knobs_near_identity() {
        let ctx = pollster::block_on(SparseContext::new());
        let (w, h) = (64u32, 48u32);
        let src = synth(w, h);
        let zero = WearDenseKnobs {
            heavy_zones: [[0.0; 4]; 3],
            heavy_lift: 0.0,
            band_period: 12.0,
            band_amp: 0.0,
            band_phase: 0.0,
            strength: 0.0,
            streaks: [[0.0; 2]; 4],
            streak_count: 0,
            toner_cols: [[0.0; 2]; 2],
            toner_count: 0,
            misreg: [0, 0],
        };
        let gpu = ctx.wear_dense(&src, w, h, zero);
        assert!(max_abs(&gpu, &src) < 1e-3, "zero knobs must be near-identity");
    }

    #[test]
    fn capture_dense_matches_cpu() {
        let ctx = pollster::block_on(SparseContext::new());
        let (w, h) = (64u32, 48u32);
        let mut src = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                src[i] = x as f32 * 3.0;
                src[i + 1] = y as f32 * 4.0;
                src[i + 2] = 128.0;
            }
        }
        let k = capture_knobs();
        let a = ctx.capture_dense(&src, w, h, k);
        let b = ctx.capture_dense(&src, w, h, k);
        assert_eq!(a, b, "same knobs must give identical bytes");
        assert_eq!(a.len(), src.len(), "dims must agree");
        assert!(a.iter().all(|&v| (0.0..=255.0).contains(&v)), "range must hold");
        let cpu = cpu_capture_dense(&src, w, h, &k);
        let d = max_abs(&a, &cpu);
        let m = mean_abs(&a, &cpu);
        println!("capture_dense: max_abs={d:.3e} mean_abs={m:.3e}");
        // Only transcendental is one sin per row; bound is ulp-scale.
        assert!(d < 1e-3, "capture drift {d}");
        assert!(m < 1e-4, "capture mean drift {m}");
    }

    #[test]
    fn sparse_ghost_radius_two_matches_cpu() {
        // Ghost blur with radius 2 exercises the wider box path.
        let ctx = pollster::block_on(SparseContext::new());
        let (w, h) = (48u32, 32u32);
        let src = synth(w, h);
        let mut k = ink_knobs();
        k.ghost_radius = 2;
        k.ghost_alpha = 0.14;
        let gpu = ctx.ink_dense(&src, w, h, k);
        let cpu = cpu_ink_dense(&src, w, h, &k);
        let d = max_abs(&gpu, &cpu);
        assert!(d < 5e-2, "ghost-r2 drift {d}");
    }
}

