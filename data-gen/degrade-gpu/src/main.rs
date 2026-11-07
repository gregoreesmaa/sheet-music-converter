//! degrade-gpu: WGPU backend for the photo-degrade hot kernels.
//!
//! Milestone 1: adapter/device init on the high-performance GPU, buffer
//! upload, one trivial compute kernel, download, and CPU cross-check.
//! Milestone 2: generic inverse-map bilinear resample (one kernel serves
//! perspective warp, rotation, radial distortion, chromatic aberration).
//! Later milestones port the per-pixel fields (paper, noise, lighting),
//! each validated against the CPU outputs before the next lands.

use wgpu::util::DeviceExt;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> add : f32;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&src)) {
        dst[i] = src[i] + add;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AddUniform(f32);

fn main() {
    pollster::block_on(run());
}

async fn run() {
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
        .expect("no high-performance GPU adapter found (need discrete GPU, not llvmpipe)");
    let info = adapter.get_info();
    println!("adapter: {} backend={:?} device={:?}", info.name, info.backend, info.device_type);
    assert!(
        matches!(info.device_type, wgpu::DeviceType::DiscreteGpu),
        "expected a discrete GPU, got {:?}",
        info.device_type
    );

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default())
        .await
        .expect("request_device failed");

    // Roundtrip: upload 1024 ascending floats, add 1.0 on GPU, read back.
    const N: usize = 1024;
    let input: Vec<f32> = (0..N as u32).map(|i| i as f32 * 0.5).collect();
    let src = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("src"),
        contents: bytemuck::cast_slice(&input),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dst"),
        size: (N * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let uni = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("add"),
        contents: bytemuck::bytes_of(&AddUniform(1.0)),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("add-one"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("add-one-pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("add-one-bind"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: uni.as_entire_binding() },
        ],
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: (N * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((N as u32).div_ceil(256), 1, 1);
    }
    enc.copy_buffer_to_buffer(&dst, 0, &staging, 0, (N * std::mem::size_of::<f32>()) as u64);
    queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll failed");
    let view = slice.get_mapped_range().expect("map failed");
    let out: &[f32] = bytemuck::cast_slice(&view);
    for (i, &v) in out.iter().enumerate() {
        let want = input[i] + 1.0;
        assert!((v - want).abs() < 1e-6, "mismatch at {i}: {v} != {want}");
    }
    drop(view);
    staging.unmap();
    println!("roundtrip OK: {N} floats up, +1.0 on GPU, back, all match");
}

