//! Gauge's drawing on the GPU.
//!
//! A [`Frame`] records one frame's work: footage goes up in the planes it decoded to, every
//! working [`Picture`] is premultiplied linear-light RGBA f32 in a texture, as `gauge_draw::Image`
//! is on the CPU, and only the finished bytes come back. Going up and back once a frame is what
//! makes this worth doing: moving a 4K float picture across for each effect costs as much as
//! running the effect on the CPU.
//!
//! `gauge_draw` stays the reference. Every kernel here does its arithmetic, and the compositor falls
//! back to it for a frame holding anything these kernels cannot draw. [`shared`] is `None` without
//! a real GPU, with `GAUGE_GPU=0` in the environment, or after the device fails, and the CPU then
//! draws everything. A driver on the CPU, such as Mesa's llvmpipe, counts only with
//! `GAUGE_GPU=software`, for checking kernels on a machine with no GPU; it is slower than the reference.
//! An accelerator that only computes, an AMD Instinct, has no graphics queue for wgpu to reach it by:
//! where wgpu reaches no GPU that works, the machine's OpenCL GPU draws instead, with the same
//! kernels (gauge-gpu-cl). `GAUGE_GPU=opencl` asks for it whatever wgpu reaches.

use gauge_color::{HdrOutput, InputTransform};
use gauge_draw::{Affine, Blend, Image, Landing, Rect};
use gauge_raster::EwaFootprint;
use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;

mod cascade;
pub mod depth;
mod flow;
pub mod fluid;
pub mod focus;
pub mod kept;
pub mod motion;
pub mod mpm;
pub mod optical;
pub mod pass;
pub mod pyramid;
mod slab_cache;
pub mod vbd;
pub mod volume;

pub use cascade::{CascadeLight, CascadeVolume};
pub use fluid::{
    brick_pool_advect_scalar_cpu, brick_pool_jacobi_diffuse_cpu, covector_advect_mac_cpu,
    init_identity_flow_map, init_wave_packet_sgs_state, sparse_advect_scalar_cpu,
    wave_packet_sgs_step_cpu, CovectorAdvectParams, GpuFluidSession, MacVelocityOwned,
    MacVelocitySlice, SparseBrickGrid, SparseBrickPool, WavePacketSgsDeltaStats,
    WavePacketSgsGpuParams, SPARSE_BRICK_DIM,
};
pub use gauge_draw::{ColorEncoding, FrameBuffer};
pub use mpm::{
    morton_3d, sort_mpm_particles_morton, step_mpm_batch_cpu, GpuMpmSession, GpuSolidReaction,
    GpuSolidSdf, MpmBatchParams, MpmBatchState, MpmGpuMaterial,
};
pub use slab_cache::{workgroup_grid_64, CachedDeviceSlab, CheckedSubmission, DeviceSlabCache};
pub use vbd::{
    step_surface_avbd_cpu, step_surface_vbd_cpu, AvbdParams, VbdMeshState, VbdStepParams,
};
pub use wgpu;

/// What is kept from frame to frame in textures. At 4K a title's picture is 133 MB, and what it takes to
/// make again is 36 ms a frame; its distance field 33 MB and 41 ms. This is three of them at 4K and a
/// dozen at 1080p, and each comes out of what the pool would have held for going up.
const KEPT_BYTES: usize = 512 << 20;

/// The format of every working picture.
pub const WORKING_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// How long to wait for a frame before giving it to the CPU.
const FRAME_TIMEOUT: Duration = Duration::from_secs(8);

/// Textures kept for reuse between frames. A frame allocates several full-size float pictures, and
/// allocating one costs more than compositing into it.
const POOL_BYTES: usize = 1536 << 20;

/// A size no frame has asked for in this long goes from the pool: playback changes the size it draws
/// at, and every size it has been through otherwise stayed up to the budget, 1.9 GB on an 8 GB machine.
const POOL_SIZE_STALE: Duration = Duration::from_secs(2);

type TextureKey = (u32, u32, wgpu::TextureFormat, wgpu::TextureUsages);

#[derive(Default)]
struct Pool {
    free: HashMap<TextureKey, Vec<wgpu::Texture>>,
    /// When a frame last asked for each size.
    asked: HashMap<TextureKey, Instant>,
    staging: HashMap<u64, Vec<wgpu::Buffer>>,
    /// Those of clips in depth, by size.
    buffers: HashMap<u64, Vec<wgpu::Buffer>>,
    bytes: usize,
}

fn texture_bytes(key: TextureKey) -> usize {
    let per_pixel = match key.2 {
        wgpu::TextureFormat::Rgba32Float => 16,
        wgpu::TextureFormat::R32Float | wgpu::TextureFormat::Rgba8Unorm => 4,
        _ => 8,
    };
    key.0 as usize * key.1 as usize * per_pixel
}

/// The device and the kernels on it.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    decode: wgpu::ComputePipeline,
    fill: wgpu::ComputePipeline,
    halve: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    composite_ewa: wgpu::ComputePipeline,
    input_layout: wgpu::BindGroupLayout,
    input: wgpu::ComputePipeline,
    planes_light_layout: wgpu::BindGroupLayout,
    planes_light: wgpu::ComputePipeline,
    planes_codes_layout: wgpu::BindGroupLayout,
    planes_codes: wgpu::ComputePipeline,
    by_weight: wgpu::ComputePipeline,
    plus: wgpu::ComputePipeline,
    between: wgpu::ComputePipeline,
    smear: wgpu::ComputePipeline,
    finish_layout: wgpu::BindGroupLayout,
    finish: wgpu::ComputePipeline,
    finish16_layout: wgpu::BindGroupLayout,
    finish16: wgpu::ComputePipeline,
    finish_signal: wgpu::ComputePipeline,
    finish_grey16_layout: wgpu::BindGroupLayout,
    finish_grey16: wgpu::ComputePipeline,
    finish_yuv420: wgpu::ComputePipeline,
    finish_p010: wgpu::ComputePipeline,
    output_layout: wgpu::BindGroupLayout,
    output: wgpu::ComputePipeline,
    dummy: wgpu::TextureView,
    pool: Mutex<Pool>,
    /// Held while kernels build: a device's error scopes nest, so two at once would cross.
    building: Mutex<()>,
    failed: Arc<AtomicBool>,
    depth: OnceLock<Option<depth::Kernels>>,
    flow: OnceLock<Option<flow::Kernels>>,
    focus: OnceLock<Option<focus::Kernels>>,
    motion: OnceLock<Option<motion::Kernels>>,
    pass: OnceLock<Option<pass::Kernels>>,
    pyramid: OnceLock<Option<pyramid::Kernels>>,
    volume: OnceLock<Option<volume::Kernels>>,
    fluid: OnceLock<Option<fluid::Kernels>>,
    fluid_sessions: Mutex<std::collections::VecDeque<fluid::CachedFluidSession>>,
    mpm: OnceLock<Option<mpm::Kernels>>,
    vbd: OnceLock<Option<vbd::Kernels>>,
    cascade: OnceLock<Option<cascade::Kernels>>,
    slab_cache: Mutex<slab_cache::DeviceSlabCache>,
    mask: OnceLock<Option<(wgpu::BindGroupLayout, wgpu::ComputePipeline)>>,
    /// Unified pipeline cache for 5-vec4 point compute shaders (`KernelDomain::Surface` and `KernelDomain::Geometry`).
    point_kernels: Mutex<HashMap<(u64, u64), PointKernelPipe>>,
    kept: Mutex<kept::Store<Kept>>,
}

type PointKernelPipe = Arc<(wgpu::BindGroupLayout, wgpu::ComputePipeline)>;

/// Descriptor for a cached 5-`vec4<f32>` point-domain WGSL compute shader (`KernelDomain::Surface`
/// or `KernelDomain::Geometry`) dispatched via [`Gpu::dispatch_cached_point_kernel`].
#[derive(Clone, Copy, Debug)]
pub struct PointKernelSpec<'a> {
    pub fingerprint: (u64, u64),
    pub wgsl: &'a str,
    pub entry_point: &'a str,
    pub workgroup_size: u32,
}

/// How a GPU analytic SDF mask combines with prior masks (`gauge_model::MaskMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MaskCombine {
    Add = 0,
    Subtract = 1,
    Intersect = 2,
    Lighten = 3,
    Darken = 4,
    Difference = 5,
}

/// Geometry of one GPU mask in picture pixel coordinates.
#[derive(Clone, Debug)]
pub enum MaskGeom {
    /// Axis-aligned rectangle `[left, top, right, bottom]` in pixel coordinates.
    Rect([f32; 4]),
    /// Axis-aligned ellipse `[cx, cy, rx, ry]` in pixel coordinates.
    Ellipse([f32; 4]),
    /// Closed polygon vertices and optional per-corner variable feather (`soft`, empty if uniform).
    Polygon {
        points: Vec<[f32; 2]>,
        soft: Vec<f32>,
    },
}

/// One cutting mask evaluated analytically on the GPU via [`Frame::mask`].
#[derive(Clone, Debug)]
pub struct MaskSpec {
    pub geom: MaskGeom,
    pub feather: f32,
    pub expansion: f32,
    pub opacity: f32,
    pub inverted: bool,
    pub mode: MaskCombine,
}

/// What a frame keeps for the next: a picture, or a distance field.
#[derive(Clone)]
enum Kept {
    Picture(Picture),
    Distance(depth::Distance),
}

/// A frame as it decoded, in planes of Y'CbCr, for the GPU to make into RGB rather than have it made
/// and uploaded at twice or more the bytes.
#[derive(Clone, Copy, Debug)]
pub struct Yuv<'a> {
    pub planes: [&'a [u8]; 3],
    /// The bytes a row of each plane takes.
    pub strides: [u32; 3],
    pub size: (u32, u32),
    /// How far down in size chroma is across and down, as a power of 2.
    pub chroma_shift: (u32, u32),
    /// Bits a sample: 8 in a byte, and more in 2 bytes, little-endian.
    pub bits: u32,
    pub matrix: gauge_color::Matrix,
    pub full_range: bool,
    /// Chroma filtered going down, rather than repeated.
    pub chroma_smooth: bool,
}

impl Yuv<'_> {
    /// What takes its code values to R'G'B' from 0 to 1: where luma and chroma start and what spans
    /// them, then how much of Cr goes to red, Cb and Cr from green, and Cb to blue.
    fn rgb_numbers(&self) -> [f32; 8] {
        let (kr, kb) = self.matrix.kr_kb();
        let kg = 1.0 - kr - kb;
        let step = 2f32.powi(self.bits as i32 - 8);
        let top = 2f32.powi(self.bits as i32) - 1.0;
        let (luma_from, luma_span, chroma_span) = if self.full_range {
            (0.0, top, top)
        } else {
            (16.0 * step, 219.0 * step, 224.0 * step)
        };
        [
            luma_from,
            luma_span,
            128.0 * step,
            chroma_span,
            2.0 * (1.0 - kr),
            2.0 * (1.0 - kb) * kb / kg,
            2.0 * (1.0 - kr) * kr / kg,
            2.0 * (1.0 - kb),
        ]
    }

    /// The same as whole numbers, as libswscale goes to 8-bit RGBA, so that a frame comes out to the
    /// same bytes whichever made it: the luma offset and scale, then what of Cr goes to red, of Cb and
    /// of Cr to green, and of Cb to blue. Its `ff_yuv2rgb_coeffs` and `ff_yuv2rgb_c_init_tables`.
    fn whole_numbers(&self) -> [i32; 6] {
        let [crv, cbu, cgu, cgv]: [i64; 4] = match self.matrix {
            gauge_color::Matrix::Bt709 => [117_489, 138_438, 13_975, 34_925],
            gauge_color::Matrix::Bt601 => [104_597, 132_201, 25_675, 53_279],
            gauge_color::Matrix::Bt2020Ncl => [110_013, 140_363, 12_277, 42_626],
        };
        let (cy, oy, shrink): (i64, i64, fn(i64) -> i64) = if self.full_range {
            (1 << 16, 0, |value| value * 224 / 255)
        } else {
            ((1 << 16) * 255 / 219, 16 << 16, |value| value)
        };
        let scaled = |value: i64, by: i64| ((value * by + (1 << 15)) >> 16) as i32;
        [
            // Its 1 << 9, which goes to the kernel by >> 6.
            scaled(oy, 1 << 3),
            scaled(cy, 1 << 13),
            scaled(shrink(crv), 1 << 13),
            scaled(-shrink(cgu), 1 << 13),
            scaled(-shrink(cgv), 1 << 13),
            scaled(shrink(cbu), 1 << 13),
        ]
    }
}

/// How many kernels a WGSL module has, each written out as OpenCL C to see that it can be, or the
/// first that cannot be and why. A kernel that cannot be runs nowhere OpenCL does the drawing,
/// which no machine that tests it on a GPU of its own would show: a crate holds its kernels to
/// this in its tests.
pub fn written_for_opencl(source: &str) -> Result<usize, String> {
    gauge_gpu_cl::write_out_all(source)
}

/// A frame of footage as it decoded, and the way a [`Frame`] takes it into linear light.
#[derive(Clone, Copy)]
pub enum AsDecoded<'a> {
    /// As [`Frame::rgba8`] takes it.
    Rgba8 {
        rgba: &'a [u8],
        size: (u32, u32),
        stride: u32,
        alpha: bool,
    },
    /// As [`Frame::rgba16`] takes it.
    Rgba16 {
        rgba: &'a [u8],
        size: (u32, u32),
        stride: u32,
        alpha: bool,
        input: &'a InputTransform,
    },
    /// A decoded frame as its planes, opaque and taken into linear light as sRGB-encoded, as
    /// [`Frame::rgba8`] takes the same frame made into RGBA.
    Yuv(Yuv<'a>),
    /// A decoded frame as its planes, taken into linear light by its `InputTransform`, as
    /// [`Frame::rgba16`] takes the same frame made into 16-bit RGBA.
    Yuv16(Yuv<'a>, &'a InputTransform),
}

/// What holds the bytes of a frame of footage for as long as it is held.
type Holder = Arc<dyn Any + Send + Sync>;

/// Bytes sent up as a texture: where they are, how many, and how they were read (the format, the
/// size, and the bytes a row takes).
type Sent = (usize, usize, wgpu::TextureFormat, (u32, u32), u32);

/// The one device every compositor shares. `None` when the CPU has to draw.
pub fn shared() -> Option<&'static Gpu> {
    static SHARED: OnceLock<Option<Gpu>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            if std::env::var_os("GAUGE_GPU").is_some_and(|value| value == "0") {
                return None;
            }
            let gpu = Gpu::new();
            if gpu.is_none() {
                eprintln!("gauge-gpu: no usable GPU, drawing on the CPU");
            }
            gpu
        })
        .as_ref()
        .filter(|gpu| !gpu.failed.load(Ordering::Relaxed))
}

/// A future wgpu has already finished, as error scopes on these calls have.
fn now<F: std::future::Future>(future: F) -> F::Output {
    pollster::block_on(future)
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

/// The bind group layout of a kernel that reads `src` and `aux` and writes a working picture
/// through its uniforms, which effect kernels share.
pub fn kernel_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-kernel"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            texture_entry(1),
            storage_entry(2, WORKING_FORMAT),
            texture_entry(3),
        ],
    })
}

/// The bind group layout of an AOV optical kernel that reads `src`, `aux`, `aov_depth`,
/// `aov_normal`, `aov_velocity`, and `aov_ids`, or of a transition that reads a `third` picture,
/// and writes a working picture through its uniforms.
pub fn aov_kernel_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-aov-kernel"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            texture_entry(1),
            storage_entry(2, WORKING_FORMAT),
            texture_entry(3),
            texture_entry(4),
            texture_entry(5),
            texture_entry(6),
            texture_entry(7),
            texture_entry(8),
        ],
    })
}

/// Number of packed `vec4<f32>` slots per point in a Surface-domain storage buffer
/// (matching `gauge_kernel::program::SURFACE_POINT_VEC4S`).
pub const SURFACE_POINT_VEC4S: usize = 5;

/// The bind group layout of a Surface-domain compute kernel (`fn fused_surface`): uniform buffer
/// at binding 0, read-only packed `array<vec4<f32>>` at binding 1, and read-write `array<vec4<f32>>`
/// output at binding 2.
pub fn surface_kernel_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-surface-kernel"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

/// The device to draw on and its queue: the GPU wgpu reaches, and where it reaches none that
/// works, the machine's OpenCL GPU (gauge-gpu-cl), which is how an accelerator with no graphics
/// queue draws. `GAUGE_GPU=opencl` asks for OpenCL's whatever wgpu reaches, and `GAUGE_GPU=software`
/// for a driver on the CPU and nothing else.
fn open_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let asked = |what: &str| std::env::var_os("GAUGE_GPU").is_some_and(|value| value == what);
    if asked("opencl") {
        return gauge_gpu_cl::open(false);
    }
    let software = asked("software");
    match through_wgpu(software) {
        None if !software => gauge_gpu_cl::open(false),
        found => found,
    }
}

/// wgpu's device and its queue. `None` without a backend, an adapter, or a device that has what
/// these kernels need and carries work through, and for a driver on the CPU unless `software`.
fn through_wgpu(software: bool) -> Option<(wgpu::Device, wgpu::Queue)> {
    if wgpu::Instance::enabled_backend_features().is_empty() {
        return None;
    }
    let instance = wgpu::Instance::default();
    let adapter = now(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    // A driver on the CPU is slower than the reference, so it is only for checking kernels.
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu && !software {
        return None;
    }
    let (device, queue) = now(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gauge"),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let limits = device.limits();
    if limits.max_storage_textures_per_shader_stage < 1
        || limits.max_compute_invocations_per_workgroup < 256
        || limits.max_compute_workgroup_size_x < 64
    {
        return None;
    }
    carries(&device, &queue).then_some((device, queue))
}

/// Whether bytes sent to the device come back. A card that only computes can come up through a
/// driver that takes it for one that draws: its device opens, and the first work it is sent is
/// refused.
fn carries(device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
    // wgpu's own handlers panic. Whoever keeps the device sets its own after this.
    device.on_uncaptured_error(Arc::new(|_| {}));
    device.set_device_lost_callback(|_, _| {});
    const SENT: [u8; 8] = *b"gaugegpu";
    let from = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gauge-trial"),
        contents: &SENT,
        usage: wgpu::BufferUsages::COPY_SRC,
    });
    let back = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gauge-trial"),
        size: SENT.len() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gauge-trial"),
    });
    encoder.copy_buffer_to_buffer(&from, 0, &back, 0, Some(SENT.len() as u64));
    let submission = queue.submit([encoder.finish()]);
    let slice = back.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        // The receiver is gone only once the wait below has given up on the device.
        let _ = sender.send(result);
    });
    let waited = device.poll(wgpu::PollType::Wait {
        submission_index: submission,
        timeout: Some(FRAME_TIMEOUT),
    });
    waited.is_ok()
        && matches!(receiver.recv_timeout(FRAME_TIMEOUT), Ok(Ok(())))
        && slice.get_mapped_range().is_ok_and(|data| data[..] == SENT)
}

/// What turns true when the device reports an error or is lost, in place of wgpu's handlers.
fn watch_for_failure(device: &wgpu::Device) -> Arc<AtomicBool> {
    // wgpu's default handler panics on a device error. A frame then goes to the CPU.
    let failed = Arc::new(AtomicBool::new(false));
    let on_error = failed.clone();
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        eprintln!("gauge-gpu: {error}; drawing on the CPU from here on");
        on_error.store(true, Ordering::Relaxed);
    }));
    let on_lost = failed.clone();
    device.set_device_lost_callback(move |_, message| {
        eprintln!("gauge-gpu: device lost: {message}; drawing on the CPU from here on");
        on_lost.store(true, Ordering::Relaxed);
    });
    failed
}

/// The kernels of `picture.wgsl` and their layout: decode, fill, halve, composite, composite_ewa,
/// by_weight, plus, and between.
fn picture_kernels(device: &wgpu::Device) -> (wgpu::BindGroupLayout, [wgpu::ComputePipeline; 8]) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-picture"),
        source: wgpu::ShaderSource::Wgsl(include_str!("picture.wgsl").into()),
    });
    let layout = kernel_layout(device);
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-picture"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let kernel = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let (decode, fill, halve, composite, composite_ewa) = (
        kernel("decode"),
        kernel("fill"),
        kernel("halve"),
        kernel("composite"),
        kernel("composite_ewa"),
    );
    let (by_weight, plus, between) = (kernel("by_weight"), kernel("plus"), kernel("between"));
    (
        layout,
        [
            decode,
            fill,
            halve,
            composite,
            composite_ewa,
            by_weight,
            plus,
            between,
        ],
    )
}

/// The analytic SDF + exact polygon winding mask kernel (`mask.wgsl`) and its bind-group layout.
fn mask_kernel(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-mask"),
        source: wgpu::ShaderSource::Wgsl(include_str!("mask.wgsl").into()),
    });
    let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-mask"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            texture_entry(1),
            storage_entry(2, WORKING_FORMAT),
            storage_ro(3),
            storage_ro(4),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-mask"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("apply_masks"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("apply_masks"),
        compilation_options: Default::default(),
        cache: None,
    });
    (layout, pipeline)
}

/// The kernel of `smear.wgsl`, a picture added up over the places it has while a shutter is open,
/// which takes what the kernels of `picture.wgsl` take: their `layout`.
fn smear_kernel(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-smear"),
        source: wgpu::ShaderSource::Wgsl(include_str!("smear.wgsl").into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-smear"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("smear"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("smear"),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// The kernel of `input.wgsl`, deep footage into the working picture, and its layout.
fn input_kernel(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let input_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-input"),
        source: wgpu::ShaderSource::Wgsl(include_str!("input.wgsl").into()),
    });
    let input_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-input"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            storage_entry(2, WORKING_FORMAT),
            texture_entry(3),
            texture_entry(4),
        ],
    });
    let input_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-input"),
        bind_group_layouts: &[Some(&input_layout)],
        immediate_size: 0,
    });
    let input = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("input"),
        layout: Some(&input_pipeline_layout),
        module: &input_module,
        entry_point: Some("input"),
        compilation_options: Default::default(),
        cache: None,
    });
    (input_layout, input)
}

/// The kernel of `finish.wgsl`, a finished picture as sRGB-encoded bytes, and its layout.
fn finish_kernel(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let finish_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-finish"),
        source: wgpu::ShaderSource::Wgsl(include_str!("finish.wgsl").into()),
    });
    let finish_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-finish"),
        entries: &[
            texture_entry(1),
            storage_entry(2, wgpu::TextureFormat::Rgba8Unorm),
        ],
    });
    let finish_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-finish"),
        bind_group_layouts: &[Some(&finish_layout)],
        immediate_size: 0,
    });
    let finish = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("finish"),
        layout: Some(&finish_pipeline_layout),
        module: &finish_module,
        entry_point: Some("finish"),
        compilation_options: Default::default(),
        cache: None,
    });
    (finish_layout, finish)
}

/// The kernels that finish a picture as 16-bit code values, which share a layout: `finish16.wgsl`
/// and `finish_signal.wgsl`.
fn finish16_kernels(
    device: &wgpu::Device,
) -> (
    wgpu::BindGroupLayout,
    wgpu::ComputePipeline,
    wgpu::ComputePipeline,
) {
    let finish16_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-finish16"),
        source: wgpu::ShaderSource::Wgsl(include_str!("finish16.wgsl").into()),
    });
    let finish16_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-finish16"),
        entries: &[
            texture_entry(1),
            storage_entry(2, wgpu::TextureFormat::Rgba16Uint),
        ],
    });
    let finish16_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-finish16"),
        bind_group_layouts: &[Some(&finish16_layout)],
        immediate_size: 0,
    });
    let finish16 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("finish16"),
        layout: Some(&finish16_pipeline_layout),
        module: &finish16_module,
        entry_point: Some("finish"),
        compilation_options: Default::default(),
        cache: None,
    });
    let finish_signal_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-finish-signal"),
        source: wgpu::ShaderSource::Wgsl(include_str!("finish_signal.wgsl").into()),
    });
    let finish_signal = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("finish-signal"),
        layout: Some(&finish16_pipeline_layout),
        module: &finish_signal_module,
        entry_point: Some("finish"),
        compilation_options: Default::default(),
        cache: None,
    });
    (finish16_layout, finish16, finish_signal)
}

/// The kernel of `finish_grey16.wgsl`, packing two 16-bit (or 10-bit rounded) grey samples per
/// `u32` directly into a storage buffer (4x less PCIe readback than Rgba16Uint).
fn finish_grey16_kernel(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-finish-grey16"),
        source: wgpu::ShaderSource::Wgsl(include_str!("finish_grey16.wgsl").into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-finish-grey16"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            texture_entry(1),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-finish-grey16"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("finish_grey16"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("finish_grey16"),
        compilation_options: Default::default(),
        cache: None,
    });
    (layout, pipeline)
}

/// The fused OETF + Y'CbCr + 4:2:0 chroma decimation kernels (`finish_yuv420.wgsl` and
/// `finish_p010.wgsl`), sharing the `[uniform, texture, storage_rw]` layout with `finish_grey16`.
fn finish_yuv_kernels(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
) -> (wgpu::ComputePipeline, wgpu::ComputePipeline) {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-finish-yuv"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let yuv420_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-finish-yuv420"),
        source: wgpu::ShaderSource::Wgsl(include_str!("finish_yuv420.wgsl").into()),
    });
    let finish_yuv420 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("finish_yuv420"),
        layout: Some(&pipeline_layout),
        module: &yuv420_module,
        entry_point: Some("finish_yuv420"),
        compilation_options: Default::default(),
        cache: None,
    });
    let p010_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-finish-p010"),
        source: wgpu::ShaderSource::Wgsl(include_str!("finish_p010.wgsl").into()),
    });
    let finish_p010 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("finish_p010"),
        layout: Some(&pipeline_layout),
        module: &p010_module,
        entry_point: Some("finish_p010"),
        compilation_options: Default::default(),
        cache: None,
    });
    (finish_yuv420, finish_p010)
}

/// The kernels of `planes.wgsl`, each with its layout: a decoded frame's planes into the working
/// picture (`planes_light`), then into 16-bit code values (`planes_codes`).
fn planes_kernels(device: &wgpu::Device) -> [(wgpu::BindGroupLayout, wgpu::ComputePipeline); 2] {
    let planes_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-planes"),
        source: wgpu::ShaderSource::Wgsl(include_str!("planes.wgsl").into()),
    });
    let planes_kernel = |entry: &str, binding: u32, format: wgpu::TextureFormat| {
        let plane = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(entry),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                plane(1),
                plane(2),
                plane(3),
                storage_entry(binding, format),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &planes_module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        (layout, pipeline)
    };
    let (planes_light_layout, planes_light) =
        planes_kernel("planes_light", 4, wgpu::TextureFormat::Rgba32Float);
    let (planes_codes_layout, planes_codes) =
        planes_kernel("planes_codes", 5, wgpu::TextureFormat::Rgba16Uint);
    [
        (planes_light_layout, planes_light),
        (planes_codes_layout, planes_codes),
    ]
}

/// The kernel of `output.wgsl`, the working picture of an HDR sequence on its way out, and its
/// layout.
fn output_kernel(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let output_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gauge-output"),
        source: wgpu::ShaderSource::Wgsl(include_str!("output.wgsl").into()),
    });
    let output_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gauge-output"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            texture_entry(1),
            storage_entry(2, WORKING_FORMAT),
            texture_entry(3),
        ],
    });
    let output_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gauge-output"),
        bind_group_layouts: &[Some(&output_layout)],
        immediate_size: 0,
    });
    let output = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("output"),
        layout: Some(&output_pipeline_layout),
        module: &output_module,
        entry_point: Some("output"),
        compilation_options: Default::default(),
        cache: None,
    });
    (output_layout, output)
}

/// One pixel, in place of a texture a kernel has no picture for.
fn dummy_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("gauge-dummy"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[0; 4],
        )
        .create_view(&Default::default())
}

impl Gpu {
    fn new() -> Option<Self> {
        let (device, queue) = open_device()?;
        let failed = watch_for_failure(&device);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (layout, [decode, fill, halve, composite, composite_ewa, by_weight, plus, between]) =
            picture_kernels(&device);
        let smear = smear_kernel(&device, &layout);
        let (input_layout, input) = input_kernel(&device);
        let (finish_layout, finish) = finish_kernel(&device);
        let (finish16_layout, finish16, finish_signal) = finish16_kernels(&device);
        let (finish_grey16_layout, finish_grey16) = finish_grey16_kernel(&device);
        let (finish_yuv420, finish_p010) = finish_yuv_kernels(&device, &finish_grey16_layout);
        let [(planes_light_layout, planes_light), (planes_codes_layout, planes_codes)] =
            planes_kernels(&device);
        let (output_layout, output) = output_kernel(&device);
        if let Some(error) = now(scope.pop()) {
            eprintln!("gauge-gpu: kernels did not build: {error}");
            return None;
        }
        let dummy = dummy_view(&device, &queue);
        Some(Self {
            device,
            queue,
            layout,
            decode,
            fill,
            halve,
            composite,
            composite_ewa,
            input_layout,
            input,
            planes_light_layout,
            planes_light,
            planes_codes_layout,
            planes_codes,
            by_weight,
            plus,
            between,
            smear,
            finish_layout,
            finish,
            finish16_layout,
            finish16,
            finish_signal,
            finish_grey16_layout,
            finish_grey16,
            finish_yuv420,
            finish_p010,
            output_layout,
            output,
            dummy,
            pool: Mutex::default(),
            building: Mutex::new(()),
            failed,
            depth: OnceLock::new(),
            flow: OnceLock::new(),
            focus: OnceLock::new(),
            motion: OnceLock::new(),
            pass: OnceLock::new(),
            pyramid: OnceLock::new(),
            volume: OnceLock::new(),
            fluid: OnceLock::new(),
            fluid_sessions: Mutex::new(std::collections::VecDeque::new()),
            mpm: OnceLock::new(),
            vbd: OnceLock::new(),
            cascade: OnceLock::new(),
            slab_cache: Mutex::default(),
            mask: OnceLock::new(),
            point_kernels: Mutex::new(HashMap::new()),
            kept: Mutex::new(kept::Store::new(KEPT_BYTES)),
        })
    }

    fn mask_pipeline(&self) -> Option<&(wgpu::BindGroupLayout, wgpu::ComputePipeline)> {
        self.mask
            .get_or_init(|| match self.build(mask_kernel) {
                Ok(built) => Some(built),
                Err(error) => {
                    eprintln!("gauge-gpu: analytic SDF mask kernel did not build: {error}");
                    None
                }
            })
            .as_ref()
    }

    fn kept(&self) -> std::sync::MutexGuard<'_, kept::Store<Kept>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Build kernels with `make`, or say why they did not build. An area's kernels build through
    /// this, whichever thread first needs them.
    pub fn build<T>(&self, make: impl FnOnce(&wgpu::Device) -> T) -> Result<T, wgpu::Error> {
        let _one_at_a_time = self.building.lock().unwrap_or_else(PoisonError::into_inner);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let built = make(&self.device);
        match now(scope.pop()) {
            Some(error) => Err(error),
            None => Ok(built),
        }
    }

    /// Whether a picture of this size fits in a texture.
    pub fn fits(&self, w: usize, h: usize) -> bool {
        let most = self.device.limits().max_texture_dimension_2d as usize;
        w > 0 && h > 0 && w <= most && h <= most
    }

    /// Maximum 2D texture side supported by this device.
    pub fn max_texture_dimension(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }

    pub fn max_storage_buffer_binding_size(&self) -> u64 {
        self.device.limits().max_storage_buffer_binding_size
    }

    /// Execute a compiled Surface-domain compute pipeline ([`surface_kernel_layout`]: uniform
    /// binding 0, read-only storage `src` binding 1, read-write storage `dst` binding 2) over
    /// `point_count` packed surface points (`packed_points.len() == point_count * SURFACE_POINT_VEC4S`),
    /// returning `point_count` RGBA `vec4<f32>` outputs or `None` on invalid inputs, device limits,
    /// validation/OOM failure, or timeout.
    ///
    /// `workgroup_size` must match the pipeline's compiled `@workgroup_size.x` (e.g. `64`).
    pub fn dispatch_surface_kernel(
        &self,
        layout: &wgpu::BindGroupLayout,
        pipeline: &wgpu::ComputePipeline,
        uniforms: &[[f32; 4]],
        packed_points: &[[f32; 4]],
        point_count: usize,
        workgroup_size: u32,
    ) -> Option<Vec<[f32; 4]>> {
        if self.failed.load(Ordering::Relaxed) || workgroup_size == 0 {
            return None;
        }
        let needed_vec4s = point_count.checked_mul(SURFACE_POINT_VEC4S)?;
        if point_count == 0 {
            return packed_points.is_empty().then(Vec::new);
        }
        if uniforms.is_empty() || packed_points.len() != needed_vec4s {
            return None;
        }
        let uni_bytes = (uniforms.len() as u64).checked_mul(16)?;
        let src_bytes = (packed_points.len() as u64).checked_mul(16)?;
        let dst_bytes = (point_count as u64).checked_mul(16)?;
        let expected_bytes = usize::try_from(dst_bytes).ok()?;
        let limits = self.device.limits();
        if workgroup_size > limits.max_compute_workgroup_size_x
            || workgroup_size > limits.max_compute_invocations_per_workgroup
            || uni_bytes > limits.max_uniform_buffer_binding_size
            || uni_bytes > limits.max_buffer_size
            || src_bytes > limits.max_storage_buffer_binding_size
            || src_bytes > limits.max_buffer_size
            || dst_bytes > limits.max_storage_buffer_binding_size
            || dst_bytes > limits.max_buffer_size
        {
            return None;
        }
        let count_u32 = u32::try_from(point_count).ok()?;
        let groups = count_u32.div_ceil(workgroup_size);
        if groups == 0
            || groups > limits.max_compute_workgroups_per_dimension
            || groups.checked_mul(workgroup_size).is_none()
        {
            return None;
        }

        let (staging, submission) = {
            let _one_at_a_time = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let uni_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-surface-uniforms"),
                    contents: bytemuck::cast_slice(uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let src_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-surface-src"),
                    contents: bytemuck::cast_slice(packed_points),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-surface-dst"),
                size: dst_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-surface-readback"),
                size: dst_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-surface-bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uni_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-surface-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-surface-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&dst_buf, 0, &staging, 0, Some(dst_bytes));
            let submission = self.queue.submit([encoder.finish()]);
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if val_err.is_some() || oom_err.is_some() || self.failed.load(Ordering::Relaxed) {
                return None;
            }
            (staging, submission)
        };

        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let waited = self.device.poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: Some(FRAME_TIMEOUT),
        });
        if waited.is_err() || !matches!(receiver.recv_timeout(FRAME_TIMEOUT), Ok(Ok(()))) {
            return None;
        }
        let mapped = match slice.get_mapped_range() {
            Ok(m) => m,
            Err(_) => {
                staging.unmap();
                return None;
            }
        };
        let out = if mapped.len() == expected_bytes {
            let mut buf = vec![[0.0f32; 4]; point_count];
            bytemuck::cast_slice_mut::<[f32; 4], u8>(&mut buf).copy_from_slice(&mapped);
            Some(buf)
        } else {
            None
        };
        drop(mapped);
        staging.unmap();
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        out
    }

    /// Compile (once per `spec.fingerprint`) and execute a cached 5-`vec4<f32>` point-domain WGSL
    /// compute shader (`KernelDomain::Surface` `fused_surface` or `KernelDomain::Geometry`
    /// `fused_geometry`) using [`surface_kernel_layout`] and [`Self::dispatch_surface_kernel`].
    pub fn dispatch_cached_point_kernel(
        &self,
        spec: PointKernelSpec<'_>,
        uniforms: &[[f32; 4]],
        packed_points: &[[f32; 4]],
        point_count: usize,
    ) -> Option<Vec<[f32; 4]>> {
        const MAX_POINT_KERNEL_CACHE: usize = 128;
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let cached = {
            let guard = self
                .point_kernels
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.get(&spec.fingerprint).cloned()
        };
        let pipe = match cached {
            Some(hit) => hit,
            None => {
                let built = self
                    .build(|device| {
                        let layout = surface_kernel_layout(device);
                        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some(spec.entry_point),
                            source: wgpu::ShaderSource::Wgsl(spec.wgsl.into()),
                        });
                        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("gauge-point-kernel-pl"),
                            bind_group_layouts: &[Some(&layout)],
                            immediate_size: 0,
                        });
                        let pipeline =
                            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                                label: Some(spec.entry_point),
                                layout: Some(&pl),
                                module: &module,
                                entry_point: Some(spec.entry_point),
                                compilation_options: Default::default(),
                                cache: None,
                            });
                        Arc::new((layout, pipeline))
                    })
                    .ok()?;
                let mut guard = self
                    .point_kernels
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if guard.len() >= MAX_POINT_KERNEL_CACHE {
                    guard.clear();
                }
                guard.insert(spec.fingerprint, Arc::clone(&built));
                built
            }
        };
        self.dispatch_surface_kernel(
            &pipe.0,
            &pipe.1,
            uniforms,
            packed_points,
            point_count,
            spec.workgroup_size,
        )
    }

    /// Start a frame.
    pub fn frame(&self) -> Frame<'_> {
        self.kept().tick();
        Frame {
            gpu: self,
            encoder: self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-frame"),
                }),
            working: HashMap::new(),
            working_r32: HashMap::new(),
            working_out: HashMap::new(),
            used: Vec::new(),
            used_buffers: Vec::new(),
            fields_to_keep: Vec::new(),
            pictures_to_keep: Vec::new(),
            frame_memo: HashMap::new(),
            sent: HashMap::new(),
        }
    }

    fn pool(&self) -> std::sync::MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn texture(&self, key: TextureKey) -> wgpu::Texture {
        {
            let mut pool = self.pool();
            pool.asked.insert(key, Instant::now());
            if let Some(texture) = pool.free.get_mut(&key).and_then(Vec::pop) {
                pool.bytes -= texture_bytes(key);
                return texture;
            }
        }
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gauge-picture"),
            size: wgpu::Extent3d {
                width: key.0,
                height: key.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: key.2,
            usage: key.3,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// Give textures back once the commands that use them are submitted. Sizes in use stay; past
    /// the budget the rest go.
    fn give_back(&self, textures: Vec<(TextureKey, wgpu::Texture)>) {
        let mut pool = self.pool();
        for (key, texture) in textures {
            pool.bytes += texture_bytes(key);
            pool.free.entry(key).or_default().push(texture);
        }
        pool.drop_stale_sizes(POOL_SIZE_STALE);
        while pool.bytes > POOL_BYTES {
            let Some(key) = pool.free.keys().next().copied() else {
                break;
            };
            let texture = pool.free.get_mut(&key).and_then(Vec::pop);
            match texture {
                Some(_) => pool.bytes -= texture_bytes(key),
                None => {
                    pool.free.remove(&key);
                }
            }
        }
    }
}

impl Pool {
    /// Let go of the free textures of every size no frame has asked for in `stale`.
    fn drop_stale_sizes(&mut self, stale: Duration) {
        let stale_keys: Vec<TextureKey> = self
            .free
            .keys()
            .filter(|key| {
                self.asked
                    .get(key)
                    .is_none_or(|asked| asked.elapsed() >= stale)
            })
            .copied()
            .collect();
        for key in stale_keys {
            if let Some(textures) = self.free.remove(&key) {
                self.bytes -= textures.len() * texture_bytes(key);
            }
            self.asked.remove(&key);
        }
    }
}

/// A working picture: premultiplied linear-light RGBA f32 in a texture.
#[derive(Clone, Debug)]
pub struct Picture {
    pub w: u32,
    pub h: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    /// What it is kept under from frame to frame, which no kernel writes and no frame takes back.
    /// Whatever is drawn from it is a new picture, so a picture with this is as it was made.
    pub kept: Option<Arc<str>>,
    /// True when this picture is memoized for reuse within the current [`Frame`] only: `release`
    /// leaves its texture intact until the frame submits, without entering the cross-frame cache.
    pub memo: bool,
}

/// One frame's work, recorded in order and submitted by [`Frame::finish`].
pub struct Frame<'a> {
    gpu: &'a Gpu,
    encoder: wgpu::CommandEncoder,
    /// Pictures free for this frame's later commands, which run after everything recorded before
    /// them.
    working: HashMap<(u32, u32), Vec<Picture>>,
    /// Free `R32Float` depth textures reusable across chunked depth passes in this frame.
    working_r32: HashMap<(u32, u32), Vec<wgpu::Texture>>,
    /// Encoded finish target textures reused across multiple [`Frame::queue_finish`] passes.
    working_out: HashMap<TextureKey, wgpu::Texture>,
    /// Every texture the frame holds, to give back when it is submitted.
    used: Vec<(TextureKey, wgpu::Texture)>,
    /// Every working buffer it holds, the same way.
    used_buffers: Vec<wgpu::Buffer>,
    /// Distance fields it makes to keep, by key and bytes. They are kept once it is submitted:
    /// before that their making is only recorded, and a frame that read one would read nothing.
    fields_to_keep: Vec<(String, usize, depth::Distance)>,
    /// GPU-generated pictures to publish into `gpu.kept` strictly after this frame submits,
    /// while remaining immediately reusable by later commands within the same frame.
    pictures_to_keep: Vec<(String, usize, Picture)>,
    /// Intra-frame DAG memoization table for repeated nested-sequence evaluations within one frame.
    frame_memo: HashMap<String, Picture>,
    /// The footage [`Frame::decoded`] has sent up, each texture with what holds the bytes it was
    /// sent from. Held until the frame is submitted, so that nothing else comes to be where those
    /// bytes are while the frame knows them by it.
    sent: HashMap<Sent, (wgpu::Texture, Holder)>,
}

/// How bytes in a mapped staging buffer unpack into the caller's tight output buffer.
#[derive(Clone, Copy, Debug)]
enum UnpackLayout {
    /// Already tightly packed (`total` contiguous bytes at offset 0).
    Tight { total: usize },
    /// Single 2D image with row alignment padding (`row > tight`).
    Strided {
        row: usize,
        tight: usize,
        total: usize,
    },
    /// Three planar YUV planes whose GPU rows were padded to whole `u32` words (odd / non-aligned widths).
    PlanarYuv {
        y_rows: usize,
        y_row_bytes: usize,
        y_tight: usize,
        c_rows: usize,
        c_row_bytes: usize,
        c_tight: usize,
        u_offset: usize,
        v_offset: usize,
        total: usize,
    },
}

impl UnpackLayout {
    fn total(self) -> usize {
        match self {
            Self::Tight { total } | Self::Strided { total, .. } | Self::PlanarYuv { total, .. } => {
                total
            }
        }
    }

    fn unpack(self, data: &[u8]) -> Vec<u8> {
        match self {
            Self::Tight { total } => data[..total].to_vec(),
            Self::Strided { row, tight, total } => {
                let mut packed = Vec::with_capacity(total);
                for line in data.chunks_exact(row) {
                    packed.extend_from_slice(&line[..tight]);
                }
                packed
            }
            Self::PlanarYuv {
                y_rows,
                y_row_bytes,
                y_tight,
                c_rows,
                c_row_bytes,
                c_tight,
                u_offset,
                v_offset,
                total,
            } => {
                let mut packed = Vec::with_capacity(total);
                for r in 0..y_rows {
                    let start = r * y_row_bytes;
                    packed.extend_from_slice(&data[start..start + y_tight]);
                }
                for r in 0..c_rows {
                    let start = u_offset + r * c_row_bytes;
                    packed.extend_from_slice(&data[start..start + c_tight]);
                }
                for r in 0..c_rows {
                    let start = v_offset + r * c_row_bytes;
                    packed.extend_from_slice(&data[start..start + c_tight]);
                }
                packed
            }
        }
    }
}

/// A finished output picture encoded into a staging buffer inside a [`Frame`], waiting for
/// [`Frame::read_queued`] to submit and map all queued outputs in one batch.
pub struct QueuedOutput {
    buffer: wgpu::Buffer,
    layout: UnpackLayout,
}

/// An in-flight GPU frame whose commands and non-blocking `map_async` readback have already been
/// submitted, waiting to be collected by [`PendingReadback::wait_and_read`].
///
/// Dropping a `PendingReadback` without resolving it (for instance on render cancellation or an
/// FFmpeg I/O error) cleanly discards the staging buffer without deadlocking or returning a
/// still-mapped buffer to the pool.
pub struct PendingReadback<'a> {
    gpu: &'a Gpu,
    submission: Option<wgpu::SubmissionIndex>,
    buffer: Option<wgpu::Buffer>,
    receiver: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    layout: UnpackLayout,
}

impl PendingReadback<'_> {
    /// Wait for this frame's GPU submission and DMA readback, unpack its bytes, and recycle the
    /// staging buffer back into the GPU pool. Returns `None` if the device failed or timed out.
    pub fn wait_and_read(mut self) -> Option<Vec<u8>> {
        let buffer = self.buffer.take()?;
        let waited = self.gpu.device.poll(wgpu::PollType::Wait {
            submission_index: self.submission,
            timeout: Some(FRAME_TIMEOUT),
        });
        if waited.is_err() {
            return None;
        }
        if !matches!(self.receiver.recv_timeout(FRAME_TIMEOUT), Ok(Ok(()))) {
            return None;
        }
        let out = {
            let data = buffer.slice(..).get_mapped_range().ok()?;
            self.layout.unpack(&data)
        };
        buffer.unmap();
        let size = buffer.size();
        self.gpu
            .pool()
            .staging
            .entry(size)
            .or_default()
            .push(buffer);
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        Some(out)
    }
}

/// Little's Law 2-slot ring buffer for asynchronous GPU staging readback.
///
/// Keeps at most 2 staging buffers in flight simultaneously so GPU execution + DMA of frame `N + 1`
/// overlaps with CPU post-processing and FFmpeg pipe I/O of frame `N`. Dropping the ring early on
/// cancellation or downstream error cleanly drops any in-flight slots without blocking or leaking
/// mapped buffers into the staging pool.
pub struct ReadbackRing<'a, M = ()> {
    slots: [Option<(PendingReadback<'a>, M)>; 2],
    head: usize,
    len: usize,
}

impl<'a, M> Default for ReadbackRing<'a, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, M> ReadbackRing<'a, M> {
    pub fn new() -> Self {
        Self {
            slots: [None, None],
            head: 0,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Enqueue a newly submitted `pending` frame. Once both slots hold in-flight work, waits for
    /// and returns the older slot while the newly submitted frame stays executing on the GPU.
    pub fn push(&mut self, pending: PendingReadback<'a>, meta: M) -> Option<(Option<Vec<u8>>, M)> {
        if self.len < 2 {
            let tail = (self.head + self.len) & 1;
            self.slots[tail] = Some((pending, meta));
            self.len += 1;
            if self.len == 2 {
                return self.pop();
            }
            return None;
        }
        // Already full (defensive): drain oldest first, then insert.
        let oldest = self.pop();
        let tail = (self.head + self.len) & 1;
        self.slots[tail] = Some((pending, meta));
        self.len += 1;
        oldest
    }

    /// Wait for and return the oldest in-flight slot, or `None` when the ring is empty.
    pub fn pop(&mut self) -> Option<(Option<Vec<u8>>, M)> {
        if self.len == 0 {
            return None;
        }
        let (pending, meta) = self.slots[self.head].take()?;
        self.head = (self.head + 1) & 1;
        self.len -= 1;
        Some((pending.wait_and_read(), meta))
    }
}

/// The most places one run of `smear.wgsl` adds up (`places` in its `U`).
const MOST_SMEARED: usize = 64;

/// The uniforms of `smear.wgsl` (`U` there) for `places`, [`MOST_SMEARED`] at most, of a picture
/// they all read: each lands a copy of it that is `share` of the smear, added to what the places
/// before them came to when there were any (`adds`).
fn smear_uniforms(places: &[Landing], share: f32, adds: bool) -> Vec<u8> {
    let Some(first) = places.first() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(64 + 48 * MOST_SMEARED);
    for value in [places.len() as u32, u32::from(adds), 0, 0] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    let (rect, lo, hi) = (first.rect, first.lo, first.hi);
    for value in [
        [rect.x, rect.y, rect.right(), rect.bottom()],
        [lo[0], lo[1], hi[0], hi[1]],
        [f64::from(share), 0.0, 0.0, 0.0],
    ]
    .iter()
    .flatten()
    {
        out.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    for at in places {
        let m = &at.inverse;
        for value in [m.a, m.b, m.c, m.d, m.e, m.f, at.across, at.down] {
            out.extend_from_slice(&(value as f32).to_le_bytes());
        }
        for value in [at.columns.start, at.columns.end, at.rows.start, at.rows.end] {
            out.extend_from_slice(&(value as u32).to_le_bytes());
        }
    }
    out.resize(64 + 48 * MOST_SMEARED, 0);
    out
}

const WORKING_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::TEXTURE_BINDING
    .union(wgpu::TextureUsages::STORAGE_BINDING)
    .union(wgpu::TextureUsages::COPY_SRC)
    .union(wgpu::TextureUsages::COPY_DST);

/// The uniforms of this crate's kernels (`U` in `picture.wgsl`).
#[derive(Default)]
struct Uniforms {
    a: [u32; 4],
    bounds: [u32; 4],
    m0: [f32; 4],
    m1: [f32; 4],
    rect: [f32; 4],
    range: [f32; 4],
    p: [f32; 4],
}

impl Uniforms {
    fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(112);
        for value in self.a.iter().chain(&self.bounds) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        for value in [self.m0, self.m1, self.rect, self.range, self.p]
            .iter()
            .flatten()
        {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }
}

impl<'a> Frame<'a> {
    pub fn gpu(&self) -> &'a Gpu {
        self.gpu
    }

    /// Borrow the active command encoder so Zero-Copy GPU passes (such as Tier-2 optical residual
    /// refinement) record directly into this frame's single submission before `finish*`.
    pub fn encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        &mut self.encoder
    }

    /// A working picture of this size, its contents whatever they were.
    pub fn take(&mut self, w: u32, h: u32) -> Picture {
        if let Some(picture) = self.working.get_mut(&(w, h)).and_then(Vec::pop) {
            return picture;
        }
        let key = (w, h, WORKING_FORMAT, WORKING_USAGE);
        let texture = self.gpu.texture(key);
        self.used.push((key, texture.clone()));
        let view = texture.create_view(&Default::default());
        Picture {
            w,
            h,
            texture,
            view,
            kept: None,
            memo: false,
        }
    }

    /// Done with `picture` for now: a later command of this frame may overwrite it, unless it is kept
    /// or memoized for reuse within this frame.
    pub fn release(&mut self, picture: Picture) {
        if picture.kept.is_some() || picture.memo {
            return;
        }
        self.working
            .entry((picture.w, picture.h))
            .or_default()
            .push(picture);
    }

    /// Run `pipeline` of a kernel from `src` (and `aux`) into `dst`, with `uniforms`, in groups
    /// of `groups`.
    pub fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        uniforms: &[u8],
        views: (
            &wgpu::TextureView,
            &wgpu::TextureView,
            Option<&wgpu::TextureView>,
        ),
        groups: (u32, u32),
    ) {
        let (src, dst, aux) = views;
        let buffer = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-uniforms"),
                contents: uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-kernel"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            aux.unwrap_or(&self.gpu.dummy),
                        ),
                    },
                ],
            });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-kernel"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    /// Run `pipeline` of a 9-binding AOV kernel reading `src`, optional `aux`, and `planes`
    /// (the optional 3D AOV textures `depth`, `normal`, `velocity`, `ids`, then an optional
    /// `third` picture, in the order of their bindings) into `dst`.
    pub fn dispatch_aov(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        uniforms: &[u8],
        views: (
            &wgpu::TextureView,
            &wgpu::TextureView,
            Option<&wgpu::TextureView>,
        ),
        planes: [Option<&wgpu::TextureView>; 5],
        groups: (u32, u32),
    ) {
        let (src, dst, aux) = views;
        let [depth, normal, velocity, ids, third] = planes;
        let buffer = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-aov-uniforms"),
                contents: uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-aov-kernel"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            aux.unwrap_or(&self.gpu.dummy),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(
                            depth.unwrap_or(&self.gpu.dummy),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(
                            normal.unwrap_or(&self.gpu.dummy),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(
                            velocity.unwrap_or(&self.gpu.dummy),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(
                            ids.unwrap_or(&self.gpu.dummy),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(
                            third.unwrap_or(&self.gpu.dummy),
                        ),
                    },
                ],
            });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-aov-kernel"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    fn kernel(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        uniforms: &Uniforms,
        src: &wgpu::TextureView,
        aux: Option<&wgpu::TextureView>,
        size: (u32, u32),
    ) -> Picture {
        let out = self.take(size.0, size.1);
        let layout = self.gpu.layout.clone();
        self.dispatch(
            pipeline,
            &layout,
            &uniforms.bytes(),
            (src, &out.view, aux),
            (size.0.div_ceil(16), size.1.div_ceil(16)),
        );
        out
    }

    /// Upload bytes that only this frame reads. A texture written this way is written before the
    /// frame's commands run, so it is never one of the frame's working pictures.
    fn upload(
        &mut self,
        format: wgpu::TextureFormat,
        (w, h): (u32, u32),
        data: &[u8],
        row_bytes: u32,
    ) -> wgpu::Texture {
        let key = (
            w,
            h,
            format,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
        );
        let texture = self.gpu.texture(key);
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.used.push((key, texture.clone()));
        texture
    }

    /// `data` in a texture as [`Self::upload`] sends it, and sent once for this frame when `held`
    /// holds the bytes: asked for again, it is the texture they went up to, which nothing writes.
    fn footage(
        &mut self,
        held: Option<&Holder>,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        data: &[u8],
        row_bytes: u32,
    ) -> wgpu::Texture {
        let Some(holder) = held else {
            return self.upload(format, size, data, row_bytes);
        };
        let sent = (data.as_ptr() as usize, data.len(), format, size, row_bytes);
        if let Some((texture, _)) = self.sent.get(&sent) {
            return texture.clone();
        }
        let texture = self.upload(format, size, data, row_bytes);
        self.sent.insert(sent, (texture.clone(), holder.clone()));
        texture
    }

    /// A copy of `picture` that later commands may change.
    pub fn copy(&mut self, picture: &Picture) -> Picture {
        let out = self.take(picture.w, picture.h);
        self.encoder.copy_texture_to_texture(
            picture.texture.as_image_copy(),
            out.texture.as_image_copy(),
            wgpu::Extent3d {
                width: picture.w,
                height: picture.h,
                depth_or_array_layers: 1,
            },
        );
        out
    }

    /// Copy the `[x0..x0+w) × [y0..y0+h)` subrectangle of `picture` into a tight pooled working
    /// [`Picture`] of size `(w, h)`.
    pub fn crop_subrect(&mut self, picture: &Picture, x0: u32, y0: u32, w: u32, h: u32) -> Picture {
        debug_assert!(w > 0 && h > 0 && x0 + w <= picture.w && y0 + h <= picture.h);
        let out = self.take(w, h);
        self.encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &picture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: x0, y: y0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            out.texture.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        out
    }

    /// `adjusted` over `canvas`, weighed at each pixel by the alpha of `weight` and by `opacity`,
    /// as an adjustment layer mixes.
    pub fn mix_weighted(
        &mut self,
        canvas: Picture,
        adjusted: Picture,
        weight: &Picture,
        opacity: f32,
        mode: Blend,
    ) -> Picture {
        let gpu = self.gpu;
        let size = (canvas.w, canvas.h);
        let weighed = |invert: bool| Uniforms {
            a: [0, u32::from(invert), 0, 0],
            p: [opacity, 0.0, 0.0, 0.0],
            ..Uniforms::default()
        };
        let top = self.kernel(
            &gpu.by_weight,
            &weighed(false),
            &adjusted.view,
            Some(&weight.view),
            size,
        );
        self.release(adjusted);
        if mode != Blend::Normal {
            let whole = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
            let out = self.composite(canvas, &top, &Affine::IDENTITY, whole, 1.0, mode);
            self.release(top);
            return out;
        }
        let under = self.kernel(
            &gpu.by_weight,
            &weighed(true),
            &canvas.view,
            Some(&weight.view),
            size,
        );
        self.release(canvas);
        let out = self.kernel(
            &gpu.plus,
            &Uniforms::default(),
            &under.view,
            Some(&top.view),
            size,
        );
        self.release(under);
        self.release(top);
        out
    }

    /// `from` on the way to `to`, a picture of its size, `along` of the way: two frames of
    /// footage cross-faded, as a moment between them shows them
    /// (`gauge_raster::flow::mix_rgba_slices`).
    pub fn between(&mut self, from: Picture, to: &Picture, along: f32) -> Picture {
        let gpu = self.gpu;
        let uniforms = Uniforms {
            p: [along, 0.0, 0.0, 0.0],
            ..Uniforms::default()
        };
        let out = self.kernel(
            &gpu.between,
            &uniforms,
            &from.view,
            Some(&to.view),
            (from.w, from.h),
        );
        self.release(from);
        out
    }

    /// A transparent picture.
    pub fn clear(&mut self, w: u32, h: u32) -> Picture {
        self.filled(w, h, [0.0; 4])
    }

    /// A picture of one premultiplied color.
    pub fn filled(&mut self, w: u32, h: u32, color: [f32; 4]) -> Picture {
        let gpu = self.gpu;
        let uniforms = Uniforms {
            p: color,
            ..Uniforms::default()
        };
        let dummy = gpu.dummy.clone();
        self.kernel(&gpu.fill, &uniforms, &dummy, None, (w, h))
    }

    /// Straight sRGB-encoded RGBA bytes, `stride` bytes a row, in linear light. Opaque unless
    /// `alpha` says the picture's transparency counts.
    pub fn rgba8(&mut self, rgba: &[u8], w: u32, h: u32, stride: u32, alpha: bool) -> Picture {
        let size = (w, h);
        self.taken(
            None,
            AsDecoded::Rgba8 {
                rgba,
                size,
                stride,
                alpha,
            },
        )
    }

    /// Straight 16-bit little-endian RGBA, `stride` bytes a row, taken into linear light by `input`,
    /// as `Image::from_rgba16` takes it with `InputTransform::convert`. Opaque unless `alpha` says
    /// the picture's transparency counts.
    pub fn rgba16(
        &mut self,
        rgba: &[u8],
        size: (u32, u32),
        stride: u32,
        alpha: bool,
        input: &InputTransform,
    ) -> Picture {
        self.taken(
            None,
            AsDecoded::Rgba16 {
                rgba,
                size,
                stride,
                alpha,
                input,
            },
        )
    }

    /// The picture of the frame of footage that `holder` holds, which `of` reads from it. More
    /// than one clip can show one frame, and its bytes go up once for this frame of work however
    /// many times it is asked for; each asking gets a picture of its own to write.
    ///
    /// The bytes are known by where they are. So the frame holds `holder` until it is submitted,
    /// and nothing else comes to be there in that time; and `of` can hand over no bytes but ones
    /// `holder` keeps or ones that are never freed, since they have to last as long as any
    /// borrow of it. `None` when `of` has nothing to take.
    pub fn decoded<T: Any + Send + Sync>(
        &mut self,
        holder: &Arc<T>,
        of: impl for<'b> FnOnce(&'b T) -> Option<AsDecoded<'b>>,
    ) -> Option<Picture> {
        let footage = of(holder)?;
        let held: Holder = holder.clone();
        Some(self.taken(Some(&held), footage))
    }

    /// `footage` in linear light, its bytes sent up once for this frame when `held` holds them
    /// ([`Self::footage`]).
    fn taken(&mut self, held: Option<&Holder>, footage: AsDecoded<'_>) -> Picture {
        let gpu = self.gpu;
        match footage {
            AsDecoded::Rgba8 {
                rgba,
                size,
                stride,
                alpha,
            } => {
                let view = self
                    .footage(held, wgpu::TextureFormat::Rgba8Unorm, size, rgba, stride)
                    .create_view(&Default::default());
                let uniforms = Uniforms {
                    a: [0, u32::from(alpha), 0, 0],
                    ..Uniforms::default()
                };
                self.kernel(&gpu.decode, &uniforms, &view, None, size)
            }
            AsDecoded::Rgba16 {
                rgba,
                size,
                stride,
                alpha,
                input,
            } => {
                let source = self
                    .footage(held, wgpu::TextureFormat::Rgba16Uint, size, rgba, stride)
                    .create_view(&Default::default());
                self.take_into_light(&source, size, alpha, input)
            }
            AsDecoded::Yuv(yuv) => {
                let (w, h) = yuv.size;
                let out = self.take(w, h);
                self.draw_planes(held, &yuv, &out.view, true);
                out
            }
            AsDecoded::Yuv16(yuv, input) => {
                let (w, h) = yuv.size;
                let key = (
                    w,
                    h,
                    wgpu::TextureFormat::Rgba16Uint,
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                );
                let codes = self.gpu.texture(key);
                self.used.push((key, codes.clone()));
                let view = codes.create_view(&Default::default());
                self.draw_planes(held, &yuv, &view, false);
                self.take_into_light(&view, (w, h), false, input)
            }
        }
    }

    /// Draw `yuv` into `out`: floats in linear light when `light`, or else 16-bit code values. Its
    /// planes go up once for this frame when `held` holds them ([`Self::footage`]).
    fn draw_planes(
        &mut self,
        held: Option<&Holder>,
        yuv: &Yuv<'_>,
        out: &wgpu::TextureView,
        light: bool,
    ) {
        let gpu = self.gpu;
        let (w, h) = yuv.size;
        let format = if yuv.bits > 8 {
            wgpu::TextureFormat::R16Uint
        } else {
            wgpu::TextureFormat::R8Uint
        };
        let (across, down) = yuv.chroma_shift;
        let chroma = (w.div_ceil(1 << across), h.div_ceil(1 << down));
        let plane = |frame: &mut Self, at: usize, size: (u32, u32)| {
            frame
                .footage(held, format, size, yuv.planes[at], yuv.strides[at])
                .create_view(&Default::default())
        };
        let views = [
            plane(self, 0, (w, h)),
            plane(self, 1, chroma),
            plane(self, 2, chroma),
        ];
        let mut bytes = Vec::with_capacity(80);
        // 8-bit into the working picture goes to the same bytes as libswscale makes.
        let whole = u32::from(light && yuv.bits == 8);
        for value in [across, down, u32::from(yuv.chroma_smooth), whole] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in yuv.rgb_numbers() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let numbers = yuv.whole_numbers();
        for value in [
            numbers[0], numbers[1], 0, 0, numbers[2], numbers[3], numbers[4], numbers[5],
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-planes"),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let (layout, pipeline, binding) = if light {
            (&gpu.planes_light_layout, &gpu.planes_light, 4)
        } else {
            (&gpu.planes_codes_layout, &gpu.planes_codes, 5)
        };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-planes"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&views[2]),
                },
                wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(out),
                },
            ],
        });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-planes"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    /// 16-bit code values in `source` into the working picture, by `input`.
    fn take_into_light(
        &mut self,
        source: &wgpu::TextureView,
        (w, h): (u32, u32),
        alpha: bool,
        input: &InputTransform,
    ) -> Picture {
        let gpu = self.gpu;
        let stages = input.stages();
        let table = |frame: &mut Self, values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame
                .upload(
                    wgpu::TextureFormat::R32Float,
                    (values.len() as u32, 1),
                    &bytes,
                    values.len() as u32 * 4,
                )
                .create_view(&Default::default())
        };
        let curve = table(self, &stages.table.values);
        let tone = match stages.tone {
            Some(tone) => table(self, &tone.table().values),
            None => gpu.dummy.clone(),
        };
        let parts = u32::from(stages.hlg.is_some())
            | u32::from(stages.matrix.is_some()) << 1
            | u32::from(stages.tone.is_some()) << 2
            | u32::from(stages.compress) << 3
            | u32::from(stages.desaturate.is_some()) << 4;
        let (hlg, hlg_scale) = stages.hlg.unwrap_or(([0.0; 3], 0.0));
        let matrix = stages.matrix.unwrap_or_default();
        let luma = stages.desaturate.unwrap_or_default();
        let (peak_in, peak_out) = stages.tone.map_or((0.0, 0.0), |tone| {
            (tone.src_peak_nits as f32, tone.dst_peak_nits as f32)
        });
        let mut bytes = Vec::with_capacity(112);
        for value in [parts, u32::from(alpha), 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let floats = [
            [stages.table.lo, stages.table.hi, peak_in, peak_out],
            [hlg[0], hlg[1], hlg[2], hlg_scale],
            [matrix[0][0], matrix[0][1], matrix[0][2], stages.hlg_power],
            [matrix[1][0], matrix[1][1], matrix[1][2], 0.0],
            [matrix[2][0], matrix[2][1], matrix[2][2], 0.0],
            [luma[0], luma[1], luma[2], 0.0],
        ];
        for value in floats.iter().flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let out = self.take(w, h);
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-input"),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-input"),
            layout: &gpu.input_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&curve),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&tone),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-input"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&gpu.input);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        out
    }

    /// The working picture of an HDR sequence as linear SDR, which [`Frame::finish`] takes on, or
    /// as its signal, which [`Frame::finish_signal`] does: `HdrOutput::sdr` and `HdrOutput::signal`.
    pub fn hdr_output(&mut self, picture: &Picture, output: &HdrOutput, signal: bool) -> Picture {
        let gpu = self.gpu;
        let values = &output.tone.table().values;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tone = self
            .upload(
                wgpu::TextureFormat::R32Float,
                (values.len() as u32, 1),
                &bytes,
                values.len() as u32 * 4,
            )
            .create_view(&Default::default());
        let mode = match (signal, output.pq) {
            (false, _) => 0u32,
            (true, true) => 1,
            (true, false) => 2,
        };
        let m = &output.to_bt2020;
        let (l2020, l709) = (output.bt2020_luma, output.bt709_luma);
        let mut uniform = Vec::with_capacity(112);
        for value in [mode, 0, 0, 0] {
            uniform.extend_from_slice(&value.to_le_bytes());
        }
        let floats = [
            [
                output.tone.src_peak_nits as f32,
                output.tone.dst_peak_nits as f32,
                output.hlg_scale,
                output.hlg_gamma,
            ],
            [m[0][0], m[0][1], m[0][2], 0.0],
            [m[1][0], m[1][1], m[1][2], 0.0],
            [m[2][0], m[2][1], m[2][2], 0.0],
            [l2020[0], l2020[1], l2020[2], 0.0],
            [l709[0], l709[1], l709[2], 0.0],
        ];
        for value in floats.iter().flatten() {
            uniform.extend_from_slice(&value.to_le_bytes());
        }
        let out = self.take(picture.w, picture.h);
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-output"),
                contents: &uniform,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-output"),
            layout: &gpu.output_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&picture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&tone),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-output"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&gpu.output);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(picture.w.div_ceil(16), picture.h.div_ceil(16), 1);
        }
        out
    }

    /// A picture the CPU drew, such as a title.
    ///
    /// Allocates a fresh pooled `WORKING_USAGE` texture (bypassing `self.working`, so no earlier
    /// command in `self.encoder` has touched it) and uploads directly via `queue.write_texture`,
    /// avoiding a staging texture and full-frame VRAM-to-VRAM copy. Linear [`FrameBuffer`]s upload
    /// zero-copy; [`ColorEncoding::SrgbEncoded`] buffers are decoded to linear light first so GPU
    /// textures always uphold their linear-light invariant.
    pub fn image(&mut self, image: &FrameBuffer) -> Picture {
        let linear: std::borrow::Cow<'_, FrameBuffer> = match image.encoding {
            ColorEncoding::Linear | ColorEncoding::RawData => std::borrow::Cow::Borrowed(image),
            ColorEncoding::SrgbEncoded => std::borrow::Cow::Owned(image.to_linear()),
        };
        let (w, h) = (linear.w as u32, linear.h as u32);
        let key = (w, h, WORKING_FORMAT, WORKING_USAGE);
        let texture = self.gpu.texture(key);
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&linear.px),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 16),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.used.push((key, texture.clone()));
        let view = texture.create_view(&Default::default());
        Picture {
            w,
            h,
            texture,
            view,
            kept: None,
            memo: false,
        }
    }

    /// The picture `make` draws, and that `key` says all that goes into. From the second frame to ask
    /// for it, it stays in a texture of its own and is neither drawn nor sent up again.
    pub fn image_kept(&mut self, key: &str, make: impl FnOnce() -> FrameBuffer) -> Picture {
        let gpu = self.gpu;
        if let Some(Kept::Picture(picture)) = gpu.kept().get(key) {
            return picture;
        }
        let image = make().into_linear();
        let (w, h) = (image.w as u32, image.h as u32);
        let bytes = image.w * image.h * 16;
        if !gpu.kept().wants(key, bytes) {
            return self.image(&image);
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gauge-kept"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: WORKING_FORMAT,
            usage: WORKING_USAGE,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&image.px),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 16),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&Default::default());
        let picture = Picture {
            w,
            h,
            texture,
            view,
            kept: Some(key.into()),
            memo: false,
        };
        gpu.kept().put(key, bytes, Kept::Picture(picture.clone()));
        picture
    }

    /// Cache a GPU-rendered [`Picture`] under `key` with queue-ordered publication: hits both
    /// textures already published in `gpu.kept` and textures made earlier in this same [`Frame`],
    /// and publishes new repeated textures into `gpu.kept` only after this frame submits.
    pub fn picture_kept(
        &mut self,
        key: &str,
        make: impl FnOnce(&mut Self) -> Option<Picture>,
    ) -> Option<Picture> {
        if let Some((_, _, picture)) = self.pictures_to_keep.iter().find(|(k, ..)| k == key) {
            return Some(picture.clone());
        }
        if let Some(Kept::Picture(picture)) = self.gpu.kept().get(key) {
            return Some(picture);
        }
        let picture = make(self)?;
        let (w, h) = (picture.w, picture.h);
        let bytes = (w as usize) * (h as usize) * 16;
        if !self.gpu.kept().wants(key, bytes) {
            return Some(picture);
        }
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gauge-kept"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: WORKING_FORMAT,
            usage: WORKING_USAGE,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.encoder.copy_texture_to_texture(
            picture.texture.as_image_copy(),
            texture.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.release(picture);
        let view = texture.create_view(&Default::default());
        let kept = Picture {
            w,
            h,
            texture,
            view,
            kept: Some(key.into()),
            memo: false,
        };
        self.pictures_to_keep
            .push((key.to_owned(), bytes, kept.clone()));
        Some(kept)
    }

    /// Intra-frame DAG memoization: evaluates `make` at most once per unique `key` within this
    /// [`Frame`] and hands out clones whose texture stays protected from mid-frame recycling until
    /// frame submission, without polluting the cross-frame `gpu.kept` LRU.
    pub fn picture_memo(
        &mut self,
        key: &str,
        make: impl FnOnce(&mut Self) -> Option<Picture>,
    ) -> Option<Picture> {
        if let Some(picture) = self.frame_memo.get(key) {
            return Some(picture.clone());
        }
        let mut picture = make(self)?;
        picture.memo = true;
        self.frame_memo.insert(key.to_owned(), picture.clone());
        Some(picture)
    }

    /// `picture` multiplied by analytic SDF + exact polygon winding masks evaluated directly on
    /// the GPU (`gauge_draw::mask::coverage`), returning `None` only if the mask kernel failed to
    /// build.
    pub fn mask(&mut self, picture: Picture, masks: &[MaskSpec]) -> Option<Picture> {
        let (w, h) = (picture.w, picture.h);
        if masks.is_empty() || w == 0 || h == 0 {
            return Some(picture);
        }
        let gpu = self.gpu;
        let (layout, pipeline) = gpu.mask_pipeline()?;
        let start_one = u32::from(masks[0].mode == MaskCombine::Subtract);
        let mut header_bytes = Vec::with_capacity(masks.len() * 64);
        let mut vert_bytes = Vec::new();
        let mut vert_cursor = 0u32;
        for (index, spec) in masks.iter().enumerate() {
            let mode = match spec.mode {
                MaskCombine::Intersect | MaskCombine::Darken if index == 0 => MaskCombine::Add,
                mode => mode,
            };
            let (kind, vert_start, vert_count, has_soft, band, bounds, geom) = match &spec.geom {
                MaskGeom::Rect([l, t, r, b]) => {
                    let band = spec.expansion.abs() + spec.feather.max(1.0) * 0.5 + 1.0;
                    let (min_x, max_x) = (l.min(*r), l.max(*r));
                    let (min_y, max_y) = (t.min(*b), t.max(*b));
                    (
                        0u32,
                        0u32,
                        0u32,
                        false,
                        band,
                        [min_x - band, min_y - band, max_x + band, max_y + band],
                        [min_x, min_y, max_x, max_y],
                    )
                }
                MaskGeom::Ellipse([cx, cy, rx, ry]) => {
                    let band = spec.expansion.abs() + spec.feather.max(1.0) * 0.5 + 1.0;
                    let (ax, ay) = (rx.abs(), ry.abs());
                    (
                        1u32,
                        0u32,
                        0u32,
                        false,
                        band,
                        [
                            cx - ax - band,
                            cy - ay - band,
                            cx + ax + band,
                            cy + ay + band,
                        ],
                        [*cx, *cy, ax, ay],
                    )
                }
                MaskGeom::Polygon { points, soft } => {
                    let softest = soft.iter().copied().fold(0.0f32, f32::max);
                    let band = spec.expansion.abs() + (spec.feather + softest).max(1.0) * 0.5 + 1.0;
                    let has_soft = !soft.is_empty() && soft.len() == points.len();
                    let vert_start = vert_cursor;
                    let vert_count = points.len() as u32;
                    let mut min_x = f32::INFINITY;
                    let mut min_y = f32::INFINITY;
                    let mut max_x = f32::NEG_INFINITY;
                    let mut max_y = f32::NEG_INFINITY;
                    for (i, pt) in points.iter().enumerate() {
                        min_x = min_x.min(pt[0]);
                        min_y = min_y.min(pt[1]);
                        max_x = max_x.max(pt[0]);
                        max_y = max_y.max(pt[1]);
                        let corner_soft = if has_soft { soft[i] } else { 0.0 };
                        for v in [pt[0], pt[1], corner_soft, 0.0f32] {
                            vert_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    vert_cursor += vert_count;
                    let bounds = if points.is_empty() {
                        [0.0; 4]
                    } else {
                        [min_x - band, min_y - band, max_x + band, max_y + band]
                    };
                    (
                        2u32, vert_start, vert_count, has_soft, band, bounds, [0.0; 4],
                    )
                }
            };
            let flags = u32::from(spec.inverted) | (u32::from(has_soft) << 1);
            let packed = kind | ((mode as u32) << 2) | (flags << 6);
            for v in [packed, vert_start, vert_count, 0u32] {
                header_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in [spec.feather, spec.expansion, spec.opacity, band] {
                header_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in bounds {
                header_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in geom {
                header_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        if vert_bytes.is_empty() {
            vert_bytes.resize(16, 0);
        }
        let mut u_bytes = Vec::with_capacity(16);
        for v in [masks.len() as u32, start_one, w, h] {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let uniform_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mask-u"),
                contents: &u_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mask_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mask-headers"),
                contents: &header_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let vert_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mask-verts"),
                contents: &vert_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out = self.take(w, h);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-mask"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&picture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: vert_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-mask"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        self.release(picture);
        Some(out)
    }

    /// `source` placed through `m`, its pixels to `canvas`'s, cropped to `rect` of it, over
    /// `canvas` with `opacity` and `mode`, as `gauge_draw::blend::composite_placed` does.
    pub fn composite(
        &mut self,
        canvas: Picture,
        source: &Picture,
        m: &Affine,
        rect: Rect,
        opacity: f32,
        mode: Blend,
    ) -> Picture {
        let size = (source.w as usize, source.h as usize);
        if Landing::halves(size, m) {
            // Shrinking to under half: from a picture halved first, as the CPU does.
            let gpu = self.gpu;
            let half = self.kernel(
                &gpu.halve,
                &Uniforms::default(),
                &source.view,
                None,
                ((source.w / 2).max(1), (source.h / 2).max(1)),
            );
            let m = m.then_apply(&Affine::scale(2.0, 2.0));
            let rect = Rect::new(rect.x / 2.0, rect.y / 2.0, rect.w / 2.0, rect.h / 2.0);
            let out = self.composite(canvas, &half, &m, rect, opacity, mode);
            self.release(half);
            return out;
        }
        let canvas_size = (canvas.w as usize, canvas.h as usize);
        let Some(at) = Landing::new(size, canvas_size, m, rect) else {
            return canvas;
        };
        let inverse = &at.inverse;
        let uniforms = Uniforms {
            a: [mode as u32, 0, 0, 0],
            bounds: [
                at.columns.start as u32,
                at.columns.end as u32,
                at.rows.start as u32,
                at.rows.end as u32,
            ],
            m0: [
                inverse.a as f32,
                inverse.b as f32,
                inverse.c as f32,
                inverse.d as f32,
            ],
            m1: [
                inverse.e as f32,
                inverse.f as f32,
                at.across as f32,
                at.down as f32,
            ],
            rect: [
                at.rect.x as f32,
                at.rect.y as f32,
                at.rect.right() as f32,
                at.rect.bottom() as f32,
            ],
            range: [
                at.lo[0] as f32,
                at.lo[1] as f32,
                at.hi[0] as f32,
                at.hi[1] as f32,
            ],
            p: [opacity, 0.0, 0.0, 0.0],
        };
        let rx0 = at.columns.start as u32;
        let rx1 = at.columns.end as u32;
        let ry0 = at.rows.start as u32;
        let ry1 = at.rows.end as u32;
        let rw = rx1.saturating_sub(rx0);
        let rh = ry1.saturating_sub(ry0);
        if rw == 0 || rh == 0 {
            return canvas;
        }
        let gpu = self.gpu;
        // Tight-RoI subrect composite: when the landing rectangle covers strictly less than half
        // the canvas and `canvas` is an unshared working picture, composite only over `[rx0..rx1)
        // × [ry0..ry1)` in place using the same `composite` pipeline with `a.zw = (rx0, ry0)`.
        if canvas.kept.is_none()
            && u64::from(rw) * u64::from(rh) * 2 < u64::from(canvas.w) * u64::from(canvas.h)
        {
            let roi_uniforms = Uniforms {
                a: [mode as u32, 0, rx0, ry0],
                ..uniforms
            };
            let sub_src = self.crop_subrect(&canvas, rx0, ry0, rw, rh);
            let sub_dst = self.kernel(
                &gpu.composite,
                &roi_uniforms,
                &sub_src.view,
                Some(&source.view),
                (rw, rh),
            );
            self.release(sub_src);
            self.encoder.copy_texture_to_texture(
                sub_dst.texture.as_image_copy(),
                wgpu::TexelCopyTextureInfo {
                    texture: &canvas.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: rx0,
                        y: ry0,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
            );
            self.release(sub_dst);
            return canvas;
        }
        let out = self.kernel(
            &gpu.composite,
            &uniforms,
            &canvas.view,
            Some(&source.view),
            (canvas.w, canvas.h),
        );
        self.release(canvas);
        out
    }

    /// Mip-assisted Riemannian pullback metric (`G = J^T J`) anisotropic Heckbert EWA composite of
    /// `source` placed through `m` over `canvas`.
    ///
    /// - At unit or magnifying scale (`lambda_max <= 1 + 1e-4`), reduces identically to
    ///   [`Self::composite`].
    /// - Under isotropic or anisotropic minification, halves [`EwaFootprint::halvings`] times
    ///   via `halve` and filters along the pushforward
    ///   major eigenvector with up to 8 normalized Gaussian taps (`Σ w_i = 1.0`), eliminating
    ///   moiré on 4K downscales and steep perspective tilts.
    pub fn composite_ewa(
        &mut self,
        canvas: Picture,
        source: &Picture,
        m: &Affine,
        rect: Rect,
        opacity: f32,
        mode: Blend,
    ) -> Picture {
        let Some(footprint) = EwaFootprint::of(m) else {
            return canvas;
        };
        if !footprint.minifies() {
            return self.composite(canvas, source, m, rect, opacity, mode);
        }
        let mut cur_m = *m;
        let mut cur_rect = rect;
        let mut mip_pic: Option<Picture> = None;
        let gpu = self.gpu;
        for _ in 0..footprint.halvings((source.w as usize, source.h as usize)) {
            let (sw, sh) = mip_pic
                .as_ref()
                .map_or((source.w, source.h), |p| (p.w, p.h));
            let src_view = mip_pic
                .as_ref()
                .map_or_else(|| source.view.clone(), |p| p.view.clone());
            let half = self.kernel(
                &gpu.halve,
                &Uniforms::default(),
                &src_view,
                None,
                ((sw / 2).max(1), (sh / 2).max(1)),
            );
            if let Some(prev) = mip_pic.replace(half) {
                self.release(prev);
            }
            cur_m = cur_m.then_apply(&Affine::scale(2.0, 2.0));
            cur_rect = Rect::new(
                cur_rect.x / 2.0,
                cur_rect.y / 2.0,
                cur_rect.w / 2.0,
                cur_rect.h / 2.0,
            );
        }
        let read_src = mip_pic.as_ref().unwrap_or(source);
        let size = (read_src.w as usize, read_src.h as usize);
        let canvas_size = (canvas.w as usize, canvas.h as usize);
        let Some(at) = Landing::new(size, canvas_size, &cur_m, cur_rect) else {
            if let Some(p) = mip_pic {
                self.release(p);
            }
            return canvas;
        };
        let rx0 = at.columns.start as u32;
        let rx1 = at.columns.end as u32;
        let ry0 = at.rows.start as u32;
        let ry1 = at.rows.end as u32;
        let rw = rx1.saturating_sub(rx0);
        let rh = ry1.saturating_sub(ry0);
        if rw == 0 || rh == 0 {
            if let Some(p) = mip_pic {
                self.release(p);
            }
            return canvas;
        }
        let inverse = &at.inverse;
        let uniforms = Uniforms {
            a: [mode as u32, 0, 0, 0],
            bounds: [rx0, rx1, ry0, ry1],
            m0: [
                inverse.a as f32,
                inverse.b as f32,
                inverse.c as f32,
                inverse.d as f32,
            ],
            m1: [
                inverse.e as f32,
                inverse.f as f32,
                at.across as f32,
                at.down as f32,
            ],
            rect: [
                at.rect.x as f32,
                at.rect.y as f32,
                at.rect.right() as f32,
                at.rect.bottom() as f32,
            ],
            range: [
                at.lo[0] as f32,
                at.lo[1] as f32,
                at.hi[0] as f32,
                at.hi[1] as f32,
            ],
            p: [opacity, 0.0, 0.0, 0.0],
        };
        let out = if canvas.kept.is_none()
            && u64::from(rw) * u64::from(rh) * 2 < u64::from(canvas.w) * u64::from(canvas.h)
        {
            let roi_uniforms = Uniforms {
                a: [mode as u32, 0, rx0, ry0],
                ..uniforms
            };
            let sub_src = self.crop_subrect(&canvas, rx0, ry0, rw, rh);
            let sub_dst = self.kernel(
                &gpu.composite_ewa,
                &roi_uniforms,
                &sub_src.view,
                Some(&read_src.view),
                (rw, rh),
            );
            self.release(sub_src);
            self.encoder.copy_texture_to_texture(
                sub_dst.texture.as_image_copy(),
                wgpu::TexelCopyTextureInfo {
                    texture: &canvas.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: rx0,
                        y: ry0,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
            );
            self.release(sub_dst);
            canvas
        } else {
            let res = self.kernel(
                &gpu.composite_ewa,
                &uniforms,
                &canvas.view,
                Some(&read_src.view),
                (canvas.w, canvas.h),
            );
            self.release(canvas);
            res
        };
        if let Some(p) = mip_pic {
            self.release(p);
        }
        out
    }

    #[cfg(test)]
    fn composite_full_for_test(
        &mut self,
        canvas: Picture,
        source: &Picture,
        m: &Affine,
        rect: Rect,
        opacity: f32,
        mode: Blend,
    ) -> Picture {
        let size = (source.w as usize, source.h as usize);
        let canvas_size = (canvas.w as usize, canvas.h as usize);
        let Some(at) = Landing::new(size, canvas_size, m, rect) else {
            return canvas;
        };
        let inverse = &at.inverse;
        let uniforms = Uniforms {
            a: [mode as u32, 0, 0, 0],
            bounds: [
                at.columns.start as u32,
                at.columns.end as u32,
                at.rows.start as u32,
                at.rows.end as u32,
            ],
            m0: [
                inverse.a as f32,
                inverse.b as f32,
                inverse.c as f32,
                inverse.d as f32,
            ],
            m1: [
                inverse.e as f32,
                inverse.f as f32,
                at.across as f32,
                at.down as f32,
            ],
            rect: [
                at.rect.x as f32,
                at.rect.y as f32,
                at.rect.right() as f32,
                at.rect.bottom() as f32,
            ],
            range: [
                at.lo[0] as f32,
                at.lo[1] as f32,
                at.hi[0] as f32,
                at.hi[1] as f32,
            ],
            p: [opacity, 0.0, 0.0, 0.0],
        };
        let gpu = self.gpu;
        let out = self.kernel(
            &gpu.composite,
            &uniforms,
            &canvas.view,
            Some(&source.view),
            (canvas.w, canvas.h),
        );
        self.release(canvas);
        out
    }

    /// `source` placed through each of `places`, cropped to `rect` of it, and the pictures that
    /// makes averaged, as a picture moving while a shutter is open is seen, over `canvas` with
    /// `opacity` and `mode`, as `gauge_draw::blend::composite_smeared` does.
    ///
    /// The copies are added up where they are sampled, a pass for as many as read one picture and
    /// not a pass for each: a copy shrunk to under half reads the picture halved first, as
    /// [`Self::composite`] has it, so the places are taken in runs that read the same one.
    pub fn smeared(
        &mut self,
        canvas: Picture,
        source: &Picture,
        places: &[Affine],
        rect: Rect,
        opacity: f32,
        mode: Blend,
    ) -> Picture {
        let gpu = self.gpu;
        let size = (canvas.w, canvas.h);
        let share = 1.0 / places.len().max(1) as f32;
        // Each place that lands, with how often the picture it reads is halved.
        let mut landed = Vec::with_capacity(places.len());
        for m in places {
            let (mut halvings, mut m, mut rect) = (0usize, *m, rect);
            let mut of = (source.w as usize, source.h as usize);
            while Landing::halves(of, &m) {
                halvings += 1;
                of = ((of.0 / 2).max(1), (of.1 / 2).max(1));
                m = m.then_apply(&Affine::scale(2.0, 2.0));
                rect = Rect::new(rect.x / 2.0, rect.y / 2.0, rect.w / 2.0, rect.h / 2.0);
            }
            let canvas_size = (size.0 as usize, size.1 as usize);
            if let Some(at) = Landing::new(of, canvas_size, &m, rect) {
                landed.push((halvings, at));
            }
        }
        // The source halved once, twice, and on, as far as a place has asked.
        let mut halved: Vec<Picture> = Vec::new();
        let mut smeared: Option<Picture> = None;
        let mut rest = landed.as_slice();
        while let Some(&(halvings, _)) = rest.first() {
            let run = rest
                .iter()
                .take(MOST_SMEARED)
                .take_while(|(other, _)| *other == halvings)
                .count();
            let (now, later) = rest.split_at(run);
            rest = later;
            while halved.len() < halvings {
                let (view, w, h) = {
                    let from = halved.last().unwrap_or(source);
                    (from.view.clone(), from.w, from.h)
                };
                let half = self.kernel(
                    &gpu.halve,
                    &Uniforms::default(),
                    &view,
                    None,
                    ((w / 2).max(1), (h / 2).max(1)),
                );
                halved.push(half);
            }
            let read = halvings
                .checked_sub(1)
                .and_then(|level| halved.get(level))
                .unwrap_or(source);
            let places: Vec<Landing> = now.iter().map(|(_, at)| at.clone()).collect();
            let uniforms = smear_uniforms(&places, share, smeared.is_some());
            let out = self.take(size.0, size.1);
            let before = smeared
                .as_ref()
                .map_or_else(|| gpu.dummy.clone(), |before| before.view.clone());
            let (read, layout) = (read.view.clone(), gpu.layout.clone());
            self.dispatch(
                &gpu.smear,
                &layout,
                &uniforms,
                (&before, &out.view, Some(&read)),
                (size.0.div_ceil(16), size.1.div_ceil(16)),
            );
            if let Some(before) = smeared.replace(out) {
                self.release(before);
            }
        }
        for half in halved {
            self.release(half);
        }
        let smeared = match smeared {
            Some(smeared) => smeared,
            None => self.clear(size.0, size.1),
        };
        let whole = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
        let out = self.composite(canvas, &smeared, &Affine::IDENTITY, whole, opacity, mode);
        self.release(smeared);
        out
    }

    /// Submit the frame and read `picture` back as sRGB-encoded RGBA bytes over black. `None` when
    /// the device failed, and the CPU should draw the frame.
    pub fn finish(mut self, picture: &Picture) -> Option<Vec<u8>> {
        let bytes = self.finish_encoded(picture, Finish::Eight);
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        bytes
    }

    /// [`Frame::finish`] at 16 bits a component, little-endian.
    pub fn finish16(mut self, picture: &Picture) -> Option<Vec<u8>> {
        let bytes = self.finish_encoded(picture, Finish::Sixteen);
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        bytes
    }

    /// A picture that is already a signal, from [`Frame::hdr_output`], at 16 bits a component.
    pub fn finish_signal(mut self, picture: &Picture) -> Option<Vec<u8>> {
        let bytes = self.finish_encoded(picture, Finish::Signal);
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        bytes
    }

    /// 16-bit little-endian single-channel sRGB-encoded grey output (`r` channel), 4x smaller than
    /// [`Frame::finish16`].
    pub fn finish_grey16(mut self, picture: &Picture) -> Option<Vec<u8>> {
        let bytes = self.finish_encoded(picture, Finish::Grey16);
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        bytes
    }

    /// [`Frame::finish_grey16`] rounded to 10-bit code values in 16-bit little-endian slots.
    pub fn finish_grey10(mut self, picture: &Picture) -> Option<Vec<u8>> {
        let bytes = self.finish_encoded(picture, Finish::Grey10);
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        bytes
    }

    /// Submit the frame and read `picture` back directly packed as 8-bit planar YUV 4:2:0
    /// (`yuv420p`, 1.5 bytes/pixel), fusing OETF + color matrix + 2x2 chroma decimation on GPU.
    pub fn finish_yuv420p(mut self, picture: &Picture, yuv: YuvOutput) -> Option<Vec<u8>> {
        let bytes = self.finish_encoded(picture, Finish::Yuv420p(yuv));
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        bytes
    }

    /// Submit the frame and read `picture` back directly packed as 10-bit planar little-endian
    /// YUV 4:2:0 (`yuv420p10le`, 3 bytes/pixel), fusing sRGB/PQ/HLG OETF + BT.709/BT.2020 Y'CbCr
    /// + 2x2 chroma decimation on GPU.
    pub fn finish_yuv420p10(mut self, picture: &Picture, yuv: YuvOutput) -> Option<Vec<u8>> {
        let bytes = self.finish_encoded(picture, Finish::Yuv420p10(yuv));
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        bytes
    }

    /// Encode `picture` with `finish`, submit all GPU commands recorded in this frame, release its
    /// transient textures/buffers back to the pool, initiate non-blocking `map_async` DMA readback,
    /// and return a [`PendingReadback`] without blocking so frame `N + 1` can be prepared and
    /// submitted while frame `N` executes and transfers.
    pub fn finish_async(mut self, picture: &Picture, finish: Finish) -> PendingReadback<'a> {
        let (buffer, layout) = self.encode_finish(picture, finish);
        for (key, target) in self.working_out.drain() {
            self.used.push((key, target));
        }
        let submission = self.submit();
        self.working.clear();
        self.working_r32.clear();
        self.sent.clear();
        self.gpu.give_back(std::mem::take(&mut self.used));
        self.gpu
            .keep_buffers(std::mem::take(&mut self.used_buffers));
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        PendingReadback {
            gpu: self.gpu,
            submission,
            buffer: Some(buffer),
            receiver,
            layout,
        }
    }

    /// Encode `picture` into a staging buffer inside this frame and immediately release `picture`
    /// back into the frame's working pool (reusing one encoded target texture across passes) so
    /// simultaneous multi-AOV passes never bloat live VRAM past the pool budget.
    pub fn queue_finish(&mut self, picture: Picture, finish: Finish) -> QueuedOutput {
        let (buffer, layout) = self.encode_finish_reused(&picture, finish);
        self.release(picture);
        QueuedOutput { buffer, layout }
    }

    /// Submit all commands recorded in this frame and read back every [`QueuedOutput`] in one
    /// submission and one device wait.
    pub fn read_queued(mut self, queued: Vec<QueuedOutput>) -> Option<Vec<Vec<u8>>> {
        if queued.is_empty() {
            return Some(Vec::new());
        }
        for (key, target) in self.working_out.drain() {
            self.used.push((key, target));
        }
        let submission = self.submit();
        self.working.clear();
        self.working_r32.clear();
        self.sent.clear();
        self.gpu.give_back(std::mem::take(&mut self.used));
        self.gpu
            .keep_buffers(std::mem::take(&mut self.used_buffers));

        let mut receivers = Vec::with_capacity(queued.len());
        for item in &queued {
            let (sender, receiver) = std::sync::mpsc::channel();
            item.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
            receivers.push(receiver);
        }
        self.gpu
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: Some(FRAME_TIMEOUT),
            })
            .ok()?;

        for receiver in receivers {
            receiver.recv_timeout(FRAME_TIMEOUT).ok()?.ok()?;
        }
        let out = {
            let mut views = Vec::with_capacity(queued.len());
            for item in &queued {
                views.push(item.buffer.slice(..).get_mapped_range().ok()?);
            }
            if queued.len() >= 2
                && queued.iter().map(|q| q.layout.total()).sum::<usize>() >= 256 * 1024
            {
                let mut out: Vec<Vec<u8>> = vec![Vec::new(); queued.len()];
                std::thread::scope(|s| {
                    for ((slot, view), item) in out.iter_mut().zip(views.iter()).zip(queued.iter())
                    {
                        let data: &[u8] = view;
                        let layout = item.layout;
                        s.spawn(move || {
                            *slot = layout.unpack(data);
                        });
                    }
                });
                out
            } else {
                views
                    .iter()
                    .zip(queued.iter())
                    .map(|(view, item)| item.layout.unpack(view))
                    .collect()
            }
        };
        let mut pool = self.gpu.pool();
        for item in queued {
            item.buffer.unmap();
            let size = item.buffer.size();
            pool.staging.entry(size).or_default().push(item.buffer);
        }
        drop(pool);
        if self.gpu.failed.load(Ordering::Relaxed) {
            return None;
        }
        Some(out)
    }

    /// Submit the frame and read `picture` back as it is, for tests of the kernels.
    pub fn read_floats(mut self, picture: &Picture) -> Option<Vec<f32>> {
        let row = align_row(picture.w * 16);
        let buffer = self.staging(u64::from(row) * u64::from(picture.h));
        self.copy_out(&picture.texture, &buffer, row, (picture.w, picture.h));
        let (w, h) = (picture.w as usize, picture.h as usize);
        let rows = self.submit_and_map(buffer, |data| {
            let mut out = Vec::with_capacity(w * h * 4);
            for line in data.chunks_exact(row as usize) {
                out.extend(
                    line[..w * 16]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                );
            }
            out
        })?;
        Some(rows)
    }

    /// Submit the frame and read `picture` back as a linear-light [`FrameBuffer`].
    pub fn read_framebuffer(self, picture: &Picture) -> Option<FrameBuffer> {
        let (w, h) = (picture.w as usize, picture.h as usize);
        let px = self.read_floats(picture)?;
        Some(FrameBuffer::from_px(w, h, px))
    }

    fn encode_finish_grey16(
        &mut self,
        picture: &Picture,
        ten_bit: bool,
    ) -> (wgpu::Buffer, UnpackLayout) {
        let gpu = self.gpu;
        let (w, h) = (picture.w, picture.h);
        let total_px = u64::from(w) * u64::from(h);
        let pairs = total_px.div_ceil(2);
        let copy_bytes = (pairs * 4).max(4);
        let dst = self.working_buffer(copy_bytes);
        let mut u_bytes = Vec::with_capacity(16);
        for v in [w, h, u32::from(ten_bit), 0u32] {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-finish-grey16-u"),
                contents: &u_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-finish-grey16"),
            layout: &gpu.finish_grey16_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&picture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
        if pairs > 0 {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-finish-grey16"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&gpu.finish_grey16);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((pairs as u32).div_ceil(64), 1, 1);
        }
        let staging = self.staging(copy_bytes);
        self.encoder
            .copy_buffer_to_buffer(&dst, 0, &staging, 0, copy_bytes);
        let total = (total_px * 2) as usize;
        (staging, UnpackLayout::Tight { total })
    }

    fn encode_finish_yuv(
        &mut self,
        picture: &Picture,
        yuv: YuvOutput,
        ten_bit: bool,
    ) -> (wgpu::Buffer, UnpackLayout) {
        let gpu = self.gpu;
        let (w, h) = (picture.w, picture.h);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let (y_row_words, c_row_words, sample_bytes): (u32, u32, usize) = if ten_bit {
            (w.div_ceil(2), cw.div_ceil(2), 2)
        } else {
            (w.div_ceil(4), cw.div_ceil(4), 1)
        };
        let u_base_word = h * y_row_words;
        let v_base_word = u_base_word + ch * c_row_words;
        let total_words = v_base_word + ch * c_row_words;
        let copy_bytes = (u64::from(total_words) * 4).max(4);
        let dst = self.working_buffer(copy_bytes);

        let (kr, kb) = yuv.matrix.kr_kb();
        let kg = 1.0 - kr - kb;
        let step = if ten_bit { 4.0f32 } else { 1.0f32 };
        let top = if ten_bit { 1023.0f32 } else { 255.0f32 };
        let (y_offset, y_scale, c_offset, c_scale) = match yuv.range {
            gauge_color::Range::Limited => (16.0 * step, 219.0 * step, 128.0 * step, 224.0 * step),
            gauge_color::Range::Full => (0.0, top, 128.0 * step, top),
        };
        let inv_2kb = 1.0 / (2.0 * (1.0 - kb));
        let inv_2kr = 1.0 / (2.0 * (1.0 - kr));
        let m_y = [y_scale * kr, y_scale * kg, y_scale * kb, y_offset];
        let m_cb = [
            -c_scale * kr * inv_2kb,
            -c_scale * kg * inv_2kb,
            c_scale * 0.5,
            c_offset,
        ];
        let m_cr = [
            c_scale * 0.5,
            -c_scale * kg * inv_2kr,
            -c_scale * kb * inv_2kr,
            c_offset,
        ];
        let (transfer_mode, hdr_spec) = match yuv.transfer {
            YuvTransfer::Srgb => (0u32, None),
            YuvTransfer::Pq => (1u32, HdrOutput::new(gauge_color::ColorSpace::Rec2100Pq)),
            YuvTransfer::Hlg => (2u32, HdrOutput::new(gauge_color::ColorSpace::Rec2100Hlg)),
            YuvTransfer::Signal => (3u32, None),
        };
        let (hdr_m, bt2020_luma, hlg_scale, hlg_gamma) = match hdr_spec {
            Some(h) => (h.to_bt2020, h.bt2020_luma, h.hlg_scale, h.hlg_gamma),
            None => ([[0.0; 3]; 3], [0.0; 3], 1.0, 1.0),
        };

        let mut u_bytes = Vec::with_capacity(160);
        for v in [
            w,
            h,
            y_row_words,
            c_row_words,
            u_base_word,
            v_base_word,
            transfer_mode,
            0u32,
        ] {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let floats = [
            m_y,
            m_cb,
            m_cr,
            [hdr_m[0][0], hdr_m[0][1], hdr_m[0][2], 0.0],
            [hdr_m[1][0], hdr_m[1][1], hdr_m[1][2], 0.0],
            [hdr_m[2][0], hdr_m[2][1], hdr_m[2][2], 0.0],
            [bt2020_luma[0], bt2020_luma[1], bt2020_luma[2], hlg_scale],
            [hlg_gamma, 0.0, 0.0, 0.0],
        ];
        for v in floats.iter().flatten() {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-finish-yuv-u"),
                contents: &u_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-finish-yuv"),
            layout: &gpu.finish_grey16_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&picture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
        if c_row_words > 0 && ch > 0 {
            let pipeline = if ten_bit {
                &gpu.finish_p010
            } else {
                &gpu.finish_yuv420
            };
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-finish-yuv"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(c_row_words.div_ceil(16), ch.div_ceil(8), 1);
        }
        let staging = self.staging(copy_bytes);
        self.encoder
            .copy_buffer_to_buffer(&dst, 0, &staging, 0, copy_bytes);

        let y_row_bytes = (y_row_words * 4) as usize;
        let c_row_bytes = (c_row_words * 4) as usize;
        let y_tight = w as usize * sample_bytes;
        let c_tight = cw as usize * sample_bytes;
        let total = y_tight * h as usize + 2 * c_tight * ch as usize;
        let layout = if y_row_bytes == y_tight && c_row_bytes == c_tight {
            UnpackLayout::Tight { total }
        } else {
            UnpackLayout::PlanarYuv {
                y_rows: h as usize,
                y_row_bytes,
                y_tight,
                c_rows: ch as usize,
                c_row_bytes,
                c_tight,
                u_offset: (u_base_word * 4) as usize,
                v_offset: (v_base_word * 4) as usize,
                total,
            }
        };
        (staging, layout)
    }

    fn encode_finish_reused(
        &mut self,
        picture: &Picture,
        finish: Finish,
    ) -> (wgpu::Buffer, UnpackLayout) {
        match finish {
            Finish::Grey16 => return self.encode_finish_grey16(picture, false),
            Finish::Grey10 => return self.encode_finish_grey16(picture, true),
            Finish::Yuv420p(yuv) => return self.encode_finish_yuv(picture, yuv, false),
            Finish::Yuv420p10(yuv) => return self.encode_finish_yuv(picture, yuv, true),
            _ => {}
        }
        let gpu = self.gpu;
        let (w, h) = (picture.w, picture.h);
        let (format, per_pixel, layout, pipeline) = match finish {
            Finish::Eight => (
                wgpu::TextureFormat::Rgba8Unorm,
                4,
                &gpu.finish_layout,
                &gpu.finish,
            ),
            Finish::Sixteen => (
                wgpu::TextureFormat::Rgba16Uint,
                8,
                &gpu.finish16_layout,
                &gpu.finish16,
            ),
            Finish::Signal => (
                wgpu::TextureFormat::Rgba16Uint,
                8,
                &gpu.finish16_layout,
                &gpu.finish_signal,
            ),
            Finish::Grey16 | Finish::Grey10 | Finish::Yuv420p(_) | Finish::Yuv420p10(_) => {
                unreachable!()
            }
        };
        let key = (
            w,
            h,
            format,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let target = self
            .working_out
            .entry(key)
            .or_insert_with(|| gpu.texture(key));
        let target_view = target.create_view(&Default::default());
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-finish"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&picture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&target_view),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-finish"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        let row = align_row(w * per_pixel);
        let buffer = self.staging(u64::from(row) * u64::from(h));
        let target = self.working_out.get(&key).expect("target present");
        self.encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let tight = (w * per_pixel) as usize;
        let total = tight * h as usize;
        let unpack = if row as usize == tight {
            UnpackLayout::Tight { total }
        } else {
            UnpackLayout::Strided {
                row: row as usize,
                tight,
                total,
            }
        };
        (buffer, unpack)
    }

    fn encode_finish(&mut self, picture: &Picture, finish: Finish) -> (wgpu::Buffer, UnpackLayout) {
        match finish {
            Finish::Grey16 => return self.encode_finish_grey16(picture, false),
            Finish::Grey10 => return self.encode_finish_grey16(picture, true),
            Finish::Yuv420p(yuv) => return self.encode_finish_yuv(picture, yuv, false),
            Finish::Yuv420p10(yuv) => return self.encode_finish_yuv(picture, yuv, true),
            _ => {}
        }
        let gpu = self.gpu;
        let (w, h) = (picture.w, picture.h);
        let (format, per_pixel, layout, pipeline) = match finish {
            Finish::Eight => (
                wgpu::TextureFormat::Rgba8Unorm,
                4,
                &gpu.finish_layout,
                &gpu.finish,
            ),
            Finish::Sixteen => (
                wgpu::TextureFormat::Rgba16Uint,
                8,
                &gpu.finish16_layout,
                &gpu.finish16,
            ),
            Finish::Signal => (
                wgpu::TextureFormat::Rgba16Uint,
                8,
                &gpu.finish16_layout,
                &gpu.finish_signal,
            ),
            Finish::Grey16 | Finish::Grey10 | Finish::Yuv420p(_) | Finish::Yuv420p10(_) => {
                unreachable!()
            }
        };
        let key = (
            w,
            h,
            format,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let target = gpu.texture(key);
        let target_view = target.create_view(&Default::default());
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-finish"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&picture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&target_view),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-finish"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        let row = align_row(w * per_pixel);
        let buffer = self.staging(u64::from(row) * u64::from(h));
        self.copy_out(&target, &buffer, row, (w, h));
        self.used.push((key, target));
        let tight = (w * per_pixel) as usize;
        let total = tight * h as usize;
        let unpack = if row as usize == tight {
            UnpackLayout::Tight { total }
        } else {
            UnpackLayout::Strided {
                row: row as usize,
                tight,
                total,
            }
        };
        (buffer, unpack)
    }

    fn finish_encoded(&mut self, picture: &Picture, finish: Finish) -> Option<Vec<u8>> {
        let (buffer, layout) = self.encode_finish(picture, finish);
        self.submit_and_map(buffer, |data| layout.unpack(data))
    }

    fn staging(&self, size: u64) -> wgpu::Buffer {
        if let Some(buffer) = self.gpu.pool().staging.get_mut(&size).and_then(Vec::pop) {
            return buffer;
        }
        self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn copy_out(
        &mut self,
        texture: &wgpu::Texture,
        buffer: &wgpu::Buffer,
        row: u32,
        (w, h): (u32, u32),
    ) {
        self.encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Submit what was recorded, give the frame's textures back, wait, and read `buffer`.
    fn submit_and_map<T>(
        &mut self,
        buffer: wgpu::Buffer,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Option<T> {
        let submission = self.submit();
        self.working.clear();
        self.working_r32.clear();
        // Its textures are others' to write from here on.
        self.sent.clear();
        self.gpu.give_back(std::mem::take(&mut self.used));
        self.gpu
            .keep_buffers(std::mem::take(&mut self.used_buffers));
        self.wait_and_read(submission, buffer, read)
    }

    /// Run what was recorded so far, and wait to read `buffer`, with the frame going on after it: its
    /// pictures are still in use, so its textures stay its own.
    fn read_midway<T>(&mut self, buffer: wgpu::Buffer, read: impl FnOnce(&[u8]) -> T) -> Option<T> {
        let submission = self.submit();
        self.wait_and_read(submission, buffer, read)
    }

    fn submit(&mut self) -> Option<wgpu::SubmissionIndex> {
        let encoder = std::mem::replace(
            &mut self.encoder,
            self.gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-unused"),
                }),
        );
        let submission = self.gpu.queue.submit([encoder.finish()]);
        // What it made is in the queue now, ahead of whatever reads it from here on.
        let mut kept = self.gpu.kept();
        for (key, bytes, distance) in self.fields_to_keep.drain(..) {
            if kept.get(&key).is_none() {
                kept.put(&key, bytes, Kept::Distance(distance));
            }
        }
        for (key, bytes, picture) in self.pictures_to_keep.drain(..) {
            if kept.get(&key).is_none() {
                kept.put(&key, bytes, Kept::Picture(picture));
            }
        }
        submission
    }

    fn wait_and_read<T>(
        &mut self,
        submission: Option<wgpu::SubmissionIndex>,
        buffer: wgpu::Buffer,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Option<T> {
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            // The receiver is gone only once the wait below has given up on the buffer.
            let _ = sender.send(result);
        });
        self.gpu
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: Some(FRAME_TIMEOUT),
            })
            .ok()?;
        receiver.recv_timeout(FRAME_TIMEOUT).ok()?.ok()?;
        let out = {
            let data = slice.get_mapped_range().ok()?;
            read(&data)
        };
        buffer.unmap();
        let size = buffer.size();
        self.gpu
            .pool()
            .staging
            .entry(size)
            .or_default()
            .push(buffer);
        Some(out)
    }
}

/// The bytes a row of a texture takes in a buffer.
fn align_row(bytes: u32) -> u32 {
    bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

/// OETF applied inside fused GPU YUV finish kernels (`finish_yuv420.wgsl` / `finish_p010.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YuvTransfer {
    /// Linear Rec.709 RGB -> sRGB OETF -> Y'CbCr.
    Srgb,
    /// Linear Rec.709 working RGB -> BT.2020 gamut + SMPTE ST 2084 PQ OETF -> Y'CbCr.
    Pq,
    /// Linear Rec.709 working RGB -> BT.2020 gamut + ARIB STD-B67 HLG OETF -> Y'CbCr.
    Hlg,
    /// Input texture already holds `[0, 1]` OETF-encoded signal -> Y'CbCr directly.
    Signal,
}

/// Color matrix, signal range, and OETF for direct GPU planar YUV packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct YuvOutput {
    pub matrix: gauge_color::Matrix,
    pub range: gauge_color::Range,
    pub transfer: YuvTransfer,
}

impl YuvOutput {
    /// Standard SDR delivery: sRGB OETF into BT.709 limited (TV) range.
    pub const BT709_LIMITED: Self = Self {
        matrix: gauge_color::Matrix::Bt709,
        range: gauge_color::Range::Limited,
        transfer: YuvTransfer::Srgb,
    };

    /// HDR10 PQ delivery: fused BT.709->BT.2020 + PQ OETF into BT.2020 NCL limited range.
    pub const BT2020_PQ_LIMITED: Self = Self {
        matrix: gauge_color::Matrix::Bt2020Ncl,
        range: gauge_color::Range::Limited,
        transfer: YuvTransfer::Pq,
    };

    /// HDR HLG delivery: fused BT.709->BT.2020 + HLG OETF into BT.2020 NCL limited range.
    pub const BT2020_HLG_LIMITED: Self = Self {
        matrix: gauge_color::Matrix::Bt2020Ncl,
        range: gauge_color::Range::Limited,
        transfer: YuvTransfer::Hlg,
    };
}

/// How a finished picture comes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// 8-bit sRGB.
    Eight,
    /// 16-bit sRGB.
    Sixteen,
    /// 16 bits of what it already holds.
    Signal,
    /// 16-bit single-channel sRGB grey (`r` channel, 2 bytes/pixel).
    Grey16,
    /// 10-bit rounded single-channel sRGB grey in 16-bit little-endian slots (2 bytes/pixel).
    Grey10,
    /// 8-bit planar YUV 4:2:0 (`yuv420p`, 1.5 bytes/pixel).
    Yuv420p(YuvOutput),
    /// 10-bit planar little-endian YUV 4:2:0 (`yuv420p10le`, 3 bytes/pixel).
    Yuv420p10(YuvOutput),
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_draw::blend::{composite_placed, composite_smeared};

    /// A picture of premultiplied colors, varied over its pixels, with partial transparency.
    fn test_picture(w: usize, h: usize, seed: f32) -> Image {
        let mut image = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w as f32;
                let v = y as f32 / h as f32;
                let a = if (x / 7 + y / 5) % 3 == 0 { 0.5 } else { 1.0 };
                let color = [
                    (u + seed).fract() * a,
                    v * a,
                    ((u + v) * 0.5 + seed * 0.3).fract() * a,
                    a,
                ];
                image.px[(y * w + x) * 4..][..4].copy_from_slice(&color);
            }
        }
        image
    }

    fn assert_close(gpu: &[f32], cpu: &[f32], tolerance: f32, what: &str) {
        assert_eq!(gpu.len(), cpu.len(), "{what}");
        let mut worst = 0.0f32;
        for (g, c) in gpu.iter().zip(cpu) {
            worst = worst.max((g - c).abs());
        }
        assert!(worst <= tolerance, "{what}: differs by {worst}");
    }

    #[test]
    fn every_kernel_here_is_written_out_for_opencl() {
        let by_depth = depth::by_depth_source();
        let plain = depth::depth_source();
        let baked = depth::baked_depth_source();
        let extended = depth::extended_depth_source();
        let vis = depth::vis_raster_source();
        let masked = depth::masked_vis_raster_source();
        let guide = depth::raster_guide_source();
        let emit = depth::vis_emit_source();
        assert_ne!(baked, plain, "nothing turns the baked specular on");
        assert_ne!(extended, baked, "nothing turns extended materials on");
        assert_ne!(masked, vis, "nothing turns alpha masks on");
        for (name, source) in [
            ("picture", include_str!("picture.wgsl")),
            ("smear", include_str!("smear.wgsl")),
            ("input", include_str!("input.wgsl")),
            ("finish", include_str!("finish.wgsl")),
            ("finish16", include_str!("finish16.wgsl")),
            ("finish_signal", include_str!("finish_signal.wgsl")),
            ("finish_grey16", include_str!("finish_grey16.wgsl")),
            ("finish_yuv420", include_str!("finish_yuv420.wgsl")),
            ("finish_p010", include_str!("finish_p010.wgsl")),
            ("planes", include_str!("planes.wgsl")),
            ("output", include_str!("output.wgsl")),
            ("depth", plain.as_str()),
            ("depth, baked specular", baked.as_str()),
            ("depth, extended materials", extended.as_str()),
            ("raster_bin", include_str!("raster_bin.wgsl")),
            ("vis_raster", vis.as_str()),
            ("vis_raster, alpha masks", masked.as_str()),
            ("raster_guide", guide.as_str()),
            ("vis_emit", emit.as_str()),
            ("depth_prep", include_str!("depth_prep.wgsl")),
            ("by_depth", by_depth.as_str()),
            ("distance", include_str!("distance.wgsl")),
            ("focus", include_str!("focus.wgsl")),
            ("pass", include_str!("pass.wgsl")),
            ("mask", include_str!("mask.wgsl")),
            ("flow", include_str!("flow.wgsl")),
            ("flow_splat", include_str!("flow_splat.wgsl")),
            ("motion_shape", include_str!("motion_shape.wgsl")),
            ("motion_particles", include_str!("motion_particles.wgsl")),
            ("motion_sound", include_str!("motion_sound.wgsl")),
            ("flow_metrics", include_str!("flow_metrics.wgsl")),
            ("pyramid", include_str!("pyramid.wgsl")),
            ("volume", volume::VOLUME_WGSL),
            ("fluid", fluid::FLUID_WGSL),
            ("mpm", mpm::MPM_WGSL),
            ("vbd", vbd::VBD_WGSL),
            ("cascade", cascade::CASCADE_WGSL),
        ] {
            let kernels = written_for_opencl(source).unwrap_or_else(|why| panic!("{name}: {why}"));
            assert!(kernels > 0, "{name} has no kernel");
        }
    }

    /// Triangles as `Frame::bin_meshes` takes them, 24 floats each, on a canvas `w` by `h`: many
    /// under the widest tile across and some over much of the canvas, at depths that cross.
    fn scattered_triangles(w: u32, h: u32) -> Vec<f32> {
        let mut state = 0x2545_f491u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let (sub_w, sub_h) = ((w * 2) as f32, (h * 2) as f32);
        let mut tris = Vec::new();
        for number in 0..2_400u32 {
            let reach = if number % 100 == 0 { 1.5 * sub_h } else { 24.0 };
            let (x, y) = (next() * sub_w, next() * sub_h);
            let mut corners = [0; 3].map(|_| {
                (
                    (x + (next() - 0.5) * reach).round() * 0.5 + 0.25,
                    (y + (next() - 0.5) * reach).round() * 0.5 + 0.25,
                    0.2 + next(),
                )
            });
            let area = |[a, b, c]: [(f32, f32, f32); 3]| {
                (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
            };
            if area(corners) < 0.0 {
                corners.swap(1, 2);
            }
            let [a, b, c] = corners;
            let owns = |p: (f32, f32, f32), q: (f32, f32, f32)| {
                let (dx, dy) = (q.0 - p.0, q.1 - p.1);
                u32::from(dy < 0.0 || (dy == 0.0 && dx > 0.0))
            };
            for corner in corners {
                tris.extend([corner.0, corner.1, corner.2]);
            }
            tris.extend([0.0, 0.0, -1.0].repeat(3));
            tris.extend([next(), next(), next()]);
            tris.push(((number % 4) << 1) as f32);
            tris.push(area(corners));
            tris.push((owns(b, c) | owns(c, a) << 1 | owns(a, b) << 2) as f32);
        }
        tris
    }

    /// Every tile of `1 << shift` pixels the box of each of `tris`, `stride` floats each, may
    /// touch on a canvas `w` by `h`, and one more each way: enough for `Frame::bin_meshes`.
    fn tile_nodes(tris: &[f32], stride: u32, (w, h): (u32, u32), shift: u32) -> u32 {
        tris.chunks_exact(stride as usize)
            .map(|tri| {
                let tiles = |at: usize, most: u32| {
                    let along = [tri[at], tri[at + 3], tri[at + 6]];
                    let tile = |v: f32| (v.clamp(0.0, (most * 2) as f32) as u32) >> (shift + 1);
                    let least = along.iter().fold(f32::MAX, |a, b| a.min(*b));
                    let last = along.iter().fold(f32::MIN, |a, b| a.max(*b));
                    tile(last) - tile(least) + 2
                };
                tiles(0, w) * tiles(1, h)
            })
            .sum()
    }

    /// A camera looking along `+z` at a canvas `w` by `h`, in an ambient light.
    fn ambient_seen(w: u32, h: u32) -> depth::Seen {
        depth::Seen {
            right: [1.0, 0.0, 0.0],
            down: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
            focal: h as f32,
            center: [w as f32 / 2.0, h as f32 / 2.0],
            near: 0.01,
            lights: vec![depth::Light {
                kind: depth::LightKind::Ambient,
                place: [0.0; 3],
                color: [0.7; 3],
                shadow: 0.0,
                wide: 0.0,
            }],
            spiral: vec![[0.0; 2]; 32],
            share: 0.0,
            materials: vec![[1.0, 0.0, 0.0, 0.0]; 4],
            sh_lights: Vec::new(),
            spot_lights: Vec::new(),
        }
    }

    const FOUR_IDS: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];

    /// Whether a GPU's visibility buffer `got` of a canvas `w` wide is the CPU's `cpu`, as near
    /// as a GPU's arithmetic lets it be: it may fuse multiplies and adds that the CPU rounds
    /// apart, and divide to 2.5 ULP, so a subsample right on an edge, or right on the cutoff of a
    /// masked part's alpha, may fall to the other side. A thousandth of them may differ, each where
    /// the CPU's buffer sees another triangle next to it; a wrong triangle, tie or mask is seen
    /// across whole triangles.
    fn assert_visibility_agrees(got: &[u32], cpu: &[u32], w: usize, what: &str) {
        assert_eq!(got.len(), cpu.len());
        let h = cpu.len() / (w * 4);
        let at = |sx: usize, sy: usize| ((sy / 2) * w + sx / 2) * 4 + (sy % 2) * 2 + sx % 2;
        let mut differ = 0;
        for sy in 0..h * 2 {
            for sx in 0..w * 2 {
                let here = at(sx, sy);
                if got[here] == cpu[here] {
                    continue;
                }
                differ += 1;
                let edge = [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().any(|(dx, dy)| {
                    let (nx, ny) = (sx as i64 + dx, sy as i64 + dy);
                    (0..(w * 2) as i64).contains(&nx)
                        && (0..(h * 2) as i64).contains(&ny)
                        && cpu[at(nx as usize, ny as usize)] != cpu[here]
                });
                assert!(
                    edge,
                    "{what}: subsample {sx} {sy} sees {} where the CPU sees {}, off any edge",
                    got[here], cpu[here]
                );
            }
        }
        assert!(
            differ <= cpu.len() / 1000,
            "{what}: {differ} subsamples of {} differ from the CPU's",
            cpu.len()
        );
    }

    /// Whether a GPU's AOVs `got` are the CPU's `cpu` of the same visibility buffer, as near as a
    /// GPU's arithmetic lets them be (see [`assert_visibility_agrees`]): which surface each pixel
    /// stands for, its numbers and flags exactly, but at a thousandth of the pixels, where two
    /// of its subsamples are as near to the ULP; and every number of that surface to within a
    /// hundred-thousandth of its size, motion of the canvas's width. A wrong triangle, space or
    /// sign is out by far more.
    fn assert_surfaces_agree(
        got: &gauge_raster::zbuf::SurfaceAovs,
        cpu: &gauge_raster::zbuf::SurfaceAovs,
    ) {
        assert_eq!((got.w, got.h), (cpu.w, cpu.h));
        let near = |g: f32, c: f32, size: f32| (g - c).abs() <= 1e-5 * size.max(c.abs());
        let mut picked_otherwise = 0;
        for y in 0..cpu.h {
            for x in 0..cpu.w {
                let (g, c) = (got.at(x, y), cpu.at(x, y));
                assert_eq!(g.covered, c.covered, "at {x} {y}");
                let which = |p: &gauge_raster::zbuf::SurfacePixel| {
                    (
                        p.triangle,
                        p.sample,
                        p.entity,
                        p.primitive,
                        p.motion.is_some(),
                        p.canonical.is_some(),
                    )
                };
                if which(&g) != which(&c) {
                    picked_otherwise += 1;
                    continue;
                }
                let floats = |p: &gauge_raster::zbuf::SurfacePixel| {
                    let motion = p.motion.unwrap_or_default();
                    let rest = p.canonical.unwrap_or_default();
                    [
                        p.depth,
                        p.normal[0],
                        p.normal[1],
                        p.normal[2],
                        motion[0],
                        motion[1],
                        p.world[0],
                        p.world[1],
                        p.world[2],
                        rest[0],
                        rest[1],
                        rest[2],
                    ]
                };
                for (k, (gv, cv)) in floats(&g).into_iter().zip(floats(&c)).enumerate() {
                    let size = if (4..6).contains(&k) {
                        cpu.w as f32
                    } else {
                        1.0
                    };
                    assert!(
                        near(gv, cv, size),
                        "at {x} {y}, number {k} is {gv} on the GPU, {cv} on the CPU"
                    );
                }
            }
        }
        assert!(
            picked_otherwise <= cpu.w * cpu.h / 1000,
            "{picked_otherwise} pixels stand for other surfaces than the CPU's"
        );
    }

    #[test]
    fn triangles_binned_into_tiles_of_any_width_draw_the_same_picture() {
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        // Neither way a whole number of the widest tiles.
        let (w, h) = (212u32, 124u32);
        let tris = scattered_triangles(w, h);
        let seen = ambient_seen(w, h);
        let ids = FOUR_IDS;
        let drawn = depth::RASTER_TILE_SHIFTS.map(|shift| {
            let nodes = tile_nodes(&tris, depth::RASTER_STRIDE, (w, h), shift);
            // The lit picture, then the ids guide: a frame is read back once.
            let mut both = Vec::new();
            for lit in [true, false] {
                let mut frame = gpu.frame();
                let binned = frame
                    .bin_meshes(
                        &tris,
                        depth::RASTER_STRIDE,
                        (w, h),
                        (shift, nodes),
                        None,
                        &[],
                    )
                    .expect("binned");
                let picture = if lit {
                    let scene = frame.depth_scene(&seen, &[], &[], &[]).expect("a scene");
                    frame.raster_lit(&binned, &scene, None).expect("lit")
                } else {
                    let mode = depth::GuideMode::Ids { hard: true };
                    frame
                        .raster_guide(&binned, &seen, mode, &ids, None)
                        .expect("a guide")
                };
                both.extend(frame.read_floats(&picture).expect("read back"));
            }
            both
        });
        let covered = drawn[0]
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0.0)
            .count();
        assert!(
            covered > (w * h / 2) as usize,
            "the triangles cover a quarter of each picture and more, not {covered} pixels of the two"
        );
        for (shift, picture) in depth::RASTER_TILE_SHIFTS.iter().zip(&drawn).skip(1) {
            assert!(
                picture == &drawn[0],
                "tiles {} pixels wide draw another picture than tiles 16 wide",
                1 << shift
            );
        }
    }

    #[test]
    fn spot_light_cone_attenuates_outside_outer_angle() {
        let Some(gpu) = shared() else {
            eprintln!("no GPU: skipping spot light shader test");
            return;
        };
        let (w, h) = (64u32, 64u32);
        let (sub_w, sub_h) = ((w * 2) as f32, (h * 2) as f32);
        // Full-screen white quad facing the camera (-Z normal) at depth 100 px (RASTER_STRIDE stores 1/z).
        let inv_z = 1.0 / 100.0f32;
        let owns = |p: [f32; 2], q: [f32; 2]| {
            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
            u32::from(dy < 0.0 || (dy == 0.0 && dx > 0.0))
        };
        let tri = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> [f32; 24] {
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            let edge = (owns(b, c) | (owns(c, a) << 1) | (owns(a, b) << 2)) as f32;
            [
                a[0], a[1], inv_z, b[0], b[1], inv_z, c[0], c[1],
                inv_z, // 3 vertices (2x subpixel + 1/z)
                0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, // 3 normals
                1.0, 1.0, 1.0, // albedo RGB
                0.0, area, edge, // clip_id<<1, signed 2x area, top-left edge flags
            ]
        };
        let mut tris = Vec::new();
        tris.extend_from_slice(&tri([0.0, 0.0], [sub_w, 0.0], [sub_w, sub_h]));
        tris.extend_from_slice(&tri([0.0, 0.0], [sub_w, sub_h], [0.0, sub_h]));
        let shift = depth::RASTER_TILE_SHIFTS[0];
        let nodes = tile_nodes(&tris, depth::RASTER_STRIDE, (w, h), shift);

        let render_with_aim = |aim: [f32; 3]| -> f32 {
            let mut seen = ambient_seen(w, h);
            seen.lights = vec![
                depth::Light {
                    kind: depth::LightKind::Ambient,
                    place: [0.0; 3],
                    color: [0.05; 3],
                    shadow: 0.0,
                    wide: 0.0,
                },
                depth::Light {
                    kind: depth::LightKind::Spot,
                    place: [0.0, 0.0, 20.0],
                    color: [1.0, 1.0, 1.0],
                    shadow: 0.0,
                    wide: 0.0,
                },
            ];
            let cos_in = (10.0f32).to_radians().cos();
            let cos_out = (18.0f32).to_radians().cos();
            seen.spot_lights = vec![(1, [aim[0], aim[1], aim[2], cos_in, cos_out])];
            let mut frame = gpu.frame();
            let binned = frame
                .bin_meshes(
                    &tris,
                    depth::RASTER_STRIDE,
                    (w, h),
                    (shift, nodes),
                    None,
                    &[],
                )
                .expect("binned");
            let scene = frame.depth_scene(&seen, &[], &[], &[]).expect("scene");
            let pic = frame.raster_lit(&binned, &scene, None).expect("lit");
            let px = frame.read_floats(&pic).expect("read");
            let center = ((h / 2) * w + (w / 2)) as usize * 4;
            px[center]
        };

        let aimed_straight = render_with_aim([0.0, 0.0, 1.0]);
        let aimed_away = render_with_aim([1.0, 0.0, 0.0]);
        assert!(
            aimed_straight > aimed_away + 0.5,
            "GPU LightKind::Spot must strongly brighten inside cone vs outside outer angle: straight={aimed_straight}, away={aimed_away}"
        );
    }

    #[test]
    fn every_pass_reads_one_visibility_buffer_that_the_cpu_makes_the_same() {
        use gauge_raster::zbuf::{self, RasterTris};
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        let (w, h) = (212u32, 124u32);
        let stride = depth::RASTER_ALBEDO_STRIDE;
        // Every third triangle is of a part with `alphaMode=MASK` whose picture's alpha is a
        // checker of opaque and nearly clear, laid over it many times.
        let mut tris = Vec::new();
        for (number, tri) in scattered_triangles(w, h)
            .as_chunks::<24>()
            .0
            .iter()
            .enumerate()
        {
            let mut tri = *tri;
            if number % 3 == 0 {
                (tri[18], tri[19]) = (1.0, 0.0);
                tri[21] += 1.0;
                tri[23] += 16.0;
            }
            tris.extend(tri);
            tris.extend([1.0; 9]);
            tris.extend([0, 1, 3, 4, 6, 7].map(|at| tri[at] * 0.05));
            tris.push(0.0);
        }
        // Every fifth again, after all: as near everywhere, so only the tie picks between them.
        let twins: Vec<f32> = tris
            .chunks_exact(stride as usize)
            .step_by(5)
            .flatten()
            .copied()
            .collect();
        tris.extend(twins);
        let mut atlas = vec![4, 4, 4, 0];
        for y in 0..4u32 {
            for x in 0..4u32 {
                let alpha = if (x + y) % 2 == 0 { 255 } else { 40 };
                atlas.push(0x00ff_ffff | alpha << 24);
            }
        }
        let mut masked = [0.0; depth::RASTER_MATERIAL_FLOATS];
        (masked[0], masked[2], masked[7], masked[15], masked[16]) = (0.5, 0.1, 4.0, 1.0, 0.5);
        let materials = [masked];
        let seen_by_cpu = |materials: &[f32]| {
            let raster = RasterTris {
                tris: &tris,
                stride: stride as usize,
                materials,
                textures: &atlas,
            };
            zbuf::visibility(&raster, (w as usize, h as usize))
        };
        let cpu = seen_by_cpu(&masked);
        let mut opaque = masked;
        opaque[7] = 0.0;
        let unmasked = seen_by_cpu(&opaque);
        assert!(cpu != unmasked, "the mask cuts nothing");
        // A quarter of the subsamples and more see a triangle.
        assert!(cpu.iter().filter(|t| **t != zbuf::VIS_EMPTY).count() > (w * h) as usize);
        let seen = ambient_seen(w, h);
        let camera = zbuf::SurfaceCamera {
            right: seen.right,
            down: seen.down,
            forward: seen.forward,
            focal: seen.focal,
            center: seen.center,
            eye: [0.0; 3],
            height: h as f32,
            next: None,
        };
        for shift in depth::RASTER_TILE_SHIFTS {
            let nodes = tile_nodes(&tris, stride, (w, h), shift);
            let mut frame = gpu.frame();
            let binned = frame
                .bin_meshes(
                    &tris,
                    stride,
                    (w, h),
                    (shift, nodes),
                    Some((&atlas, 0)),
                    &materials,
                )
                .expect("binned");
            let scene = frame.depth_scene(&seen, &[], &[], &[]).expect("a scene");
            frame.raster_lit(&binned, &scene, None).expect("lit");
            let mode = depth::GuideMode::Ids { hard: true };
            frame
                .raster_guide(&binned, &seen, mode, &FOUR_IDS, None)
                .expect("a guide");
            frame
                .raster_guide(&binned, &seen, depth::GuideMode::Normals, &[], None)
                .expect("a guide");
            frame.vis_emit_aovs(&binned, None, &camera).expect("AOVs");
            assert_eq!(
                binned.tile_walks(),
                1,
                "the tiles are walked once for every pass"
            );
            let vis = frame.read_visibility(&binned).expect("read back");
            assert_eq!(binned.tile_walks(), 1);
            assert_visibility_agrees(
                &vis,
                &cpu,
                w as usize,
                &format!("tiles {} wide", 1 << shift),
            );
        }
    }

    #[test]
    fn surface_aovs_are_the_cpu_s_and_each_lands_on_its_own_subsample() {
        use gauge_raster::zbuf::{self, NextCamera, RasterTris, SurfaceCamera};
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        let (w, h) = (212u32, 124u32);
        let (focal, center) = (h as f32, [w as f32 / 2.0, h as f32 / 2.0]);
        let stride = depth::RASTER_MOTION_STRIDE;
        // Each corner a frame on, as that camera sees it: 3 pixels right, 2 up, and a tenth
        // farther; and at rest, somewhere of its own, but every seventh, of a mesh with no rest.
        let (mut tris, mut canonical) = (Vec::new(), Vec::new());
        for (number, tri) in scattered_triangles(w, h)
            .as_chunks::<24>()
            .0
            .iter()
            .enumerate()
        {
            tris.extend(tri);
            for k in 0..3 {
                let ahead = 1.0 / tri[3 * k + 2];
                let across = (tri[3 * k] * 0.5 - center[0] + 3.0) * ahead / focal;
                let down = (tri[3 * k + 1] * 0.5 - center[1] - 2.0) * ahead / focal;
                tris.extend([across, down, ahead * 1.1]);
                canonical.extend([tri[3 * k] * 0.01, tri[3 * k + 1] * 0.01, number as f32]);
            }
            tris.extend([0.0; 3]);
            let rest = if number % 7 == 3 {
                zbuf::CANON_REST_UNKNOWN
            } else {
                0
            };
            canonical.push(f32::from_bits(number as u32 | rest));
        }
        let (sin, cos) = 0.3f32.sin_cos();
        let camera = SurfaceCamera {
            right: [cos, 0.0, -sin],
            down: [0.0, 1.0, 0.0],
            forward: [sin, 0.0, cos],
            focal,
            center,
            eye: [0.1, -0.2, 0.5],
            height: h as f32,
            next: Some(NextCamera {
                focal: focal * 1.05,
                center: [center[0] + 1.5, center[1] - 0.5],
                near: 0.01,
            }),
        };
        let shift = depth::RASTER_TILE_SHIFTS[0];
        let binned_on = |frame: &mut Frame| {
            frame
                .bin_meshes(
                    &tris,
                    stride,
                    (w, h),
                    (shift, tile_nodes(&tris, stride, (w, h), shift)),
                    None,
                    &[],
                )
                .expect("binned")
        };
        let mut frame = gpu.frame();
        let binned = binned_on(&mut frame);
        let aovs = frame
            .vis_emit_aovs(&binned, Some(&canonical), &camera)
            .expect("AOVs");
        let got = frame.read_surface_aovs(&aovs).expect("read back");
        // The visibility buffer they were made of, again: the same triangles make the same one.
        let mut frame = gpu.frame();
        let binned = binned_on(&mut frame);
        let vis = frame.read_visibility(&binned).expect("read back");
        let raster = RasterTris {
            tris: &tris,
            stride: stride as usize,
            materials: &[],
            textures: &[],
        };
        let size = (w as usize, h as usize);
        assert_visibility_agrees(&vis, &zbuf::visibility(&raster, size), size.0, "unmasked");
        let cpu = zbuf::surface_aovs(&raster, Some(&canonical), &vis, size, &camera);
        assert_surfaces_agree(&got, &cpu);
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut covered = 0;
        for y in 0..size.1 {
            for x in 0..size.0 {
                let pixel = got.at(x, y);
                let seen = &vis[(y * size.0 + x) * 4..][..4];
                let mask = (0..4)
                    .filter(|s| seen[*s] != zbuf::VIS_EMPTY)
                    .fold(0, |m, s| m | 1 << s);
                assert_eq!(pixel.covered, mask);
                let Some(triangle) = pixel.triangle else {
                    assert_eq!(
                        (pixel.depth, pixel.entity, pixel.primitive),
                        (0.0, None, None)
                    );
                    continue;
                };
                covered += 1;
                let s = usize::from(pixel.sample);
                assert_eq!(triangle, seen[s], "it is the visibility buffer's triangle");
                let tag = tris[triangle as usize * stride as usize + 21] as u32;
                assert_eq!(pixel.entity, Some(tag >> 1));
                assert_eq!(pixel.primitive, Some(triangle));
                assert!(pixel.motion.is_some());
                assert_eq!(pixel.canonical.is_some(), triangle % 7 != 3);
                // The world place is where its subsample looks, as far ahead as its depth.
                let from = [0, 1, 2].map(|k| (pixel.world[k] - camera.eye[k]) * camera.height);
                let ahead = dot(from, camera.forward);
                assert!(
                    (ahead / camera.height - pixel.depth).abs() < 1e-5,
                    "{pixel:?}"
                );
                let onto = [camera.right, camera.down].map(|way| dot(from, way) * focal / ahead);
                let sub = [
                    x as f32 + 0.25 + 0.5 * (s & 1) as f32,
                    y as f32 + 0.25 + 0.5 * (s >> 1) as f32,
                ];
                for k in 0..2 {
                    assert!(
                        (center[k] + onto[k] - sub[k]).abs() < 0.01,
                        "{pixel:?} at {x} {y}"
                    );
                }
            }
        }
        assert!(covered > (w * h / 4) as usize, "{covered} pixels covered");
    }

    #[test]
    fn a_frame_too_big_for_a_binding_is_drawn_in_bands_to_the_same_bits() {
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        // 64 by 80 pixels: a visibility buffer of 80 KiB and AOVs of 320 KiB, with bindings of
        // 64 KiB made here. Each takes bands: the visibility buffer one of 64 rows and one of 16,
        // the AOVs five of 16.
        let (w, h) = (64u32, 80u32);
        let stride = depth::RASTER_MOTION_STRIDE;
        let mut tris = Vec::new();
        for tri in scattered_triangles(w, h).as_chunks::<24>().0 {
            tris.extend(tri);
            tris.extend([0, 1, 2, 3, 4, 5, 6, 7, 8].map(|at| tri[at] * 0.9 + 1.0));
            tris.extend([0.0; 3]);
        }
        let seen = ambient_seen(w, h);
        let camera = gauge_raster::zbuf::SurfaceCamera {
            right: seen.right,
            down: seen.down,
            forward: seen.forward,
            focal: seen.focal,
            center: seen.center,
            eye: [0.0; 3],
            height: h as f32,
            next: Some(gauge_raster::zbuf::NextCamera {
                focal: seen.focal,
                center: seen.center,
                near: 0.01,
            }),
        };
        let shift = depth::RASTER_TILE_SHIFTS[0];
        let nodes = tile_nodes(&tris, stride, (w, h), shift);
        let drawn = |binding: Option<u64>| {
            depth::BAND_BYTES.with(|bytes| bytes.set(binding));
            type Pass<'a> = &'a dyn Fn(Frame, &depth::BinnedMeshes) -> Vec<u32>;
            let passes: [Pass; 5] = [
                &|mut frame, binned| {
                    let scene = frame.depth_scene(&seen, &[], &[], &[]).expect("a scene");
                    let lit = frame.raster_lit(binned, &scene, None).expect("lit");
                    let floats = frame.read_floats(&lit).expect("read back");
                    floats.iter().map(|v| v.to_bits()).collect()
                },
                &|mut frame, binned| {
                    let mode = depth::GuideMode::Ids { hard: true };
                    let ids = frame
                        .raster_guide(binned, &seen, mode, &FOUR_IDS, None)
                        .expect("a guide");
                    let floats = frame.read_floats(&ids).expect("read back");
                    floats.iter().map(|v| v.to_bits()).collect()
                },
                &|mut frame, binned| {
                    let mode = depth::GuideMode::Motion {
                        next_focal: seen.focal,
                        next_center: seen.center,
                        next_near: 0.01,
                        most_motion: 8.0,
                    };
                    let motion = frame
                        .raster_guide(binned, &seen, mode, &[], None)
                        .expect("a guide");
                    let floats = frame.read_floats(&motion).expect("read back");
                    floats.iter().map(|v| v.to_bits()).collect()
                },
                &|mut frame, binned| {
                    let aovs = frame.vis_emit_aovs(binned, None, &camera).expect("AOVs");
                    frame.read_surface_aovs(&aovs).expect("read back").words
                },
                &|frame, binned| frame.read_visibility(binned).expect("read back"),
            ];
            let words = passes.map(|pass| {
                let mut frame = gpu.frame();
                let binned = frame
                    .bin_meshes(&tris, stride, (w, h), (shift, nodes), None, &[])
                    .expect("binned");
                pass(frame, &binned)
            });
            depth::BAND_BYTES.with(|bytes| bytes.set(None));
            words
        };
        let whole = drawn(None);
        let banded = drawn(Some(64 << 10));
        assert!(
            whole[4].iter().filter(|t| **t != u32::MAX).count() > (w * h) as usize,
            "a quarter of the subsamples and more see a triangle"
        );
        for (pass, (whole, banded)) in ["lit", "ids", "motion", "AOVs", "visibility"]
            .iter()
            .zip(whole.iter().zip(&banded))
        {
            assert!(whole == banded, "the {pass} pass in bands is another");
        }
        // Not even 16 rows of AOVs in a binding: the GPU says no, and the CPU draws them.
        depth::BAND_BYTES.with(|bytes| bytes.set(Some(u64::from(w) * 64 * 15)));
        let mut frame = gpu.frame();
        let binned = frame
            .bin_meshes(&tris, stride, (w, h), (shift, nodes), None, &[])
            .expect("binned");
        assert!(frame.vis_emit_aovs(&binned, None, &camera).is_none());
        depth::BAND_BYTES.with(|bytes| bytes.set(None));
    }

    #[test]
    fn a_gpu_known_to_be_there_is_opened() {
        // A Mac has Metal, and a driver on the CPU that is asked for by name has to be installed.
        // Only there is it known that a device opens and carries the copy it is tried with: one
        // turned down for no reason would leave every other test here with nothing to compare.
        let known = match std::env::var_os("GAUGE_GPU") {
            None => cfg!(target_os = "macos"),
            Some(asked) => asked == "software",
        };
        if known {
            assert!(shared().is_some(), "no device where one is known to be");
        }
    }

    #[test]
    fn every_blend_mode_placed_matches_the_cpu() {
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        let (cw, ch) = (96, 64);
        let source = test_picture(48, 32, 0.25);
        let backdrop = test_picture(cw, ch, 0.6);
        let placements = [
            (Affine::IDENTITY, "unmoved"),
            (Affine::translate(10.5, 7.25), "moved"),
            (
                Affine::motion(
                    gauge_draw::Vec2::new(40.0, 30.0),
                    gauge_draw::Vec2::new(1.3, 0.9),
                    17.0,
                    gauge_draw::Vec2::new(24.0, 16.0),
                ),
                "turned",
            ),
        ];
        let rect = Rect::new(2.0, 1.5, 40.0, 28.0);
        for (m, how) in &placements {
            for mode in Blend::ALL {
                let mut cpu = backdrop.clone();
                composite_placed(&mut cpu, &source, m, rect, 0.8, mode);
                let mut frame = gpu.frame();
                let canvas = frame.image(&backdrop);
                let layer = frame.image(&source);
                let out = frame.composite(canvas, &layer, m, rect, 0.8, mode);
                let floats = frame.read_floats(&out).expect("read back");
                // Blend modes through pow differ in the last bits; a step of a byte is 1/255.
                assert_close(&floats, &cpu.px, 2e-3, &format!("{mode:?} {how}"));
            }
        }
    }

    #[test]
    fn a_smear_matches_the_cpu() {
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        let (cw, ch) = (96, 64);
        let source = test_picture(48, 32, 0.25);
        let backdrop = test_picture(cw, ch, 0.6);
        let rect = Rect::new(2.0, 1.5, 40.0, 28.0);
        // The picture moving, turning and shrinking to under half its size and under a quarter,
        // where it is read halved and halved again: more places than the kernel adds up at once
        // read each of the three, and the last lands nowhere.
        let places: Vec<Affine> = (0..200)
            .map(|n| {
                let along = f64::from(n) / 199.0;
                let scale = 1.1 - 0.95 * along;
                Affine::motion(
                    gauge_draw::Vec2::new(20.0 + 50.0 * along, 20.0 + 25.0 * along),
                    gauge_draw::Vec2::new(scale, scale),
                    60.0 * along,
                    gauge_draw::Vec2::new(24.0, 16.0),
                )
            })
            .chain([Affine::scale(0.0, 0.0)])
            .collect();
        for mode in [Blend::Normal, Blend::Multiply] {
            let mut cpu = backdrop.clone();
            composite_smeared(&mut cpu, &source, &places, rect, 0.8, mode);
            let mut frame = gpu.frame();
            let canvas = frame.image(&backdrop);
            let layer = frame.image(&source);
            let out = frame.smeared(canvas, &layer, &places, rect, 0.8, mode);
            let floats = frame.read_floats(&out).expect("read back");
            assert_close(&floats, &cpu.px, 2e-3, &format!("{mode:?}"));
        }
    }

    #[test]
    fn bytes_go_up_and_come_back_as_the_cpu_makes_them() {
        let Some(gpu) = shared() else {
            return;
        };
        let (w, h) = (37usize, 11usize);
        let rgba: Vec<u8> = (0..w * h * 4)
            .map(|i| if i % 4 == 3 { 128 } else { (i * 3 % 256) as u8 })
            .collect();
        for alpha in [false, true] {
            let cpu = Image::from_rgba8(&rgba, w, h, w * 4, alpha);
            let mut frame = gpu.frame();
            let picture = frame.rgba8(&rgba, w as u32, h as u32, w as u32 * 4, alpha);
            let floats = frame.read_floats(&picture).expect("read back");
            assert_close(&floats, &cpu.px, 1e-4, "decoded");

            let mut frame = gpu.frame();
            let picture = frame.rgba8(&rgba, w as u32, h as u32, w as u32 * 4, alpha);
            let bytes = frame.finish(&picture).expect("finished");
            let expected = cpu.to_rgba8_over_black();
            assert_eq!(bytes.len(), expected.len());
            for (g, c) in bytes.iter().zip(&expected) {
                assert!(g.abs_diff(*c) <= 1, "{g} against {c}");
            }
        }
    }

    #[test]
    fn footage_sent_up_once_is_not_taken_for_other_footage() {
        let Some(gpu) = shared() else {
            return;
        };
        let (w, h) = (37usize, 11usize);
        let taken = |frame: &mut Frame<'_>, footage: &Arc<Vec<u8>>| {
            frame
                .decoded(footage, |rgba| {
                    Some(AsDecoded::Rgba8 {
                        rgba,
                        size: (w as u32, h as u32),
                        stride: w as u32 * 4,
                        alpha: false,
                    })
                })
                .expect("taken up")
        };
        let mut frame = gpu.frame();
        let mut last = None;
        for seed in 0..8usize {
            // Each frame of footage is let go of before the next is made, which is then where
            // it was unless the frame of work holds it.
            let footage: Arc<Vec<u8>> = Arc::new(
                (0..w * h * 4)
                    .map(|i| ((i * 3 + seed * 41) % 256) as u8)
                    .collect(),
            );
            let first = taken(&mut frame, &footage);
            let again = taken(&mut frame, &footage);
            let cpu = Image::from_rgba8(&footage, w, h, w * 4, false);
            if let Some((first, again, _)) = last.replace((first, again, cpu)) {
                frame.release(first);
                frame.release(again);
            }
        }
        let (first, again, cpu) = last.expect("some footage");
        // Half of each: the footage's own picture only if both are.
        let both = frame.between(first, &again, 0.5);
        let floats = frame.read_floats(&both).expect("read back");
        assert_close(&floats, &cpu.px, 1e-4, "the last footage, asked for twice");
    }

    #[test]
    fn sixteen_bit_frames_come_back_as_the_cpu_makes_them() {
        let Some(gpu) = shared() else {
            return;
        };
        let source = test_picture(37, 11, 0.3);
        let cpu = source.to_rgba16_over_black();
        let mut frame = gpu.frame();
        let picture = frame.image(&source);
        let bytes = frame.finish16(&picture).expect("finished");
        assert_eq!(bytes.len(), cpu.len());
        for (g, c) in bytes
            .as_chunks::<2>()
            .0
            .iter()
            .zip(cpu.as_chunks::<2>().0.iter())
        {
            let (g, c) = (
                u16::from_le_bytes([g[0], g[1]]),
                u16::from_le_bytes([c[0], c[1]]),
            );
            assert!(g.abs_diff(c) <= 16, "{g} against {c}");
        }
    }

    #[test]
    fn deep_footage_comes_in_as_the_cpu_brings_it_in_every_color_space() {
        let Some(gpu) = shared() else {
            return;
        };
        let (w, h) = (128usize, 64usize);
        // Every level and mixes of channels, full transparency to none.
        let mut rgba = Vec::with_capacity(w * h * 8);
        for y in 0..h {
            for x in 0..w {
                let u = (x * 65535 / (w - 1)) as u16;
                let v = (y * 65535 / (h - 1)) as u16;
                for code in [u, v, u / 2 + v / 2, if x % 2 == 0 { 65535 } else { 32768 }] {
                    rgba.extend_from_slice(&code.to_le_bytes());
                }
            }
        }
        for space in gauge_color::ColorSpace::ALL {
            let input = InputTransform::new(
                space,
                gauge_color::Range::Limited,
                &gauge_color::ColorPipeline::REC709,
                None,
            );
            let cpu = Image::from_rgba16(&rgba, (w, h), w * 8, true, |code| input.convert(code));
            let mut frame = gpu.frame();
            let picture = frame.rgba16(&rgba, (w as u32, h as u32), w as u32 * 8, true, &input);
            let floats = frame.read_floats(&picture).expect("read back");
            // Relative: log and HDR run well past 1.
            let mut worst = 0.0f32;
            for (g, c) in floats.iter().zip(&cpu.px) {
                assert!(g.is_finite(), "{space:?}");
                worst = worst.max((g - c).abs() / (1.0 + c.abs()));
            }
            assert!(worst < 2e-3, "{space:?} differs by {worst}");
        }
    }

    #[test]
    fn kernels_build_from_several_threads_at_once() {
        let Some(gpu) = shared() else {
            return;
        };
        std::thread::scope(|threads| {
            for _ in 0..8 {
                threads.spawn(|| {
                    for _ in 0..16 {
                        let built = gpu.build(|device| {
                            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                                label: Some("gauge-test"),
                                source: wgpu::ShaderSource::Wgsl(
                                    "@compute @workgroup_size(1) fn main() {}".into(),
                                ),
                            })
                        });
                        assert!(built.is_ok());
                    }
                });
            }
        });
    }

    #[test]
    fn a_field_kept_is_made_by_the_time_another_frame_reads_it() {
        let Some(gpu) = shared() else {
            return;
        };
        if gpu.depth_kernels().is_none() {
            return;
        }
        // A disc, so that there is an outline to be far from.
        let (w, h) = (64, 48);
        let mut disc = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 - 32.0, y as f32 - 24.0);
                if dx * dx + dy * dy < 18.0 * 18.0 {
                    disc.px[(y * w + x) * 4..][..4].copy_from_slice(&[0.2, 0.5, 0.8, 1.0]);
                }
            }
        }
        let field = |frame: &mut Frame<'_>| {
            let picture = frame.image_kept("a disc to take in", || disc.clone());
            let crop = [0.0, 0.0, w as f32, h as f32];
            let distance = frame
                .distance(&picture, crop, &[16, 8, 4, 2, 1, 1], 32.0, 1.0)
                .expect("a field");
            (picture, distance)
        };
        let taken_in = |mut frame: Frame<'_>, (picture, distance): (Picture, depth::Distance)| {
            let out = frame.eroded(&picture, &distance, 4.0).expect("taken in");
            frame.read_floats(&out).expect("read back")
        };
        // The first frame keeps nothing, and the second keeps the picture and is the first to ask
        // for its field: both make the field for themselves.
        let mut frame = gpu.frame();
        let made = field(&mut frame);
        let alone = taken_in(frame, made);
        assert!(alone.iter().any(|value| *value > 0.0), "nothing is left");
        let mut frame = gpu.frame();
        let made = field(&mut frame);
        assert_eq!(taken_in(frame, made), alone, "from the picture kept");
        // The third keeps the field, and before it has run, a fourth reads it.
        let mut keeps = gpu.frame();
        let kept = field(&mut keeps);
        let mut reads = gpu.frame();
        let read = field(&mut reads);
        assert_eq!(taken_in(reads, read), alone, "read before its maker ran");
        assert_eq!(taken_in(keeps, kept), alone, "by its maker");
        // And from then on it is there to read.
        let mut frame = gpu.frame();
        let made = field(&mut frame);
        assert_eq!(taken_in(frame, made), alone, "from the field kept");
    }

    #[test]
    fn hdr_output_matches_the_cpu() {
        let Some(gpu) = shared() else {
            return;
        };
        let (w, h) = (64usize, 32usize);
        let mut image = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f32 / 63.0, y as f32 / 31.0);
                // Inside BT.709, past white, and below its primaries.
                let color = [u * 6.0 - 0.3, v * 6.0, (u + v) * 3.0 - 0.1, 1.0];
                image.px[(y * w + x) * 4..][..4].copy_from_slice(&color);
            }
        }
        for space in [
            gauge_color::ColorSpace::Rec2100Pq,
            gauge_color::ColorSpace::Rec2100Hlg,
        ] {
            let output = HdrOutput::new(space).expect("HDR");
            for signal in [false, true] {
                let mut frame = gpu.frame();
                let picture = frame.image(&image);
                let out = frame.hdr_output(&picture, &output, signal);
                let floats = frame.read_floats(&out).expect("read back");
                for (g, c) in floats
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(image.px.as_chunks::<4>().0.iter())
                {
                    let rgb = [c[0], c[1], c[2]];
                    let want = if signal {
                        output.signal(rgb)
                    } else {
                        output.sdr(rgb)
                    };
                    for k in 0..3 {
                        assert!(
                            (g[k] - want[k]).abs() < 2e-3 * (1.0 + want[k].abs()),
                            "{space:?} signal={signal}: {rgb:?} made {:?}, the CPU {want:?}",
                            &g[..3]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn analytic_sdf_masks_match_reference() {
        let Some(gpu) = shared() else {
            return;
        };
        let (w, h) = (160usize, 112usize);
        let white = FrameBuffer::from_px(w, h, vec![1.0f32; w * h * 4]);

        // Analytic SDF Rect, Ellipse (regular + 16:1 extreme aspect + degenerate), Polygon with
        // variable soft edges, inverted, and Subtract-first / Difference / Lighten / Darken.
        let eval = |specs: &[MaskSpec]| -> Vec<f32> {
            let mut frame = gpu.frame();
            let pic = frame.image(&white);
            let out = frame.mask(pic, specs).expect("mask kernel builds");
            frame
                .read_floats(&out)
                .expect("read back")
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| p[0])
                .collect()
        };

        // Ellipse exact SDF: symmetric across both axes, 1.0 at center, 0.0 far outside, ~0.5 on
        // the exact boundary (cx + rx, cy) and (cx, cy + ry).
        let ell = eval(&[MaskSpec {
            geom: MaskGeom::Ellipse([80.5, 56.5, 48.0, 12.0]),
            feather: 4.0,
            expansion: 0.0,
            opacity: 1.0,
            inverted: false,
            mode: MaskCombine::Add,
        }]);
        assert!((ell[56 * w + 80] - 1.0).abs() < 1e-5, "ellipse center");
        assert!(ell[0].abs() < 1e-5, "ellipse far outside");
        assert!(
            (ell[56 * w + 128] - 0.5).abs() < 1e-4,
            "ellipse major vertex: {}",
            ell[56 * w + 128]
        );
        assert!(
            (ell[68 * w + 80] - 0.5).abs() < 1e-4,
            "ellipse minor vertex: {}",
            ell[68 * w + 80]
        );
        // 4-way quadrant symmetry around (80.5, 56.5) -> pixels (80+dx, 56+dy) and (80-dx, 56-dy).
        for dy in 0..=20usize {
            for dx in 0..=55usize {
                let a = ell[(56 + dy) * w + (80 + dx)];
                let b = ell[(56 - dy) * w + (80 - dx)];
                let c = ell[(56 + dy) * w + (80 - dx)];
                assert!(
                    (a - b).abs() < 1e-5 && (a - c).abs() < 1e-5,
                    "ellipse symmetry broken at ({dx},{dy}): {a} vs {b} vs {c}"
                );
            }
        }

        // Rect SDF == 4-corner Polygon SDF to machine precision across the entire frame.
        let rect_px = eval(&[MaskSpec {
            geom: MaskGeom::Rect([24.0, 18.0, 132.0, 94.0]),
            feather: 10.0,
            expansion: 3.0,
            opacity: 0.85,
            inverted: false,
            mode: MaskCombine::Add,
        }]);
        let poly_rect_px = eval(&[MaskSpec {
            geom: MaskGeom::Polygon {
                points: vec![[24.0, 18.0], [132.0, 18.0], [132.0, 94.0], [24.0, 94.0]],
                soft: Vec::new(),
            },
            feather: 10.0,
            expansion: 3.0,
            opacity: 0.85,
            inverted: false,
            mode: MaskCombine::Add,
        }]);
        let worst_rect = rect_px
            .iter()
            .zip(&poly_rect_px)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst_rect < 1e-5,
            "analytic rect SDF vs polygon SDF: {worst_rect}"
        );

        // Degenerate zero-width ellipse never produces NaN and covers zero area when hard.
        let degen = eval(&[MaskSpec {
            geom: MaskGeom::Ellipse([80.0, 56.0, 30.0, 0.0]),
            feather: 0.0,
            expansion: 0.0,
            opacity: 1.0,
            inverted: false,
            mode: MaskCombine::Add,
        }]);
        assert!(degen
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    }

    #[test]
    fn finish_grey16_and_grey10_match_finish16_bytes() {
        let Some(gpu) = shared() else {
            return;
        };
        // Include odd pixel count (17 * 13 = 221) to exercise trailing u32 pair padding.
        for (w, h) in [(17usize, 13usize), (64usize, 32usize)] {
            let mut image = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let v = ((y * w + x) as f32) / ((w * h - 1) as f32);
                    let at = (y * w + x) * 4;
                    image.px[at..at + 4].copy_from_slice(&[v, v, v, 1.0]);
                }
            }
            let mut f16 = gpu.frame();
            let p16 = f16.image(&image);
            let rgba16 = f16.finish16(&p16).expect("finish16");

            let expected16: Vec<u8> = rgba16
                .as_chunks::<8>()
                .0
                .iter()
                .flat_map(|px| [px[0], px[1]])
                .collect();
            let expected10: Vec<u8> = rgba16
                .as_chunks::<8>()
                .0
                .iter()
                .flat_map(|px| {
                    let g = u16::from_le_bytes([px[0], px[1]]);
                    (((u32::from(g) * 1023 + 32_767) / 65_535) as u16).to_le_bytes()
                })
                .collect();

            let mut fg16 = gpu.frame();
            let pg16 = fg16.image(&image);
            let got16 = fg16.finish_grey16(&pg16).expect("finish_grey16");
            assert_eq!(got16, expected16, "grey16 mismatch for {w}x{h}");

            let mut fg10 = gpu.frame();
            let pg10 = fg10.image(&image);
            let got10 = fg10.finish_grey10(&pg10).expect("finish_grey10");
            assert_eq!(got10, expected10, "grey10 mismatch for {w}x{h}");

            // Also verify `queue_finish` + `read_queued` batch with mixed Eight + Grey16 + Grey10.
            let mut fq = gpu.frame();
            let q1 = fq.image(&image);
            let q2 = fq.image(&image);
            let q3 = fq.image(&image);
            let queued = vec![
                fq.queue_finish(q1, Finish::Eight),
                fq.queue_finish(q2, Finish::Grey16),
                fq.queue_finish(q3, Finish::Grey10),
            ];
            let batches = fq.read_queued(queued).expect("read_queued");
            assert_eq!(batches[0].len(), w * h * 4);
            assert_eq!(batches[1], expected16, "queued grey16 mismatch for {w}x{h}");
            assert_eq!(batches[2], expected10, "queued grey10 mismatch for {w}x{h}");
        }
    }

    /// Exercises parallel host unpack (`total >= 256 KiB`) and OpenCL `CL_NON_BLOCKING` pipelined
    /// readback + scratch-buffer recycling across repeated 6-AOV multi-format batches.
    #[test]
    fn pipelined_multi_aov_read_queued_matches_single_finish() {
        let Some(gpu) = shared() else {
            return;
        };
        let (w, h) = (320usize, 180usize);
        let make = |seed: f32| {
            let mut img = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let u = x as f32 / w as f32;
                    let v = y as f32 / h as f32;
                    let at = (y * w + x) * 4;
                    img.px[at..at + 4].copy_from_slice(&[
                        (u + seed) % 1.0,
                        (v + seed * 0.5) % 1.0,
                        (0.25 + 0.5 * u * v) % 1.0,
                        1.0,
                    ]);
                }
            }
            img
        };
        let modes = [
            Finish::Eight,
            Finish::Sixteen,
            Finish::Grey16,
            Finish::Grey10,
            Finish::Eight,
            Finish::Grey16,
        ];
        // Run three consecutive frames to verify pooled staging & read_scratch reuse.
        for iter in 0..3 {
            let imgs: Vec<Image> = (0..modes.len())
                .map(|k| make(iter as f32 * 0.17 + k as f32 * 0.13))
                .collect();
            let mut fq = gpu.frame();
            let queued: Vec<QueuedOutput> = imgs
                .iter()
                .zip(modes)
                .map(|(img, mode)| {
                    let pic = fq.image(img);
                    fq.queue_finish(pic, mode)
                })
                .collect();
            let batched = fq.read_queued(queued).expect("read_queued");
            assert_eq!(batched.len(), modes.len());
            for (idx, ((img, mode), got)) in imgs.iter().zip(modes).zip(&batched).enumerate() {
                let mut f1 = gpu.frame();
                let pic = f1.image(img);
                let expected = match mode {
                    Finish::Eight => f1.finish(&pic),
                    Finish::Sixteen => f1.finish16(&pic),
                    Finish::Grey16 => f1.finish_grey16(&pic),
                    Finish::Grey10 => f1.finish_grey10(&pic),
                    Finish::Signal => f1.finish_signal(&pic),
                    Finish::Yuv420p(yuv) => f1.finish_yuv420p(&pic, yuv),
                    Finish::Yuv420p10(yuv) => f1.finish_yuv420p10(&pic, yuv),
                }
                .expect("single finish");
                assert_eq!(
                    got, &expected,
                    "pipelined read_queued mismatch at iter={iter}, slot={idx}, mode={mode:?}"
                );
            }
        }
    }

    /// Reference CPU linear -> OETF -> Y'CbCr 4:2:0 packing matching `finish_yuv420.wgsl` and
    /// `finish_p010.wgsl`.
    fn cpu_pack_yuv420(image: &Image, yuv: YuvOutput, ten_bit: bool) -> Vec<u8> {
        let (w, h) = (image.w, image.h);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let hdr = match yuv.transfer {
            YuvTransfer::Pq => HdrOutput::new(gauge_color::ColorSpace::Rec2100Pq),
            YuvTransfer::Hlg => HdrOutput::new(gauge_color::ColorSpace::Rec2100Hlg),
            YuvTransfer::Srgb | YuvTransfer::Signal => None,
        };
        let encode = |x: usize, y: usize| -> [f32; 3] {
            let cx = x.min(w - 1);
            let cy = y.min(h - 1);
            let at = (cy * w + cx) * 4;
            let rgb = [image.px[at], image.px[at + 1], image.px[at + 2]];
            match yuv.transfer {
                YuvTransfer::Srgb => rgb.map(|v| gauge_color::linear_to_srgb(v.clamp(0.0, 1.0))),
                YuvTransfer::Signal => rgb.map(|v| v.clamp(0.0, 1.0)),
                YuvTransfer::Pq | YuvTransfer::Hlg => hdr
                    .as_ref()
                    .expect("hdr")
                    .signal(rgb)
                    .map(|v| v.clamp(0.0, 1.0)),
            }
        };
        let (kr, kb) = yuv.matrix.kr_kb();
        let kg = 1.0 - kr - kb;
        let step = if ten_bit { 4.0f32 } else { 1.0f32 };
        let top = if ten_bit { 1023.0f32 } else { 255.0f32 };
        let (y_off, y_scale, c_off, c_scale) = match yuv.range {
            gauge_color::Range::Limited => (16.0 * step, 219.0 * step, 128.0 * step, 224.0 * step),
            gauge_color::Range::Full => (0.0, top, 128.0 * step, top),
        };
        let inv_2kb = 1.0 / (2.0 * (1.0 - kb));
        let inv_2kr = 1.0 / (2.0 * (1.0 - kr));
        let sample_bytes = if ten_bit { 2 } else { 1 };
        let mut out = Vec::with_capacity((w * h + 2 * cw * ch) * sample_bytes);
        let push_code = |buf: &mut Vec<u8>, v: f32| {
            let q = (v + 0.5).clamp(0.0, top) as u16;
            if ten_bit {
                buf.extend_from_slice(&q.to_le_bytes());
            } else {
                buf.push(q as u8);
            }
        };
        for y in 0..h {
            for x in 0..w {
                let c = encode(x, y);
                let luma = kr * c[0] + kg * c[1] + kb * c[2];
                push_code(&mut out, y_off + y_scale * luma);
            }
        }
        let mut u_plane = Vec::with_capacity(cw * ch * sample_bytes);
        let mut v_plane = Vec::with_capacity(cw * ch * sample_bytes);
        for cy in 0..ch {
            for cx in 0..cw {
                let c00 = encode(cx * 2, cy * 2);
                let c01 = encode(cx * 2 + 1, cy * 2);
                let c10 = encode(cx * 2, cy * 2 + 1);
                let c11 = encode(cx * 2 + 1, cy * 2 + 1);
                let avg = [0, 1, 2].map(|k| (c00[k] + c01[k] + c10[k] + c11[k]) * 0.25);
                let y = kr * avg[0] + kg * avg[1] + kb * avg[2];
                let cb = (avg[2] - y) * inv_2kb;
                let cr = (avg[0] - y) * inv_2kr;
                push_code(&mut u_plane, c_off + c_scale * cb);
                push_code(&mut v_plane, c_off + c_scale * cr);
            }
        }
        out.extend_from_slice(&u_plane);
        out.extend_from_slice(&v_plane);
        out
    }

    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "a test runs FFmpeg directly to compare its reference YUV420p output against the GPU kernel"
    )]
    fn finish_yuv420_and_p010_match_cpu_and_ffmpeg_psnr() {
        let Some(gpu) = shared() else {
            return;
        };
        // Cover odd, tiny, non-multiple-of-8, and standard aligned resolutions.
        for (w, h) in [(1usize, 1usize), (17, 13), (37, 11), (160, 90)] {
            let mut image = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let u = x as f32 / w.max(2) as f32;
                    let v = y as f32 / h.max(2) as f32;
                    let mut rgb = [u, v, ((u + v) * 0.5).fract()];
                    if (x / 16 + y / 16) % 2 == 0 && x > w / 2 {
                        rgb = [0.75, 0.05, 0.45];
                    }
                    let at = (y * w + x) * 4;
                    image.px[at..at + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 1.0]);
                }
            }

            // 8-bit yuv420p (BT.709 limited and full).
            for range in [gauge_color::Range::Limited, gauge_color::Range::Full] {
                let yuv = YuvOutput {
                    matrix: gauge_color::Matrix::Bt709,
                    range,
                    transfer: YuvTransfer::Srgb,
                };
                let expected = cpu_pack_yuv420(&image, yuv, false);
                let mut frame = gpu.frame();
                let pic = frame.image(&image);
                let got = frame.finish_yuv420p(&pic, yuv).expect("finish_yuv420p");
                assert_eq!(got.len(), expected.len(), "yuv420p len {w}x{h} {range:?}");
                let worst = got
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap_or(0);
                assert!(
                    worst <= 1,
                    "yuv420p {w}x{h} {range:?} worst diff {worst} > 1"
                );
            }

            // 10-bit yuv420p10le (SDR BT.709, HDR PQ BT.2020, HDR HLG BT.2020).
            let mut hdr_image = image.clone();
            for px in hdr_image.px.as_chunks_mut::<4>().0 {
                px[0] *= 4.0;
                px[1] *= 3.0;
                px[2] *= 2.5;
            }
            for (img, yuv, label) in [
                (&image, YuvOutput::BT709_LIMITED, "sdr10"),
                (&hdr_image, YuvOutput::BT2020_PQ_LIMITED, "pq10"),
                (&hdr_image, YuvOutput::BT2020_HLG_LIMITED, "hlg10"),
            ] {
                let expected = cpu_pack_yuv420(img, yuv, true);
                let mut frame = gpu.frame();
                let pic = frame.image(img);
                let got = frame.finish_yuv420p10(&pic, yuv).expect("finish_yuv420p10");
                assert_eq!(got.len(), expected.len(), "{label} len {w}x{h}");
                let worst = got
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(expected.as_chunks::<2>().0.iter())
                    .map(|(a, b)| u16::from_le_bytes(*a).abs_diff(u16::from_le_bytes(*b)))
                    .max()
                    .unwrap_or(0);
                assert!(worst <= 2, "{label} {w}x{h} worst diff {worst} > 2");
            }
        }

        // Verify Invariant 1 against real FFmpeg `rgba -> yuv420p` and `rgba64le -> yuv420p10le`
        // (PSNR >= 45 dB).
        let ffmpeg = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
        if std::process::Command::new(&ffmpeg)
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let (w, h) = (160usize, 90usize);
            let mut img = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let u = x as f32 / (w - 1) as f32;
                    let v = y as f32 / (h - 1) as f32;
                    let mut rgb = [
                        gauge_color::srgb_to_linear(u),
                        gauge_color::srgb_to_linear(v),
                        gauge_color::srgb_to_linear((u + v) * 0.5),
                    ];
                    if (x / 16 + y / 16) % 2 == 0 && x > 80 {
                        rgb = [
                            gauge_color::srgb_to_linear(220.0 / 255.0),
                            gauge_color::srgb_to_linear(40.0 / 255.0),
                            gauge_color::srgb_to_linear(180.0 / 255.0),
                        ];
                    }
                    let at = (y * w + x) * 4;
                    img.px[at..at + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 1.0]);
                }
            }
            let run_ffmpeg_yuv = |in_fmt: &str, out_fmt: &str, matrix: &str, input: &[u8]| {
                use std::io::Write;
                let mut child = std::process::Command::new(&ffmpeg)
                    .args([
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        in_fmt,
                        "-s",
                        &format!("{w}x{h}"),
                        "-i",
                        "pipe:0",
                        "-vf",
                        &format!("scale=out_color_matrix={matrix}:out_range=tv"),
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        out_fmt,
                        "-",
                    ])
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .expect("spawn ffmpeg");
                child
                    .stdin
                    .take()
                    .expect("stdin")
                    .write_all(input)
                    .expect("write");
                let out = child.wait_with_output().expect("wait");
                assert!(
                    out.status.success(),
                    "ffmpeg failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                out.stdout
            };

            let rgba8 = img.to_rgba8_over_black();
            let ff8 = run_ffmpeg_yuv("rgba", "yuv420p", "bt709", &rgba8);
            let mut f8 = gpu.frame();
            let p8 = f8.image(&img);
            let gpu8 = f8
                .finish_yuv420p(&p8, YuvOutput::BT709_LIMITED)
                .expect("gpu yuv420p");
            assert_eq!(gpu8.len(), ff8.len());
            let mse8: f64 = gpu8
                .iter()
                .zip(&ff8)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / gpu8.len() as f64;
            let psnr8 = if mse8 == 0.0 {
                99.0
            } else {
                10.0 * (255.0_f64 * 255.0 / mse8).log10()
            };
            assert!(
                psnr8 >= 45.0,
                "GPU yuv420p PSNR vs FFmpeg {psnr8:.2} dB < 45 dB"
            );

            let hdr = HdrOutput::new(gauge_color::ColorSpace::Rec2100Pq).expect("PQ");
            let rgba16 = img.to_signal16_over_black(|c| hdr.signal(c));
            let ff10 = run_ffmpeg_yuv("rgba64le", "yuv420p10le", "bt2020nc", &rgba16);
            let mut f10 = gpu.frame();
            let p10 = f10.image(&img);
            let gpu10 = f10
                .finish_yuv420p10(&p10, YuvOutput::BT2020_PQ_LIMITED)
                .expect("gpu yuv420p10");
            assert_eq!(gpu10.len(), ff10.len());
            let mse10: f64 = gpu10
                .as_chunks::<2>()
                .0
                .iter()
                .zip(ff10.as_chunks::<2>().0.iter())
                .map(|(a, b)| {
                    let d = f64::from(u16::from_le_bytes(*a)) - f64::from(u16::from_le_bytes(*b));
                    d * d
                })
                .sum::<f64>()
                / (gpu10.len() / 2) as f64;
            let psnr10 = if mse10 == 0.0 {
                99.0
            } else {
                10.0 * (1023.0_f64 * 1023.0 / mse10).log10()
            };
            assert!(
                psnr10 >= 45.0,
                "GPU yuv420p10 PSNR vs FFmpeg {psnr10:.2} dB < 45 dB"
            );
        }
    }

    #[test]
    fn readback_ring_async_pipelining_and_cancellation_safety() {
        let Some(gpu) = shared() else {
            return;
        };
        // 1. Stream 10 frames (odd & aligned sizes) through 2-slot ReadbackRing and verify
        //    byte-exact parity with synchronous `finish_yuv420p` / `finish_yuv420p10`.
        for (w, h, mode) in [
            (163usize, 91usize, Finish::Yuv420p(YuvOutput::BT709_LIMITED)),
            (
                192usize,
                108usize,
                Finish::Yuv420p10(YuvOutput::BT2020_PQ_LIMITED),
            ),
        ] {
            let mut ring: ReadbackRing<'_, usize> = ReadbackRing::new();
            let mut expected = Vec::new();
            let mut got = Vec::new();
            for idx in 0..10usize {
                let img = test_picture(w, h, idx as f32 * 0.11);
                let mut sync_frame = gpu.frame();
                let sync_pic = sync_frame.image(&img);
                let sync_bytes = match mode {
                    Finish::Yuv420p(yuv) => sync_frame.finish_yuv420p(&sync_pic, yuv),
                    Finish::Yuv420p10(yuv) => sync_frame.finish_yuv420p10(&sync_pic, yuv),
                    _ => unreachable!(),
                }
                .expect("sync finish");
                expected.push((idx, sync_bytes));

                let mut async_frame = gpu.frame();
                let async_pic = async_frame.image(&img);
                let pending = async_frame.finish_async(&async_pic, mode);
                if let Some((bytes, ready_idx)) = ring.push(pending, idx) {
                    got.push((ready_idx, bytes.expect("ring readback")));
                }
                assert!(ring.len() <= 1, "2-slot ring pops whenever 2nd slot pushes");
            }
            while let Some((bytes, ready_idx)) = ring.pop() {
                got.push((ready_idx, bytes.expect("ring drain")));
            }
            assert!(ring.is_empty());
            assert_eq!(got, expected, "async ring output diverged for {w}x{h}");
        }

        // 2. Invariant 2: dropping an occupied ReadbackRing early on cancellation/error must
        //    never deadlock or corrupt the staging buffer pool for subsequent frames.
        for iter in 0..16usize {
            let mut ring: ReadbackRing<'_, usize> = ReadbackRing::new();
            let img = test_picture(128, 72, iter as f32 * 0.07);
            let mut f = gpu.frame();
            let p = f.image(&img);
            let pending = f.finish_async(&p, Finish::Yuv420p(YuvOutput::BT709_LIMITED));
            assert!(ring.push(pending, iter).is_none());
            drop(ring);
        }
        // Device and pool remain completely healthy afterward.
        let img = test_picture(128, 72, 0.5);
        let mut f = gpu.frame();
        let p = f.image(&img);
        let bytes = f
            .finish_yuv420p(&p, YuvOutput::BT709_LIMITED)
            .expect("healthy after ring drops");
        assert_eq!(bytes.len(), 128 * 72 * 3 / 2);
    }

    #[test]
    fn composite_roi_matches_full_composite_and_cpu_on_all_blends() {
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        // Small 28x20 overlay landed inside a 192x128 canvas (< 2.5% area -> triggers composite_roi)
        // with non-zero odd offsets so Dissolve's `hash2(cid.x, cid.y)` and subrect copy origins
        // are exercised across all 27 blend modes.
        let (cw, ch) = (192, 128);
        let backdrop = test_picture(cw, ch, 0.42);
        let overlay = test_picture(28, 20, 0.19);
        let placements = [
            (Affine::translate(73.25, 41.75), "shifted"),
            (
                Affine::motion(
                    gauge_draw::Vec2::new(115.0, 67.0),
                    gauge_draw::Vec2::new(1.15, 0.85),
                    23.0,
                    gauge_draw::Vec2::new(14.0, 10.0),
                ),
                "rotated",
            ),
            // Partially clipped at canvas right/bottom edge.
            (Affine::translate(178.5, 117.5), "edge_clipped"),
        ];
        let rect = Rect::new(1.0, 1.0, 26.0, 18.0);
        for (m, label) in &placements {
            for mode in Blend::ALL {
                let mut cpu = backdrop.clone();
                composite_placed(&mut cpu, &overlay, m, rect, 0.77, mode);

                let mut f_roi = gpu.frame();
                let c_roi = f_roi.image(&backdrop);
                let l_roi = f_roi.image(&overlay);
                let out_roi = f_roi.composite(c_roi, &l_roi, m, rect, 0.77, mode);
                let roi_px = f_roi.read_floats(&out_roi).expect("read roi");

                let mut f_full = gpu.frame();
                let c_full = f_full.image(&backdrop);
                let l_full = f_full.image(&overlay);
                let out_full = f_full.composite_full_for_test(c_full, &l_full, m, rect, 0.77, mode);
                let full_px = f_full.read_floats(&out_full).expect("read full");

                assert_close(
                    &roi_px,
                    &full_px,
                    0.0,
                    &format!("composite_roi vs full {mode:?} {label}"),
                );
                assert_close(
                    &roi_px,
                    &cpu.px,
                    2e-3,
                    &format!("composite_roi vs cpu {mode:?} {label}"),
                );
            }
        }
    }

    #[test]
    fn wave4_ewa_dual_kawase_and_svd_psf_match_cpu_and_preserve_invariants() {
        let Some(gpu) = shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };

        // 1. EWA unit-scale invariance: at J = I / pure translation / rotation / magnification,
        //    `composite_ewa` matches `composite` bit-for-bit (`0.0` diff).
        let backdrop = test_picture(128, 96, 0.35);
        let src = test_picture(64, 48, 0.2);
        let rect = Rect::new(0.0, 0.0, 64.0, 48.0);
        for (m, label) in [
            (Affine::translate(21.5, 17.25), "translate"),
            (
                Affine::motion(
                    gauge_draw::Vec2::new(64.0, 48.0),
                    gauge_draw::Vec2::new(1.25, 1.15),
                    19.0,
                    gauge_draw::Vec2::new(32.0, 24.0),
                ),
                "magnify_rotate",
            ),
        ] {
            let mut f_std = gpu.frame();
            let c1 = f_std.image(&backdrop);
            let s1 = f_std.image(&src);
            let out_std = f_std.composite(c1, &s1, &m, rect, 0.9, Blend::Normal);
            let px_std = f_std.read_floats(&out_std).expect("read std");

            let mut f_ewa = gpu.frame();
            let c2 = f_ewa.image(&backdrop);
            let s2 = f_ewa.image(&src);
            let out_ewa = f_ewa.composite_ewa(c2, &s2, &m, rect, 0.9, Blend::Normal);
            let px_ewa = f_ewa.read_floats(&out_ewa).expect("read ewa");

            assert_close(&px_ewa, &px_std, 0.0, &format!("ewa unit scale {label}"));
        }

        // 2. Anisotropic EWA (5.3x horizontal shrink, 1.0x vertical):
        //    (a) On vertical 1-px stripes (minified 5.3x along X), EWA eliminates moire vs
        //        single-tap bilinear (`composite_full_for_test`) by >20x.
        //    (b) On horizontal 1-px stripes (unscaled along Y), EWA uses mip level from
        //        `lambda_min = 1.0` (`mip = 0`) and preserves crisp vertical contrast (> 0.95),
        //        whereas isotropic mip halving (`composite`) blurs Y and destroys contrast to 0.
        let (sw, sh) = (256usize, 64usize);
        let mut v_stripes = Image::new(sw, sh);
        let mut h_stripes = Image::new(sw, sh);
        for y in 0..sh {
            for x in 0..sw {
                let vv = if x % 2 == 0 { 1.0 } else { 0.0 };
                let hv = if y % 2 == 0 { 1.0 } else { 0.0 };
                let at = (y * sw + x) * 4;
                v_stripes.px[at..at + 4].copy_from_slice(&[vv, vv, vv, 1.0]);
                h_stripes.px[at..at + 4].copy_from_slice(&[hv, hv, hv, 1.0]);
            }
        }
        let empty = Image::new(64, 64);
        let aniso_m = Affine::scale(1.0 / 5.3, 1.0);
        let srect = Rect::new(0.0, 0.0, sw as f64, sh as f64);

        let mut f_bil = gpu.frame();
        let cb = f_bil.image(&empty);
        let sb = f_bil.image(&v_stripes);
        let out_bil = f_bil.composite_full_for_test(cb, &sb, &aniso_m, srect, 1.0, Blend::Normal);
        let px_bil = f_bil.read_floats(&out_bil).expect("read bil");

        let mut f_ewa = gpu.frame();
        let ce = f_ewa.image(&empty);
        let se = f_ewa.image(&v_stripes);
        let out_ewa = f_ewa.composite_ewa(ce, &se, &aniso_m, srect, 1.0, Blend::Normal);
        let px_ewa = f_ewa.read_floats(&out_ewa).expect("read ewa");

        let interior_stats = |px: &[f32]| {
            let mut vals = Vec::new();
            for y in 8..56 {
                for x in 6..40 {
                    vals.push(px[(y * 64 + x) * 4]);
                }
            }
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
            (mean, var)
        };
        let (bil_mean, bil_var) = interior_stats(&px_bil);
        let (ewa_mean, ewa_var) = interior_stats(&px_ewa);
        assert!(
            (ewa_mean - 0.5).abs() < 0.02,
            "EWA DC drifted: {ewa_mean} (bil={bil_mean})"
        );
        assert!(
            ewa_var < bil_var * 0.1,
            "EWA did not suppress moire vs bilinear: ewa_var={ewa_var:.6}, bil_var={bil_var:.6}"
        );

        let mut f_iso = gpu.frame();
        let ci = f_iso.image(&empty);
        let si = f_iso.image(&h_stripes);
        let out_iso = f_iso.composite(ci, &si, &aniso_m, srect, 1.0, Blend::Normal);
        let px_iso = f_iso.read_floats(&out_iso).expect("read iso");

        let mut f_hewa = gpu.frame();
        let che = f_hewa.image(&empty);
        let she = f_hewa.image(&h_stripes);
        let out_hewa = f_hewa.composite_ewa(che, &she, &aniso_m, srect, 1.0, Blend::Normal);
        let px_hewa = f_hewa.read_floats(&out_hewa).expect("read hewa");

        let (_, iso_v_var) = interior_stats(&px_iso);
        let (_, ewa_v_var) = interior_stats(&px_hewa);
        assert!(
            ewa_v_var > 0.24 && iso_v_var < 0.01,
            "anisotropic EWA must preserve crisp Y stripes while isotropic halve blurs them: ewa={ewa_v_var:.4}, iso={iso_v_var:.4}"
        );

        // 3. Dual Kawase pyramid: GPU vs CPU parity + DC energy & premultiplied invariance +
        //    variance scaling with target sigma across large radii (16, 32, 64 px).
        let img = test_picture(160, 120, 0.17);
        for &sigma in &[12.0f32, 28.0] {
            let cpu = gauge_raster::pyramid::dual_kawase_blur(&img, sigma, true);
            let mut f = gpu.frame();
            let p = f.image(&img);
            let blurred = f.dual_kawase_blur(p, sigma, true).expect("kawase blur");
            let got = f.read_floats(&blurred).expect("read kawase");
            assert_close(&got, &cpu.px, 2e-4, &format!("dual_kawase sigma={sigma}"));
        }

        // Premultiplied constant invariance (`Σ w_i = 1.0`) for both Dual Kawase and SVD PSF.
        let mut constant = Image::new(128, 96);
        let premul = [0.24f32, 0.42, 0.18, 0.6];
        for px in constant.px.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&premul);
        }
        let mut fc = gpu.frame();
        let pc = fc.image(&constant);
        let kc = fc.dual_kawase_blur(pc, 24.0, true).expect("kawase const");
        let got_const = fc.read_floats(&kc).expect("read const");
        assert_close(&got_const, &constant.px, 1e-5, "dual_kawase premul const");

        // Impulse energy conservation & variance monotonicity for Dual Kawase (256x256 canvas
        // keeps > 99.8% of the Gaussian tail inside the frame up to sigma=32).
        let (iw, ih) = (256usize, 256usize);
        let mut impulse = Image::new(iw, ih);
        let center = (128 * iw + 128) * 4;
        impulse.px[center..center + 4].copy_from_slice(&[100.0, 50.0, 25.0, 100.0]);
        let mut prev_var = 0.0f64;
        for &sigma in &[8.0f32, 16.0, 32.0] {
            let mut fi = gpu.frame();
            let pi = fi.image(&impulse);
            let bi = fi.dual_kawase_blur(pi, sigma, false).expect("impulse blur");
            let px = fi.read_floats(&bi).expect("read impulse");
            let mut sum_a = 0.0f64;
            let mut m2_x = 0.0f64;
            for y in 0..ih {
                for x in 0..iw {
                    let a = f64::from(px[(y * iw + x) * 4 + 3]);
                    sum_a += a;
                    let dx = x as f64 - 128.0;
                    m2_x += a * dx * dx;
                }
            }
            assert!(
                (sum_a - 100.0).abs() < 0.5,
                "Dual Kawase energy not conserved at sigma={sigma}: sum_a={sum_a}"
            );
            let std_eff = (m2_x / sum_a).sqrt();
            assert!(
                std_eff > prev_var && (std_eff - f64::from(sigma)).abs() < f64::from(sigma) * 0.35,
                "Dual Kawase std mismatch at sigma={sigma}: std_eff={std_eff:.2}"
            );
            prev_var = std_eff;
        }

        // 4. SVD Low-Rank 2D PSF (anamorphic elliptical bokeh & hexagonal iris bokeh):
        //    - Exact DC gain = 1.0
        //    - High Frobenius energy capture (> 0.92 at rank 3)
        //    - GPU separable O(kr) matches CPU low-rank reference (< 2e-4) AND stays close to
        //      dense O(r^2) 2D PSF ground truth
        //    - Preserves constant premultiplied color identically (< 1e-5)
        let (anamo_k, aw, ah) = pyramid::anamorphic_bokeh_psf(9.0, 4.0, 0.45, 0.35);
        let psf_anamo =
            gauge_raster::pyramid::LowRankPsf::decompose(&anamo_k, aw, ah, 3).expect("svd anamo");
        assert!((psf_anamo.dc_sum() - 1.0).abs() < 1e-5);
        assert!(
            psf_anamo.energy_captured > 0.92,
            "low energy capture: {}",
            psf_anamo.energy_captured
        );
        let cpu_lr = gauge_raster::pyramid::convolve_low_rank_psf(&img, &psf_anamo, true);
        let cpu_2d = pyramid::convolve_2d_psf_cpu(&img, &anamo_k, aw, ah, true);
        let mut fp = gpu.frame();
        let pp = fp.image(&img);
        let out_psf = fp
            .convolve_low_rank_psf(pp, &psf_anamo, true)
            .expect("gpu psf");
        let gpu_psf = fp.read_floats(&out_psf).expect("read psf");
        assert_close(&gpu_psf, &cpu_lr.px, 2e-4, "svd psf gpu vs cpu low-rank");
        assert_close(&gpu_psf, &cpu_2d.px, 2.5e-2, "svd psf gpu vs dense 2d");

        let (hex_k, hw, hh) = gauge_raster::pyramid::polygonal_bokeh_psf(7.0, 6, 0.25);
        let psf_hex =
            gauge_raster::pyramid::LowRankPsf::decompose(&hex_k, hw, hh, 3).expect("svd hex");
        assert!((psf_hex.dc_sum() - 1.0).abs() < 1e-5);
        assert!(psf_hex.energy_captured > 0.95);
        let mut fh = gpu.frame();
        let ph = fh.image(&constant);
        let out_hc = fh
            .convolve_low_rank_psf(ph, &psf_hex, true)
            .expect("gpu hex const");
        let gpu_hc = fh.read_floats(&out_hc).expect("read hex const");
        assert_close(&gpu_hc, &constant.px, 1e-5, "svd psf premul const");
    }

    #[test]
    fn framebuffer_upload_respects_encoding_and_reads_back_linear() {
        let Some(gpu) = shared() else {
            return;
        };
        let linear = test_picture(32, 24, 1.7);
        let encoded = linear.to_srgb_encoded();
        assert_eq!(encoded.encoding, ColorEncoding::SrgbEncoded);
        let expected_linear = encoded.to_linear();

        let mut f1 = gpu.frame();
        let p_enc = f1.image(&encoded);
        let got_enc = f1.read_framebuffer(&p_enc).expect("read encoded upload");
        assert_eq!(got_enc.encoding, ColorEncoding::Linear);
        assert_eq!((got_enc.w, got_enc.h), (32, 24));
        assert_close(&got_enc.px, &expected_linear.px, 1e-6, "srgb upload");

        let mut f2 = gpu.frame();
        let p_lin = f2.image(&linear);
        let got_lin = f2.read_framebuffer(&p_lin).expect("read linear upload");
        assert_eq!(got_lin.encoding, ColorEncoding::Linear);
        assert_eq!(got_lin, linear);
    }

    #[test]
    fn fluid_gpu_projection_removes_divergence_and_advects_scalar() {
        let Some(gpu) = shared() else {
            return;
        };
        let (nx, ny, nz) = (8usize, 8usize, 8usize);
        let dx = 0.25f32;
        let mut u = vec![0.0f32; (nx + 1) * ny * nz];
        let mut v = vec![0.0f32; nx * (ny + 1) * nz];
        let w = vec![0.0f32; nx * ny * (nz + 1)];

        // Inject localized upward jet in center -> large initial divergence.
        for k in 3..5 {
            for j in 2..5 {
                for i in 3..5 {
                    v[i + nx * (j + (ny + 1) * k)] = 2.0;
                }
            }
        }
        let max_div = |u: &[f32], v: &[f32], w: &[f32]| -> f32 {
            let mut m = 0.0f32;
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let du =
                            u[(i + 1) + (nx + 1) * (j + ny * k)] - u[i + (nx + 1) * (j + ny * k)];
                        let dv =
                            v[i + nx * ((j + 1) + (ny + 1) * k)] - v[i + nx * (j + (ny + 1) * k)];
                        let dw = w[i + nx * (j + ny * (k + 1))] - w[i + nx * (j + ny * k)];
                        m = m.max(((du + dv + dw) / dx).abs());
                    }
                }
            }
            m
        };
        let div_before = max_div(&u, &v, &w);
        assert!(div_before > 1.0);

        let (pu, pv, pw) = gpu
            .fluid_project_mac_3d(
                fluid::FluidProjectParams {
                    dims: [nx as u32, ny as u32, nz as u32],
                    voxel_size: dx,
                    sor_iters: 48,
                    omega: 1.5,
                    open_top: true,
                },
                &u,
                &v,
                &w,
            )
            .expect("GPU 3D MAC projection succeeds");
        let div_after = max_div(&pu, &pv, &pw);
        assert!(
            div_after < div_before * 0.05,
            "GPU Red-Black SOR projection must remove divergence: before={div_before} after={div_after}"
        );

        // Uniform +X flow advects a scalar peak by +1 cell along X.
        u.fill(dx / 0.1);
        v.fill(0.0);
        let mut src = vec![0.0f32; nx * ny * nz];
        src[3 + nx * (4 + ny * 4)] = 1.0;
        let adv = gpu
            .fluid_advect_scalar_3d(
                fluid::FluidAdvectParams {
                    dims: [nx as u32, ny as u32, nz as u32],
                    voxel_size: dx,
                    dt: 0.1,
                    dissipation: 0.0,
                },
                &u,
                &v,
                &w,
                &src,
            )
            .expect("GPU 3D scalar advection succeeds");
        assert!(
            adv[4 + nx * (4 + ny * 4)] > 0.95,
            "scalar peak should advect from x=3 to x=4, got {}",
            adv[4 + nx * (4 + ny * 4)]
        );
    }
}
