//! The light many scatterings leave in a volume, solved in the GPU's own memory: `cascade.wgsl`
//! says how. What goes up is the problem, and what comes back its answer.

use super::*;

pub(crate) const CASCADE_WGSL: &str = include_str!("cascade.wgsl");

/// Numbers a cell of `cells` holds.
const PER_CELL: usize = 16;
/// Numbers a multigrid level holds of each cell and channel.
const FIELDS: usize = 6;
/// Directions a step is kept from going again.
const WINDOW: usize = 8;
/// Vectors before the first direction kept: the answer, what is left, the light from outside and
/// the last sweep.
const FIRST_BASIS: usize = 4;
const FINAL: u32 = 3;
/// Where the partial sums start in `scalars`, and the sums a step needs.
const PARTIALS: usize = 40;
const SUMS: usize = 3 + WINDOW;
/// Numbers a partial sum adds.
const SUMMED: usize = 1024;
const SMOOTHINGS: usize = 2;
const COARSEST_SMOOTHINGS: usize = 24;
const ROW_GROUPS: u32 = 1024;

const WITH_EXTERNAL: u32 = 1;
const LEFT_OVER: u32 = 2;
const ALWAYS: u32 = 4;
const CLUMPED: u32 = 8;
const WALLED: u32 = 16;
const BLENDED: u32 = 32;
const SEEPING: u32 = 64;

const KERNELS: [&str; 15] = [
    "source",
    "far_rays",
    "middle_rays",
    "near_rays",
    "coarsen",
    "pose",
    "smooth_colour",
    "restrict_down",
    "prolong_up",
    "direct",
    "products",
    "sums",
    "decide",
    "advance",
    "positive",
];

/// Lazily built pipelines of the solve, in the order of [`KERNELS`].
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let buffer = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-cascade-layout"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                buffer(1, read),
                buffer(2, write),
                buffer(3, write),
                buffer(4, write),
                buffer(5, read),
                buffer(6, write),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-cascade"),
            source: wgpu::ShaderSource::Wgsl(CASCADE_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-cascade-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = KERNELS
            .iter()
            .map(|name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        Self { layout, pipelines }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    dims: [u32; 4],
    grid: [u32; 4],
    coarse: [u32; 4],
    slots: [u32; 4],
    span: [u32; 4],
    scale: [f32; 4],
    albedo: [f32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
}

/// A volume that scatters light, on a grid of cells.
#[derive(Clone, Copy, Debug)]
pub struct CascadeVolume<'a> {
    /// Its cells each way, each a multiple of 4.
    pub dims: [usize; 3],
    /// A cell's side.
    pub h: f32,
    /// Sixteen to a cell: how much light it stops, its clumping, how much gets through its faces at
    /// -x, +x, -y, +y, -z and +z, how much of the light beyond each seeps in past what rays bring,
    /// how much seeps out in all, and nothing.
    pub cells: &'a [f32],
    pub clumped: bool,
    pub walled: bool,
    /// Whether any light seeps.
    pub seeping: bool,
    /// Each cell's own light, one channel after another.
    pub source: &'a [f32],
    /// Diffusion near to what it does, of each channel one after another: how much each cell loses
    /// for its own value, then what couples it to the next along x, y and z.
    pub diffusion: &'a [f32],
    /// 8, then 32, then 128 directions, four of each in one of those before.
    pub directions: &'a [[f32; 4]],
    pub albedo: [f32; 3],
    pub sky: [f32; 3],
    pub ground: [f32; 3],
    /// Whether rays go to each probe above where light gets far, not between them.
    pub blended: bool,
    /// How little may be left, of what there was.
    pub tol: f32,
    pub max_sweeps: usize,
}

/// The mean light in a [`CascadeVolume`]'s cells.
#[derive(Clone, Debug)]
pub struct CascadeLight {
    /// One channel after another.
    pub light: Vec<f32>,
    pub sweeps: usize,
    pub rel_res: f32,
}

/// The cells each way of each multigrid level, and where its numbers start: halved while they
/// halve evenly.
fn grids(dims: [usize; 3]) -> (Vec<[u32; 4]>, usize) {
    let (mut grids, mut start, mut at) = (Vec::new(), 0, dims);
    loop {
        grids.push([at[0] as u32, at[1] as u32, at[2] as u32, start as u32]);
        start += 3 * FIELDS * at.iter().product::<usize>();
        if at.iter().any(|&d| d % 2 != 0) {
            return (grids, start);
        }
        at = at.map(|d| d / 2);
    }
}

/// Dispatches as they are recorded: which kernel, with what, over how many.
struct Recorded<'a> {
    gpu: &'a Gpu,
    kernels: &'a Kernels,
    buffers: [&'a wgpu::Buffer; 6],
    encoder: wgpu::CommandEncoder,
}

impl Recorded<'_> {
    fn run(&mut self, name: &str, mut params: Params, count: usize) {
        let Some(at) = KERNELS.iter().position(|kernel| *kernel == name) else {
            return;
        };
        let groups = (count as u32).div_ceil(64).max(1);
        params.span[0] = ROW_GROUPS * 64;
        params.span[1] = count as u32;
        let device = &self.gpu.device;
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gauge-cascade-uni"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.as_entire_binding(),
        }];
        entries.extend(
            (1..)
                .zip(self.buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }),
        );
        let bound = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-cascade-bg"),
            layout: &self.kernels.layout,
            entries: &entries,
        });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.kernels.pipelines[at]);
        pass.set_bind_group(0, &bound, &[]);
        pass.dispatch_workgroups(groups.min(ROW_GROUPS), groups.div_ceil(ROW_GROUPS), 1);
    }

    /// `T` of the vector `from`, or what `flags` make of it, into `to`.
    fn sweep(&mut self, mut params: Params, from: u32, to: u32, flags: u32) {
        params.slots[0] = from;
        params.slots[1] = to;
        params.slots[3] |= flags;
        let n = params.dims[3] as usize;
        self.run("source", params, n);
        self.run("far_rays", params, 2 * n);
        self.run("middle_rays", params, 4 * n);
        self.run("near_rays", params, n);
    }

    /// One V-cycle of diffusion for what the vector 1 scatters, and the direction it gives into
    /// the vector `to`.
    fn cycle(&mut self, params: Params, grids: &[[u32; 4]], to: u32) {
        let on = |level: usize| Params {
            grid: grids[level],
            coarse: grids[(level + 1).min(grids.len() - 1)],
            slots: [1, to, params.slots[2], params.slots[3]],
            ..params
        };
        let cells = |level: usize| {
            let [x, y, z, _] = grids[level];
            (x * y * z) as usize
        };
        let smooth = |recorded: &mut Self, level: usize, times: usize| {
            for turn in 0..2 * times {
                let mut params = on(level);
                params.span[3] = (turn % 2) as u32;
                recorded.run("smooth_colour", params, cells(level));
            }
        };
        let last = grids.len() - 1;
        self.run("pose", on(0), cells(0));
        for level in 0..last {
            smooth(self, level, SMOOTHINGS);
            self.run("restrict_down", on(level), cells(level + 1));
        }
        smooth(self, last, COARSEST_SMOOTHINGS);
        for level in (0..last).rev() {
            self.run("prolong_up", on(level), cells(level));
            smooth(self, level, SMOOTHINGS);
        }
        self.run("direct", on(0), cells(0));
    }

    fn submit(&mut self) -> Option<wgpu::SubmissionIndex> {
        let next = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gauge-cascade-enc"),
            });
        let recorded = std::mem::replace(&mut self.encoder, next);
        self.gpu.queue.submit([recorded.finish()])
    }
}

impl Gpu {
    fn cascade_kernels(&self) -> Option<&Kernels> {
        self.cascade
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(kernels) => Some(kernels),
                Err(error) => {
                    eprintln!("gauge-gpu: light in volumes stays on the CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// The most cells each way a [`CascadeVolume`] may have here.
    pub fn widest_cascade(&self) -> usize {
        let limits = self.device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        [128usize, 96, 64, 48, 32]
            .into_iter()
            .find(|&d| vectors_bytes([d; 3]).max(light_bytes([d; 3])) <= most)
            .unwrap_or(0)
    }

    /// The light in `volume`, or `None` where this GPU cannot say.
    pub fn light_volume(&self, volume: &CascadeVolume<'_>) -> Option<CascadeLight> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let kernels = self.cascade_kernels()?;
        let dims = volume.dims;
        let n = dims.iter().product::<usize>();
        let limits = self.device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if n == 0
            || dims.iter().any(|&d| d % 4 != 0 || d > 1024)
            || volume.cells.len() != n * PER_CELL
            || volume.source.len() != 3 * n
            || volume.diffusion.len() != 12 * n
            || volume.directions.len() != 168
            || vectors_bytes(dims).max(light_bytes(dims)) > most
        {
            return None;
        }
        let (grids, numbers) = grids(dims);
        let reach = (dims.iter().map(|d| d * d).sum::<usize>() as f32).sqrt() + 2.0;
        let four = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let mut flags = 0;
        for (is, flag) in [
            (volume.clumped, CLUMPED),
            (volume.walled, WALLED),
            (volume.blended, BLENDED),
            (volume.seeping, SEEPING),
        ] {
            flags |= if is { flag } else { 0 };
        }
        let params = Params {
            dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32, n as u32],
            grid: grids[0],
            coarse: grids[1],
            slots: [0, 0, 0, flags],
            span: [0, 0, SUMMED as u32, 0],
            scale: [volume.h, reach, volume.tol * volume.tol, volume.h.powi(3)],
            albedo: four(volume.albedo, 0.0),
            sky: four(volume.sky, 0.0),
            ground: four(volume.ground, 0.0),
        };
        let parts = (3 * n).div_ceil(SUMMED);
        // The first sweep and the last are not steps.
        let steps = volume.max_sweeps.max(2) - 1;

        let (staging, submission) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let sent = |label, contents: &[u8]| {
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage: wgpu::BufferUsages::STORAGE,
                    })
            };
            // What wgpu makes is all zeros.
            let made = |label, bytes: u64, usage: wgpu::BufferUsages| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let held = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST;
            let cells = sent("gauge-cascade-cells", bytemuck::cast_slice(volume.cells));
            let dirs = sent(
                "gauge-cascade-dirs",
                bytemuck::cast_slice(volume.directions),
            );
            let vectors = made("gauge-cascade-vectors", vectors_bytes(dims), held);
            let light = made("gauge-cascade-light", light_bytes(dims), held);
            let levels = made("gauge-cascade-levels", 4 * numbers as u64, held);
            let scalars_len = PARTIALS + SUMS * parts;
            let scalars = made("gauge-cascade-scalars", 4 * scalars_len as u64, held);
            let channel = 4 * n as u64;
            self.queue.write_buffer(
                &vectors,
                2 * 3 * channel,
                bytemuck::cast_slice(volume.source),
            );
            for (c, numbers) in volume.diffusion.chunks_exact(4 * n).enumerate() {
                self.queue.write_buffer(
                    &levels,
                    c as u64 * FIELDS as u64 * channel,
                    bytemuck::cast_slice(numbers),
                );
            }

            let mut recorded = Recorded {
                gpu: self,
                kernels,
                buffers: [&cells, &vectors, &light, &levels, &dirs, &scalars],
                encoder: self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("gauge-cascade-enc"),
                    }),
            };
            for pair in grids.windows(2) {
                let params = Params {
                    grid: pair[0],
                    coarse: pair[1],
                    ..params
                };
                let [x, y, z, _] = pair[1];
                recorded.run("coarsen", params, (x * y * z) as usize);
            }
            recorded.sweep(params, 0, 1, WITH_EXTERNAL);
            for step in 0..steps {
                let mut params = params;
                params.slots[2] = step as u32;
                let to = (FIRST_BASIS + 2 * (step % WINDOW)) as u32;
                recorded.cycle(params, &grids, to);
                recorded.sweep(params, to, to + 1, LEFT_OVER);
                recorded.run("products", params, SUMS * parts);
                recorded.run("sums", params, SUMS);
                recorded.run("decide", params, 1);
                recorded.run("advance", params, 3 * n);
                // A step is a submission, so that no one of them holds a screen's GPU for long.
                recorded.submit();
            }
            recorded.run("positive", params, 3 * n);
            recorded.sweep(params, 0, FINAL, WITH_EXTERNAL | ALWAYS);
            let staging = made(
                "gauge-cascade-read",
                3 * channel + 16,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
            let encoder = &mut recorded.encoder;
            let from = u64::from(FINAL) * 3 * channel;
            encoder.copy_buffer_to_buffer(&vectors, from, &staging, 0, Some(3 * channel));
            encoder.copy_buffer_to_buffer(&scalars, 0, &staging, 3 * channel, Some(16));
            let submission = recorded.submit();
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if val_err.is_some() || oom_err.is_some() || self.failed.load(Ordering::Relaxed) {
                return None;
            }
            (staging, submission)
        };

        let mut light = self.map_f32_buffer(&staging, submission, 3 * n + 4)?;
        let said = light.split_off(3 * n);
        if light.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(CascadeLight {
            light,
            sweeps: said[3] as usize + 2,
            rel_res: (said[1] / said[0].max(f32::MIN_POSITIVE)).sqrt(),
        })
    }
}

fn vectors_bytes(dims: [usize; 3]) -> u64 {
    ((FIRST_BASIS + 2 * WINDOW) * 3 * 4) as u64 * dims.iter().product::<usize>() as u64
}

/// A cell's source, and the rays of the middle and the far cascade that fall to it.
fn light_bytes(dims: [usize; 3]) -> u64 {
    (1 + 4 + 2) * 16 * dims.iter().product::<usize>() as u64
}
