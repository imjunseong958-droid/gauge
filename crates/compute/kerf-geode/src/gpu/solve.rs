//! A whole scalar solve in the GPU's memory (`solve.wgsl`): conjugate gradients by a GEODE
//! V-cycle. Single precision there, and as close as is asked here: what
//! an answer leaves over is measured in double precision and solved for again.

use crate::math::cholesky_solve_f64_in_place;
use crate::operator::{ScalarFastOperator, ScalarLevelCache};
use crate::weights::{softplus_f32, GeodeWeights};
use kerf_gpu::wgpu;
use kerf_gpu::wgpu::util::DeviceExt;
use kerf_gpu::Gpu;
use kerf_sim::accel::{ScalarPcgResult, SparseSpdScalarSystem};
use std::sync::OnceLock;

const SOLVE_WGSL: &str = include_str!("solve.wgsl");

/// Numbers a partial sum adds.
const SUMMED: usize = 1024;
/// Where the partial sums start in `scalars`, after the numbers a step is decided by.
const PARTIALS: usize = 8;
/// How much of what a solve in single precision starts from it may be asked to leave.
const CLOSEST: f64 = 1e-5;
const ROUNDS: usize = 6;
/// Iterations to a submission at first and at most: more, and a screen's GPU is held for long.
const BATCH: std::ops::RangeInclusive<usize> = 8..=64;

const KERNELS: [&str; 12] = [
    "combine",
    "multiply",
    "restrict_down",
    "prolong_up",
    "dense",
    "partial_sums",
    "whole_sum",
    "how_far",
    "go",
    "enough",
    "which_way",
    "turn",
];

struct Kernels {
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let entry = |(binding, ty)| wgpu::BindGroupLayoutEntry {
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
        let uniform = wgpu::BufferBindingType::Uniform;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kerf-geode-solve-layout"),
            entries: &[(0, uniform), (1, read), (2, read), (3, write), (4, write)].map(entry),
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kerf-geode-solve"),
            source: wgpu::ShaderSource::Wgsl(SOLVE_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kerf-geode-solve-pl"),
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

fn kernels(gpu: &Gpu) -> Option<&'static Kernels> {
    static KERNELS: OnceLock<Option<Kernels>> = OnceLock::new();
    KERNELS
        .get_or_init(|| match gpu.build(Kernels::new) {
            Ok(kernels) => Some(kernels),
            Err(error) => {
                eprintln!("kerf-geode: scalar solves stay on the CPU: {error}");
                None
            }
        })
        .as_ref()
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    a: u32,
    b: u32,
    c: u32,
    to: u32,
    rows: u32,
    columns: u32,
    diagonal: u32,
    couplings: u32,
    count: u32,
    summed: u32,
    limit: f32,
    x: f32,
    y: f32,
    z: f32,
    spare: [u32; 2],
}

/// A sparse matrix: where its rows, columns, diagonal and couplings start.
#[derive(Clone, Copy)]
struct Matrix {
    rows: u32,
    columns: u32,
    diagonal: u32,
    couplings: u32,
}

impl Matrix {
    fn params(self) -> Params {
        Params {
            rows: self.rows,
            columns: self.columns,
            diagonal: self.diagonal,
            couplings: self.couplings,
            ..Params::default()
        }
    }
}

/// A solve as it is written down: what goes up, and what an iteration dispatches.
#[derive(Default)]
struct Script {
    index: Vec<u32>,
    values: Vec<f32>,
    /// How many numbers its vectors hold together.
    vectors: usize,
}

type Dispatch = (&'static str, Params);

impl Script {
    fn vector(&mut self, n: usize) -> u32 {
        self.vectors += n;
        (self.vectors - n) as u32
    }

    fn numbers(&mut self, numbers: impl IntoIterator<Item = f32>) -> u32 {
        let start = self.values.len() as u32;
        self.values.extend(numbers);
        start
    }

    /// The rows and columns of `pairs` coupled both ways, and which pair each is.
    fn pattern(&mut self, n: usize, pairs: &[(u32, u32)]) -> (u32, u32, Vec<u32>) {
        let mut starts = vec![0u32; n + 1];
        for &(a, b) in pairs {
            starts[a as usize + 1] += 1;
            starts[b as usize + 1] += 1;
        }
        for i in 0..n {
            starts[i + 1] += starts[i];
        }
        let (mut next, mut columns, mut pair) = (
            starts.clone(),
            vec![0u32; 2 * pairs.len()],
            vec![0u32; 2 * pairs.len()],
        );
        for (e, &(a, b)) in pairs.iter().enumerate() {
            for (row, column) in [(a, b), (b, a)] {
                let at = next[row as usize] as usize;
                next[row as usize] += 1;
                columns[at] = column;
                pair[at] = e as u32;
            }
        }
        let rows = self.index.len() as u32;
        self.index.extend(starts);
        let first = self.index.len() as u32;
        self.index.extend(columns);
        (rows, first, pair)
    }

    fn matrix(
        &mut self,
        (rows, columns, pair): &(u32, u32, Vec<u32>),
        diagonal: &[f32],
        couplings: &[f32],
    ) -> Matrix {
        Matrix {
            rows: *rows,
            columns: *columns,
            diagonal: self.numbers(diagonal.iter().copied()),
            couplings: self.numbers(pair.iter().map(|&e| couplings[e as usize])),
        }
    }
}

/// `x a + y M c` into `to`.
fn multiply(m: Matrix, n: usize, (x, a): (f32, u32), (y, c): (f32, u32), to: u32) -> Dispatch {
    let params = Params {
        a,
        c,
        to,
        x,
        y,
        count: n as u32,
        ..m.params()
    };
    ("multiply", params)
}

/// `x a + y b + W c` into `to`, `W` starting at `weights`.
fn combine(
    weights: u32,
    n: usize,
    (x, a): (f32, u32),
    (y, b): (f32, u32),
    (z, c): (f32, u32),
    to: u32,
) -> Dispatch {
    let params = Params {
        a,
        b,
        c,
        to,
        diagonal: weights,
        count: n as u32,
        x,
        y,
        z,
        ..Params::default()
    };
    ("combine", params)
}

/// What a level's cycle leaves in `to` of what is in `from`, as `ScalarFastOperator::apply_vcycle`
/// makes it.
fn cycle(
    script: &mut Script,
    levels: &[ScalarLevelCache],
    weights: &GeodeWeights,
    at: usize,
    [from, to]: [u32; 2],
    out: &mut Vec<Dispatch>,
) -> Option<()> {
    let level = &levels[at];
    let n = level.num_nodes;
    let none = (0.0, 0);
    if let (Some(factor), Some(free)) = (&level.coarsest_chol_1d, &level.coarsest_free_idx) {
        let inverse = script.numbers(inverse(factor, free, &level.p_active, n));
        let params = Params {
            a: from,
            to,
            diagonal: inverse,
            count: n as u32,
            ..Params::default()
        };
        out.push(("dense", params));
        return Some(());
    }
    if level.w_fused.len() != n || level.a_diag.len() != n {
        return None;
    }
    let pattern = script.pattern(n, &level.edge_pairs);
    let a = script.matrix(&pattern, &level.a_diag, &level.a_off);
    let w = script.numbers(level.w_fused.iter().copied());
    if at + 1 == levels.len() {
        let logits = weights.coarse_poly_logits();
        if at == 0 || logits.is_empty() || level.edge_pairs.is_empty() {
            let (first, left) = (script.vector(n), script.vector(n));
            out.push(combine(w, n, none, none, (1.0, from), first));
            out.push(multiply(a, n, (1.0, from), (-1.0, first), left));
            out.push(combine(w, n, (1.0, first), none, (1.0, left), to));
            return Some(());
        }
        let powers: Vec<u32> = logits.iter().map(|_| script.vector(n)).collect();
        let mut before = from;
        for &power in &powers {
            out.push(multiply(a, n, (1.0, before), (-0.45, before), power));
            before = power;
        }
        let (sum, next) = (script.vector(n), script.vector(n));
        for (m, &power) in powers.iter().enumerate().rev() {
            let carried = if m + 1 == powers.len() { 0.0 } else { 1.0 };
            let weight = softplus_f32(logits[m]);
            out.push(combine(w, n, (carried, sum), none, (weight, power), next));
            out.push(multiply(a, n, (1.0, next), (-0.45, next), sum));
        }
        out.push(combine(w, n, (1.0, sum), none, (1.0, from), to));
        return Some(());
    }

    let next = &levels[at + 1];
    let (parents, shares) = (next.fine_to_coarse.as_ref()?, next.r_scalar.as_ref()?);
    let [first, left, spread, gained] = [0; 4].map(|_| script.vector(n));
    let coarse = [0; 2].map(|_| script.vector(next.num_nodes));
    let smoothed = (!level.prol_diag.is_empty())
        .then(|| script.matrix(&pattern, &level.prol_diag, &level.prol_off));
    let shares = script.numbers(shares.iter().copied());
    let children = {
        let mut starts = vec![0u32; next.num_nodes + 1];
        for &parent in parents {
            starts[parent as usize + 1] += 1;
        }
        for i in 0..next.num_nodes {
            starts[i + 1] += starts[i];
        }
        let (mut slot, mut children) = (starts.clone(), vec![0u32; n]);
        for (child, &parent) in parents.iter().enumerate() {
            children[slot[parent as usize] as usize] = child as u32;
            slot[parent as usize] += 1;
        }
        let rows = script.index.len() as u32;
        script.index.extend(starts);
        let columns = script.index.len() as u32;
        script.index.extend(children);
        (rows, columns)
    };
    let to_parent = script.index.len() as u32;
    script.index.extend(parents);

    out.push(combine(w, n, none, none, (1.0, from), first));
    out.push(multiply(a, n, (1.0, from), (-1.0, first), left));
    let mut down = left;
    if let Some(p) = smoothed {
        out.push(multiply(p, n, none, (1.0, left), spread));
        down = spread;
    }
    let restricted = Params {
        a: down,
        to: coarse[0],
        rows: children.0,
        columns: children.1,
        diagonal: shares,
        count: next.num_nodes as u32,
        ..Params::default()
    };
    out.push(("restrict_down", restricted));
    cycle(script, levels, weights, at + 1, coarse, out)?;
    let prolonged = Params {
        a: coarse[1],
        to: spread,
        columns: to_parent,
        diagonal: shares,
        count: n as u32,
        ..Params::default()
    };
    out.push(("prolong_up", prolonged));
    let gain = level.coarse_gain;
    if let Some(p) = smoothed {
        out.push(multiply(p, n, none, (gain, spread), gained));
    } else {
        out.push(combine(w, n, (gain, spread), none, (0.0, spread), gained));
    }
    out.push(multiply(a, n, (1.0, left), (-1.0, gained), left));
    out.push(combine(w, n, (1.0, first), (1.0, gained), (1.0, left), to));
    Some(())
}

/// The matrix a Cholesky factor over the `free` of `n` nodes solves by, all of it.
fn inverse(factor: &[f64], free: &[usize], active: &[f32], n: usize) -> Vec<f32> {
    let m = free.len();
    let mut all = vec![0.0f32; n * n];
    for (j, &column) in free.iter().enumerate() {
        let mut unit = vec![0.0f64; m];
        unit[j] = f64::from(active[column]);
        cholesky_solve_f64_in_place(factor, &mut unit, m);
        for (i, &row) in free.iter().enumerate() {
            all[row * n + column] = active[row] * unit[i] as f32;
        }
    }
    all
}

/// The numbers a step is decided by, as `solve.wgsl` keeps them.
const RZ: u32 = 0;
const PQ: u32 = 1;
const RR: u32 = 2;
const RZ_NEXT: u32 = 3;
const OVER: usize = 6;
const STEPS: usize = 7;

/// Solves `system` for `rhs` into `x` by the V-cycle of `operator`.
/// `None` where the GPU has nothing to say, with `x` as it was.
pub(crate) fn solve_scalar(
    system: &SparseSpdScalarSystem,
    operator: &ScalarFastOperator,
    weights: &GeodeWeights,
    rhs: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iters: usize,
) -> Option<ScalarPcgResult> {
    if system.n < super::GEODE_GPU_SOLVE_MIN_NODES {
        return None;
    }
    let gpu = kerf_gpu::shared()?;
    let kernels = kernels(gpu)?;
    let n = system.n;
    if n == 0 || rhs.len() != n || x.len() != n || !system.diag.iter().all(|&d| d > 0.0) {
        return None;
    }

    // Numbers near 1 in single precision, whatever a mesh is measured in.
    let unit = system.diag.iter().sum::<f64>() / n as f64;
    let mut script = Script::default();
    let [solution, left, better, along, gives] = [0; 5].map(|_| script.vector(n));
    let pairs: Vec<(u32, u32)> = system.edges.iter().map(|e| (e.0, e.1)).collect();
    let pattern = script.pattern(n, &pairs);
    let diagonal: Vec<f32> = system.diag.iter().map(|&d| (d / unit) as f32).collect();
    let couplings: Vec<f32> = system.edges.iter().map(|e| (-e.2 / unit) as f32).collect();
    let a = script.matrix(&pattern, &diagonal, &couplings);
    let none = (0.0, 0);
    let mut improve = Vec::new();
    let top = operator.levels.first()?;
    let multiplies = weights.cfg.use_multiplicative_vcycle && weights.cfg.use_multigrid;
    if !multiplies || top.num_nodes != n || top.s0_fused.len() != n {
        return None;
    }
    // How large it makes a vector does not matter to conjugate gradients.
    let scaled = unit.sqrt() as f32;
    let scales = (0..n).map(|i| scaled * top.d_inv_sqrt[i] * top.s0_fused[i]);
    let scales = script.numbers(scales);
    let ends = [0; 2].map(|_| script.vector(n));
    improve.push(combine(scales, n, none, none, (1.0, left), ends[0]));
    let levels = &operator.levels;
    cycle(&mut script, levels, weights, 0, ends, &mut improve)?;
    improve.push(combine(scales, n, none, none, (1.0, ends[1]), better));
    let product = |a: u32, b: u32, to: u32| {
        let params = Params {
            a,
            b,
            to,
            count: n as u32,
            summed: SUMMED as u32,
            ..Params::default()
        };
        [("partial_sums", params), ("whole_sum", params)]
    };
    let whole = |a, b, c, to| Params {
        a,
        b,
        c,
        to,
        count: n as u32,
        ..Params::default()
    };
    let mut start = improve.clone();
    start.extend(product(left, better, RZ));
    start.push(combine(0, n, (1.0, better), none, (0.0, better), along));
    let iteration = |limit: f32| {
        let mut all = vec![multiply(a, n, none, (1.0, along), gives)];
        all.extend(product(along, gives, PQ));
        all.push(("how_far", Params::default()));
        all.push(("go", whole(solution, along, gives, left)));
        all.extend(product(left, left, RR));
        let limit = Params {
            limit,
            ..Params::default()
        };
        all.push(("enough", limit));
        all.extend(improve.iter().copied());
        all.extend(product(left, better, RZ_NEXT));
        all.push(("which_way", Params::default()));
        all.push(("turn", whole(better, 0, 0, along)));
        all
    };

    let limits = gpu.device().limits();
    let most = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let parts = n.div_ceil(SUMMED);
    let numbers = [script.index.len(), script.values.len(), script.vectors];
    if numbers.iter().any(|&count| 4 * count as u64 > most) {
        return None;
    }
    let made = gpu.build(|device| {
        let sent = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let held = |label, count: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 4 * count as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let kept = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let read = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        // Never empty, which a binding may not be.
        script.index.push(0);
        [
            sent("kerf-geode-index", bytemuck::cast_slice(&script.index)),
            sent("kerf-geode-values", bytemuck::cast_slice(&script.values)),
            held("kerf-geode-vectors", script.vectors, kept),
            held("kerf-geode-scalars", PARTIALS + parts, kept),
            held("kerf-geode-said", PARTIALS, read),
            held("kerf-geode-answer", n, read),
        ]
    });
    let [index, values, vectors, scalars, said, answered] = made.ok()?;
    // A dispatch made ready, which can be recorded any number of times.
    let ready = |all: &[Dispatch]| -> Option<Vec<(usize, wgpu::BindGroup, u32)>> {
        gpu.build(|device| {
            all.iter()
                .filter_map(|(name, params)| {
                    let kernel = KERNELS.iter().position(|kernel| kernel == name)?;
                    let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("kerf-geode-solve-uni"),
                        contents: bytemuck::bytes_of(params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bound = [&uniforms, &index, &values, &vectors, &scalars];
                    let entries: Vec<_> = (0..)
                        .zip(bound)
                        .map(|(binding, buffer)| wgpu::BindGroupEntry {
                            binding,
                            resource: buffer.as_entire_binding(),
                        })
                        .collect();
                    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("kerf-geode-solve-bg"),
                        layout: &kernels.layout,
                        entries: &entries,
                    });
                    let elements = match *name {
                        "partial_sums" => parts as u32,
                        "whole_sum" | "how_far" | "enough" | "which_way" => 1,
                        _ => params.count,
                    };
                    Some((kernel, group, elements))
                })
                .collect()
        })
        .ok()
    };
    let record = |encoder: &mut wgpu::CommandEncoder, all: &[(usize, wgpu::BindGroup, u32)]| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kerf-geode-solve"),
            timestamp_writes: None,
        });
        for (kernel, group, elements) in all {
            pass.set_pipeline(&kernels.pipelines[*kernel]);
            pass.set_bind_group(0, group, &[]);
            gpu.dispatch_elements_64(&mut pass, *elements);
        }
    };
    let start = ready(&start)?;

    let size = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut answer = vec![0.0; n];
    let mut over = rhs.to_vec();
    let mut result = ScalarPcgResult {
        iters: 0,
        rel_res: if size > 1e-18 { 1.0 } else { 0.0 },
        accelerator_used: true,
    };
    for _ in 0..ROUNDS {
        if result.rel_res <= tol || result.iters >= max_iters {
            break;
        }
        let from = result.rel_res * size;
        // A little closer than asked, for what single precision loses on the way.
        let aim = (0.8 * tol / result.rel_res).max(CLOSEST);
        let step = ready(&iteration((aim * aim) as f32))?;
        let mut sent = vec![0.0f32; 2 * n];
        for (to, &v) in sent[n..].iter_mut().zip(&over) {
            *to = (v / from) as f32;
        }
        let (mut batch, mut first, mut iters) = (*BATCH.start(), true, 0);
        loop {
            let count = batch.min(max_iters - result.iters - iters);
            let submission = gpu.submit_checked("a scalar solve", |device, queue| {
                if first {
                    // The answer and what is left lie one after the other.
                    queue.write_buffer(&vectors, 0, bytemuck::cast_slice(&sent));
                    queue.write_buffer(&scalars, 0, &[0; 4 * PARTIALS]);
                }
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kerf-geode-solve"),
                });
                if first {
                    record(&mut encoder, &start);
                }
                for _ in 0..count {
                    record(&mut encoder, &step);
                }
                let bytes = 4 * PARTIALS as u64;
                encoder.copy_buffer_to_buffer(&scalars, 0, &said, 0, Some(bytes));
                encoder.copy_buffer_to_buffer(&vectors, 0, &answered, 0, Some(4 * n as u64));
                Some(encoder.finish())
            })?;
            first = false;
            let now = gpu.read_f32_buffer(&said, submission.0, PARTIALS)?;
            iters = now[STEPS] as usize;
            if now[OVER] > 0.0 || result.iters + iters >= max_iters {
                break;
            }
            batch = (2 * batch).min(*BATCH.end());
        }
        let better = gpu.read_f32_buffer(&answered, None, n)?;
        if better.iter().any(|v| !v.is_finite()) {
            return None;
        }
        for (answer, &better) in answer.iter_mut().zip(&better) {
            *answer += f64::from(better) * from / unit;
        }
        system.apply(&answer, &mut over);
        let mut sum = 0.0;
        for (over, &rhs) in over.iter_mut().zip(rhs) {
            *over = rhs - *over;
            sum += *over * *over;
        }
        let before = std::mem::replace(&mut result.rel_res, sum.sqrt() / size);
        result.iters += iters;
        // What another round does not make smaller is as close as this comes.
        if iters == 0 || result.rel_res > 0.5 * before {
            break;
        }
    }
    (result.rel_res <= tol || result.iters >= max_iters).then(|| {
        x.copy_from_slice(&answer);
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::torus;
    use crate::GeodeRuntime;
    use kerf_sim::accel::SpdOperator;

    #[test]
    fn the_solve_is_written_out_for_opencl() {
        assert_eq!(kerf_gpu_cl::write_out_all(SOLVE_WGSL), Ok(12));
    }

    #[test]
    fn a_solve_on_the_gpu_is_the_cpus_step_for_step() {
        if kerf_gpu::shared().is_none() {
            return;
        }
        let cap =
            crate::build_geode_capsule("geode.gpu.test", crate::GeodeConfig::core(), true, 42)
                .expect("sheaf test capsule");
        let geode = GeodeRuntime::from_capsule(std::sync::Arc::new(cap)).expect("sheaf runtime");
        for (around, across, reach) in [(128, 64, 0.1), (384, 192, 0.05)] {
            let system = torus(around, across, reach);
            let operator = geode
                .build_operator_from_graph(&system.to_physics_graph(), &[], None)
                .expect("sheaf operator");
            assert!(operator.num_levels() > 4, "{}", operator.num_levels());
            let rhs: Vec<f64> = (0..system.n)
                .map(|i| system.mass[i] * if i % 7 < 3 { 1.0 } else { 0.1 })
                .collect();
            let (mut here, mut there) = (vec![0.0; system.n], vec![0.0; system.n]);
            // The same iterations, one V-cycle at a time.
            let (mut r, mut z) = (rhs.clone(), vec![0.0; system.n]);
            operator.apply_spd(&r, &mut z).expect("a V-cycle");
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let (mut p, mut q, mut rz) = (z.clone(), vec![0.0; system.n], dot(&r, &z));
            let mut steps = 0;
            while dot(&r, &r) > 1e-8 * dot(&rhs, &rhs) {
                system.apply(&p, &mut q);
                let alpha = rz / dot(&p, &q);
                for i in 0..system.n {
                    here[i] += alpha * p[i];
                    r[i] -= alpha * q[i];
                }
                operator.apply_spd(&r, &mut z).expect("a V-cycle");
                let next = dot(&r, &z);
                for i in 0..system.n {
                    p[i] = z[i] + next / rz * p[i];
                }
                rz = next;
                steps += 1;
            }
            let solved = operator
                .solve_scalar_system(&system, &rhs, &mut there, 1e-4, 200)
                .expect("the GPU says");
            let peak = here.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let worst = here
                .iter()
                .zip(&there)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!(
                "{} nodes: {steps} here, {solved:?}, worst {worst:.1e} of {peak}",
                system.n
            );
            assert!(solved.iters.abs_diff(steps) <= 1);
            assert!(worst < 1e-3 * peak);

            // Closer than single precision goes in one round.
            let close = operator
                .solve_scalar_system(&system, &rhs, &mut there, 1e-10, 400)
                .expect("the GPU says");
            eprintln!("{close:?}");
            assert!(close.rel_res <= 1e-10);
        }
    }
}
