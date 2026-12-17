// Embedded Plane 1 Oracle Compute Kernels (Level-A + Level-B OpGraph)
// Strictly <= 5 storage buffers per bind group for WebGPU / Vulkan / Metal / DX12 / OpenCL parity.
// Reads pure-data .kmdl weight slabs resident in VRAM via kerf-gpu::oracle::DeviceWeightCache.

struct OracleUniforms {
    // (nx, ny, nz, flags_or_use_mask)
    dims: vec4<u32>,
    // (rows, d_in, d_out, act_kind: 0=Id, 1=Relu, 2=Silu, 3=Gelu, 4=Tanh)
    shape: vec4<u32>,
    // (w_offset_words, b_offset_words, has_bias, total_elems)
    offsets: vec4<u32>,
    // (scale, bias, pad0, pad1)
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OracleUniforms;
@group(0) @binding(1) var<storage, read> input_a: array<f32>;
@group(0) @binding(2) var<storage, read> weights_slab: array<f32>;
@group(0) @binding(3) var<storage, read> mask_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_buf: array<f32>;

fn is_solid(id: u32) -> bool {
    if u.dims.w == 0u {
        return false;
    }
    return mask_buf[id] != 0u;
}

fn apply_activation(x: f32, kind: u32) -> f32 {
    if kind == 1u {
        return max(x, 0.0);
    }
    if kind == 2u {
        return x / (1.0 + exp(-x));
    }
    if kind == 3u {
        let c = 0.7978846;
        return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
    }
    if kind == 4u {
        return tanh(x);
    }
    return x;
}

// Level-A Stage 1: Symmetric 7-point 3D stencil half-pass `scratch = S(input_a)`
// reading `[w_center, w_face]` directly from the VRAM-resident .kmdl slab.
@compute @workgroup_size(64)
fn stencil_precond_half_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    let total = u.offsets.w;
    if id >= total {
        return;
    }
    if is_solid(id) {
        scratch[id] = 0.0;
        return;
    }
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let slab = nx * ny;
    let k = id / slab;
    let rem = id - k * slab;
    let j = rem / nx;
    let i = rem - j * nx;

    let w_off = u.offsets.x;
    let wc = weights_slab[w_off];
    let wf = weights_slab[w_off + 1u];

    var nbr = 0.0;
    if i > 0u && !is_solid(id - 1u) {
        nbr += input_a[id - 1u];
    }
    if i + 1u < nx && !is_solid(id + 1u) {
        nbr += input_a[id + 1u];
    }
    if j > 0u && !is_solid(id - nx) {
        nbr += input_a[id - nx];
    }
    if j + 1u < ny && !is_solid(id + nx) {
        nbr += input_a[id + nx];
    }
    if k > 0u && !is_solid(id - slab) {
        nbr += input_a[id - slab];
    }
    if k + 1u < nz && !is_solid(id + slab) {
        nbr += input_a[id + slab];
    }
    scratch[id] = wc * input_a[id] + wf * nbr;
}

// Level-A Stage 2: Adjoint half-pass `output_buf = S^T(scratch) = S^T S (input_a)`,
// structurally guaranteeing Krylov symmetry and positive semi-definiteness in VRAM.
@compute @workgroup_size(64)
fn stencil_precond_half_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    let total = u.offsets.w;
    if id >= total {
        return;
    }
    if is_solid(id) {
        output_buf[id] = 0.0;
        return;
    }
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let slab = nx * ny;
    let k = id / slab;
    let rem = id - k * slab;
    let j = rem / nx;
    let i = rem - j * nx;

    let w_off = u.offsets.x;
    let wc = weights_slab[w_off];
    let wf = weights_slab[w_off + 1u];

    var nbr = 0.0;
    if i > 0u && !is_solid(id - 1u) {
        nbr += scratch[id - 1u];
    }
    if i + 1u < nx && !is_solid(id + 1u) {
        nbr += scratch[id + 1u];
    }
    if j > 0u && !is_solid(id - nx) {
        nbr += scratch[id - nx];
    }
    if j + 1u < ny && !is_solid(id + nx) {
        nbr += scratch[id + nx];
    }
    if k > 0u && !is_solid(id - slab) {
        nbr += scratch[id - slab];
    }
    if k + 1u < nz && !is_solid(id + slab) {
        nbr += scratch[id + slab];
    }
    output_buf[id] = wc * scratch[id] + wf * nbr;
}

// Level-B OpGraph Linear + Activation kernel:
// `output_buf[row * d_out + o] = act(sum_i input_a[row * d_in + i] * W[o, i] + b[o])`
// reading W and optional b directly from the VRAM-resident .kmdl weight slab.
@compute @workgroup_size(64)
fn opgraph_linear_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let rows = u.shape.x;
    let d_in = u.shape.y;
    let d_out = u.shape.z;
    let total = rows * d_out;
    if idx >= total {
        return;
    }
    let row = idx / d_out;
    let o = idx - row * d_out;
    let w_base = u.offsets.x + o * d_in;
    let x_base = row * d_in;

    var acc = 0.0;
    if u.offsets.z != 0u {
        acc = weights_slab[u.offsets.y + o];
    }
    for (var i = 0u; i < d_in; i = i + 1u) {
        acc += input_a[x_base + i] * weights_slab[w_base + i];
    }
    output_buf[idx] = apply_activation(acc, u.shape.w);
}
