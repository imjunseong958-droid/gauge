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

// A dimension of a dispatch holds at most 65535 workgroups, so a large one comes in rows of them.
fn element(gid: vec3<u32>, groups: vec3<u32>) -> u32 {
    return gid.y * groups.x * 64u + gid.x;
}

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
fn stencil_precond_half_a(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let id = element(gid, groups);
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
fn stencil_precond_half_b(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let id = element(gid, groups);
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
fn opgraph_linear_act(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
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

// ============================================================================
// Level-A WGSL-NeDO (NedoGnnV1) Graph Neural Descent Optimizer Kernels
// ============================================================================
// Uniform packing for NedoGnnV1 passes:
//   u.dims    = (n_verts, hidden_h, edge_count, use_csr)
//   u.shape   = (w_enc_off, b_enc_off, w_msg_off, w_upd_off)
//   u.offsets = (b_upd_off, w_dec_off, b_dec_off, total_elems)
//   u.params  = (step_scale, residual_beta, clip_norm, 0.0)
// Buffers (same 5-storage-buffer bind group):
//   input_a      : [feats (n_verts * 16) || scales (n_verts)]
//   weights_slab : VRAM-resident .kmdl tensor slab
//   mask_buf     : [row_ptr (n_verts + 1) || col_idx (nnz) || bitcast<u32>(edge_stiffness) (nnz)]
//   scratch      : [h0 (n*H) || diff_agg_or_h1 (n*H) || msg_in (n*H)]
//   output_buf   : dq_out (n_verts * 3)

// Pass 1: h0[v, c] = silu(b_enc[c] + dot(W_enc[c, :], feats[v, :]))
@compute @workgroup_size(64)
fn nedo_gnn_encode(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let n_verts = u.dims.x;
    let h = u.dims.y;
    let total = n_verts * h;
    if idx >= total {
        return;
    }
    let v = idx / h;
    let c = idx - v * h;
    let fbase = v * 16u;
    let wbase = u.shape.x + c * 16u;
    var acc = weights_slab[u.shape.y + c];
    for (var f = 0u; f < 16u; f = f + 1u) {
        acc += weights_slab[wbase + f] * input_a[fbase + f];
    }
    scratch[idx] = apply_activation(acc, 2u);
}

// Pass 2: diff_agg[v, c] = stiffness-weighted neighbor difference average in scratch[nH..2nH]
@compute @workgroup_size(64)
fn nedo_gnn_msg_agg(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let n_verts = u.dims.x;
    let h = u.dims.y;
    let nh = n_verts * h;
    if idx >= nh {
        return;
    }
    let v = idx / h;
    let c = idx - v * h;
    if u.dims.w == 0u {
        scratch[nh + idx] = 0.0;
        return;
    }
    let r0 = mask_buf[v];
    let r1 = mask_buf[v + 1u];
    let col_base = n_verts + 1u;
    let stiff_base = col_base + u.dims.z;
    let h0_vc = scratch[idx];
    var diff_sum = 0.0;
    var w_sum = 0.0;
    for (var e = r0; e < r1; e = e + 1u) {
        let nbr = mask_buf[col_base + e];
        if nbr < n_verts {
            let ew = max(bitcast<f32>(mask_buf[stiff_base + e]), 1e-6);
            diff_sum += ew * (scratch[nbr * h + c] - h0_vc);
            w_sum += ew;
        }
    }
    if w_sum > 0.0 {
        scratch[nh + idx] = diff_sum / w_sum;
    } else {
        scratch[nh + idx] = 0.0;
    }
}

// Pass 3: msg_in[v, c] = h0[v, c] + dot(W_msg[c, :], diff_agg[v, :]) in scratch[2nH..3nH]
@compute @workgroup_size(64)
fn nedo_gnn_msg_proj(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let n_verts = u.dims.x;
    let h = u.dims.y;
    let nh = n_verts * h;
    if idx >= nh {
        return;
    }
    let v = idx / h;
    let c = idx - v * h;
    let wbase = u.shape.z + c * h;
    let dbase = nh + v * h;
    var m = 0.0;
    for (var k = 0u; k < h; k = k + 1u) {
        m += weights_slab[wbase + k] * scratch[dbase + k];
    }
    scratch[2u * nh + idx] = scratch[idx] + m;
}

// Pass 4: h1[v, c] = h0[v, c] + silu(b_upd[c] + dot(W_upd[c, :], msg_in[v, :])) into scratch[nH..2nH]
@compute @workgroup_size(64)
fn nedo_gnn_upd_act(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let n_verts = u.dims.x;
    let h = u.dims.y;
    let nh = n_verts * h;
    if idx >= nh {
        return;
    }
    let v = idx / h;
    let c = idx - v * h;
    let wbase = u.shape.w + c * h;
    let mbase = 2u * nh + v * h;
    var acc = weights_slab[u.offsets.x + c];
    for (var k = 0u; k < h; k = k + 1u) {
        acc += weights_slab[wbase + k] * scratch[mbase + k];
    }
    scratch[nh + idx] = scratch[idx] + apply_activation(acc, 2u);
}

// Pass 5: 3D displacement decode + Jacobi-Newton residual skip + norm clamp into output_buf[0..3n]
@compute @workgroup_size(64)
fn nedo_gnn_decode(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let v = element(gid, groups);
    let n_verts = u.dims.x;
    if v >= n_verts {
        return;
    }
    let base = v * 3u;
    let scale_v = input_a[n_verts * 16u + v];
    if scale_v <= 0.0 {
        output_buf[base] = 0.0;
        output_buf[base + 1u] = 0.0;
        output_buf[base + 2u] = 0.0;
        return;
    }
    let h = u.dims.y;
    let nh = n_verts * h;
    let h1_base = nh + v * h;
    let fbase = v * 16u;
    let w_dec_off = u.offsets.y;
    let b_dec_off = u.offsets.z;
    let step_scale = u.params.x;
    let beta = u.params.y;
    let clip_norm = u.params.z;

    var d0 = weights_slab[b_dec_off];
    var d1 = weights_slab[b_dec_off + 1u];
    var d2 = weights_slab[b_dec_off + 2u];
    for (var c = 0u; c < h; c = c + 1u) {
        let hv = scratch[h1_base + c];
        d0 += weights_slab[w_dec_off + c] * hv;
        d1 += weights_slab[w_dec_off + h + c] * hv;
        d2 += weights_slab[w_dec_off + 2u * h + c] * hv;
    }
    var dv = vec3<f32>(
        step_scale * scale_v * (d0 - beta * input_a[fbase]),
        step_scale * scale_v * (d1 - beta * input_a[fbase + 1u]),
        step_scale * scale_v * (d2 - beta * input_a[fbase + 2u]),
    );
    if clip_norm > 0.0 {
        let mag = length(dv);
        if mag > clip_norm && mag > 1e-12 {
            dv = dv * (clip_norm / mag);
        }
    }
    output_buf[base] = dv.x;
    output_buf[base + 1u] = dv.y;
    output_buf[base + 2u] = dv.z;
}

// ============================================================================
// Level-B Declarative OpGraph Kernels (multi-layer SSA execution in one submit)
// ============================================================================

// `output_buf[i] = input_a[i] + u.params.x * rhs[i]` (`u.dims.w != 0` => rhs == input_a).
@compute @workgroup_size(64)
fn opgraph_residual_add(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    if idx >= u.offsets.w {
        return;
    }
    let a = input_a[idx];
    let b = select(scratch[idx], a, u.dims.w != 0u);
    output_buf[idx] = a + u.params.x * b;
}

// `output_buf[i] = input_a[i] * rhs[i]` (`u.dims.w != 0` => rhs == input_a).
@compute @workgroup_size(64)
fn opgraph_elem_mul(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    if idx >= u.offsets.w {
        return;
    }
    let a = input_a[idx];
    let b = select(scratch[idx], a, u.dims.w != 0u);
    output_buf[idx] = a * b;
}

// `output_buf[i] = u.params.x * input_a[i] + u.params.y`.
@compute @workgroup_size(64)
fn opgraph_scale_bias(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    if idx >= u.offsets.w {
        return;
    }
    output_buf[idx] = u.params.x * input_a[idx] + u.params.y;
}

// Per-row LayerNorm over trailing width `d = u.shape.y` (`rows = u.shape.x`),
// with optional `gamma` (`offsets.z & 1`, offset `offsets.x`) and `beta` (`offsets.z & 2`,
// offset `offsets.y`) read directly from the VRAM-resident .kmdl weight slab.
@compute @workgroup_size(64)
fn opgraph_layer_norm(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let row = element(gid, groups);
    let rows = u.shape.x;
    let d = u.shape.y;
    if row >= rows || d == 0u {
        return;
    }
    let base = row * d;
    let inv_d = 1.0 / f32(d);
    var sum = 0.0;
    for (var i = 0u; i < d; i = i + 1u) {
        sum += input_a[base + i];
    }
    let mean = sum * inv_d;
    var var_acc = 0.0;
    for (var i = 0u; i < d; i = i + 1u) {
        let diff = input_a[base + i] - mean;
        var_acc += diff * diff;
    }
    let inv_std = 1.0 / sqrt(var_acc * inv_d + u.params.x);
    let has_gamma = (u.offsets.z & 1u) != 0u;
    let has_beta = (u.offsets.z & 2u) != 0u;
    let g_off = u.offsets.x;
    let b_off = u.offsets.y;
    for (var i = 0u; i < d; i = i + 1u) {
        var val = (input_a[base + i] - mean) * inv_std;
        if has_gamma {
            val = val * weights_slab[g_off + i];
        }
        if has_beta {
            val = val + weights_slab[b_off + i];
        }
        output_buf[base + i] = val;
    }
}

// Single-pass 7-point 3D stencil `output_buf = wc * x + wf * sum_6nbr(x)`.
@compute @workgroup_size(64)
fn opgraph_stencil_3d_7pt(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let id = element(gid, groups);
    if id >= u.offsets.w {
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
    if i > 0u { nbr += input_a[id - 1u]; }
    if i + 1u < nx { nbr += input_a[id + 1u]; }
    if j > 0u { nbr += input_a[id - nx]; }
    if j + 1u < ny { nbr += input_a[id + nx]; }
    if k > 0u { nbr += input_a[id - slab]; }
    if k + 1u < nz { nbr += input_a[id + slab]; }
    output_buf[id] = wc * input_a[id] + wf * nbr;
}

// ============================================================================
// Level-A GEODE v3 (GeodeV3) Phi-Gated Spectral-Split SA-AMG Compute Kernels
// ============================================================================
// Shared 5-storage-buffer bind group (WebGPU / Vulkan / Metal / DX12 / OpenCL portable):
//   u.dims    = (num_edges, hidden_edge, num_nodes, hidden_node)
//   u.shape   = (mem_dim, node_in_offset_floats, edge_eh, node_nh)
//   u.offsets = (node_out_offset_floats, 0, 0, 0)
//   u.params  = (edge_gain_max, 0.0, 0.0, 0.0)
//   input_a      : [edge_feats (E * 11) || node_inputs (N * (22 + mem_dim))]
//   weights_slab : VRAM-resident .kmdl f32-unpacked weight slab (cached once per SHA-256)
//   mask_buf     : 18 tensor f32-word offsets:
//                  [0..6]   e_w0, e_b0, e_w1, e_b1, e_w2, e_b2
//                  [6..10]  n_w0, n_b0, n_w1, n_b1
//                  [10..14] spd_w, spd_b, mom_w, mom_b
//                  [14..18] mem_gate_w, mem_gate_b, mem_cand_w, mem_cand_b
//   scratch      : reusable [h1 || h2] ping-pong activation slab
//   output_buf   : [w_par, w_perp interleaved (2 * E) || node_heads (N * (9 + mem_dim))]

// GEODE Pass 1: EdgeMLP layer 1 (11 -> H_e, SiLU) into scratch[0 .. E*H_e]
@compute @workgroup_size(64)
fn geode_edge_l1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let eh = u.shape.z;
    if idx >= eh {
        return;
    }
    let he = u.dims.y;
    let e = idx / he;
    let c = idx - e * he;
    let w_off = mask_buf[0u] + c * 11u;
    let b_off = mask_buf[1u] + c;
    let x_base = e * 11u;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < 11u; i = i + 1u) {
        acc += weights_slab[w_off + i] * input_a[x_base + i];
    }
    scratch[idx] = apply_activation(acc, 2u);
}

// GEODE Pass 2: EdgeMLP layer 2 (H_e -> H_e, SiLU) into scratch[E*H_e .. 2*E*H_e]
@compute @workgroup_size(64)
fn geode_edge_l2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let eh = u.shape.z;
    if idx >= eh {
        return;
    }
    let he = u.dims.y;
    let e = idx / he;
    let c = idx - e * he;
    let w_off = mask_buf[2u] + c * he;
    let b_off = mask_buf[3u] + c;
    let h_base = e * he;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < he; i = i + 1u) {
        acc += weights_slab[w_off + i] * scratch[h_base + i];
    }
    scratch[eh + idx] = apply_activation(acc, 2u);
}

// GEODE Pass 3: EdgeMLP output (H_e -> 2, gain * sigmoid) into output_buf[0 .. 2*E]
@compute @workgroup_size(64)
fn geode_edge_out(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let e = element(gid, groups);
    let num_edges = u.dims.x;
    if e >= num_edges {
        return;
    }
    let he = u.dims.y;
    let eh = u.shape.z;
    let h_base = eh + e * he;
    let w_off = mask_buf[4u];
    let b_off = mask_buf[5u];
    var r0 = weights_slab[b_off];
    var r1 = weights_slab[b_off + 1u];
    for (var i = 0u; i < he; i = i + 1u) {
        let hv = scratch[h_base + i];
        r0 += weights_slab[w_off + i] * hv;
        r1 += weights_slab[w_off + he + i] * hv;
    }
    let gain = u.params.x;
    output_buf[e * 2u] = gain / (1.0 + exp(-r0));
    output_buf[e * 2u + 1u] = gain / (1.0 + exp(-r1));
}

// GEODE Pass 4: NodeMLP layer 1 ((22 + mem_dim) -> H_n, SiLU) into scratch[0 .. N*H_n]
@compute @workgroup_size(64)
fn geode_node_l1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let nh = u.shape.w;
    if idx >= nh {
        return;
    }
    let hn = u.dims.w;
    let in_dim = 22u + u.shape.x;
    let v = idx / hn;
    let c = idx - v * hn;
    let x_base = u.shape.y + v * in_dim;
    let w_off = mask_buf[6u] + c * in_dim;
    let b_off = mask_buf[7u] + c;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < in_dim; i = i + 1u) {
        acc += weights_slab[w_off + i] * input_a[x_base + i];
    }
    scratch[idx] = apply_activation(acc, 2u);
}

// GEODE Pass 5: NodeMLP layer 2 (H_n -> H_n, SiLU) into scratch[N*H_n .. 2*N*H_n]
@compute @workgroup_size(64)
fn geode_node_l2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let idx = element(gid, groups);
    let nh = u.shape.w;
    if idx >= nh {
        return;
    }
    let hn = u.dims.w;
    let v = idx / hn;
    let c = idx - v * hn;
    let h_base = v * hn;
    let w_off = mask_buf[8u] + c * hn;
    let b_off = mask_buf[9u] + c;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < hn; i = i + 1u) {
        acc += weights_slab[w_off + i] * scratch[h_base + i];
    }
    scratch[nh + idx] = apply_activation(acc, 2u);
}

// GEODE Pass 6: SPD head (6) + Momentum head (3) + scalar GRU memory (mem_dim)
// into output_buf[node_out_offset + v * (9 + mem_dim) ..]
@compute @workgroup_size(64)
fn geode_node_heads(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let v = element(gid, groups);
    let num_nodes = u.dims.z;
    if v >= num_nodes {
        return;
    }
    let hn = u.dims.w;
    let dm = u.shape.x;
    let nh = u.shape.w;
    let h_base = nh + v * hn;
    let out_stride = 9u + dm;
    let out_base = u.offsets.x + v * out_stride;

    let spd_w = mask_buf[10u];
    let spd_b = mask_buf[11u];
    for (var o = 0u; o < 6u; o = o + 1u) {
        var acc = weights_slab[spd_b + o];
        let wb = spd_w + o * hn;
        for (var k = 0u; k < hn; k = k + 1u) {
            acc += weights_slab[wb + k] * scratch[h_base + k];
        }
        output_buf[out_base + o] = acc;
    }

    let mom_w = mask_buf[12u];
    let mom_b = mask_buf[13u];
    for (var o = 0u; o < 3u; o = o + 1u) {
        var acc = weights_slab[mom_b + o];
        let wb = mom_w + o * hn;
        for (var k = 0u; k < hn; k = k + 1u) {
            acc += weights_slab[wb + k] * scratch[h_base + k];
        }
        output_buf[out_base + 6u + o] = acc;
    }

    if dm > 0u {
        let in_dim = 22u + dm;
        let hp_base = u.shape.y + v * in_dim + 22u;
        let mh_dim = hn + dm;
        let gw = mask_buf[14u];
        let gb = mask_buf[15u];
        let cw = mask_buf[16u];
        let cb = mask_buf[17u];
        for (var m = 0u; m < dm; m = m + 1u) {
            var zg = weights_slab[gb + m];
            var hc = weights_slab[cb + m];
            let gwb = gw + m * mh_dim;
            let cwb = cw + m * mh_dim;
            for (var k = 0u; k < hn; k = k + 1u) {
                let hv = scratch[h_base + k];
                zg += weights_slab[gwb + k] * hv;
                hc += weights_slab[cwb + k] * hv;
            }
            for (var k = 0u; k < dm; k = k + 1u) {
                let pv = input_a[hp_base + k];
                zg += weights_slab[gwb + hn + k] * pv;
                hc += weights_slab[cwb + hn + k] * pv;
            }
            let z = 1.0 / (1.0 + exp(-zg));
            let h_prev = input_a[hp_base + m];
            output_buf[out_base + 9u + m] = (1.0 - z) * h_prev + z * tanh(hc);
        }
    }
}


