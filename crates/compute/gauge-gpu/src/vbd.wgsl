// Graph-Colored Augmented Vertex Block Descent (AVBD, Chen et al., SIGGRAPH 2024/2025)
// GPU compute kernel solving exact per-vertex 3x3 local Newton systems in parallel per color group
// with per-iteration dual penalty escalation, optional SOR/Chebyshev relaxation, and plane friction.
// Strictly 7 storage buffers per bind group (OpenCL / WebGPU / Metal / Vulkan portable).

struct VbdUniforms {
    // color_offset, color_count, plane_count (0..=4), vertex_count
    counts: vec4<u32>,
    // inv_dt_sq, stretch_k, iter_kappa, d_hat
    params: vec4<f32>,
    // relax_omega, friction_mu, pad0, pad1
    avbd: vec4<f32>,
    // Up to 4 half-space planes: dot(x, plane.xyz) >= plane.w
    plane0: vec4<f32>,
    plane1: vec4<f32>,
    plane2: vec4<f32>,
    plane3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VbdUniforms;
// Current vertex positions [x, y, z, mass] (mass <= 0 => hard-pinned).
@group(0) @binding(1) var<storage, read_write> pos_mass: array<vec4<f32>>;
// Inertial target y = x_n + dt*v_n + dt^2*g [yx, yy, yz, pin_stiffness].
@group(0) @binding(2) var<storage, read> target_pin: array<vec4<f32>>;
// Packed [0..n): rest positions [rx, ry, rz, has_pin_target]; optional [n..2n): soft pin targets [px, py, pz, 0].
@group(0) @binding(3) var<storage, read> rest_pos: array<vec4<f32>>;
// CSR adjacency row_ptr (len = n + 1).
@group(0) @binding(4) var<storage, read> row_ptr: array<u32>;
// CSR adjacency col_idx (len = nnz).
@group(0) @binding(5) var<storage, read> col_idx: array<u32>;
// CSR edge weights w_ij >= 0 (len = nnz).
@group(0) @binding(6) var<storage, read> edge_weights: array<f32>;
// Color-grouped vertex index list.
@group(0) @binding(7) var<storage, read> color_verts: array<u32>;

fn get_plane(idx: u32) -> vec4<f32> {
    if idx == 0u {
        return u.plane0;
    }
    if idx == 1u {
        return u.plane1;
    }
    if idx == 2u {
        return u.plane2;
    }
    return u.plane3;
}

fn solve_spd_3x3(
    h00: f32, h01: f32, h02: f32,
    h11: f32, h12: f32, h22: f32,
    b: vec3<f32>,
) -> vec3<f32> {
    let c00 = h11 * h22 - h12 * h12;
    let c01 = -(h01 * h22 - h12 * h02);
    let c02 = h01 * h12 - h11 * h02;
    let c11 = h00 * h22 - h02 * h02;
    let c12 = -(h00 * h12 - h01 * h02);
    let c22 = h00 * h11 - h01 * h01;
    let det = h00 * c00 + h01 * c01 + h02 * c02;
    if abs(det) <= 1e-12 {
        let diag = max(vec3<f32>(h00, h11, h22), vec3<f32>(1e-6));
        return b / diag;
    }
    let inv = 1.0 / det;
    return vec3<f32>(
        (c00 * b.x + c01 * b.y + c02 * b.z) * inv,
        (c01 * b.x + c11 * b.y + c12 * b.z) * inv,
        (c02 * b.x + c12 * b.y + c22 * b.z) * inv,
    );
}

@compute @workgroup_size(64)
fn vbd_color_sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    let local = id.x;
    if local >= u.counts.y {
        return;
    }
    let vi = color_verts[u.counts.x + local];
    let pm = pos_mass[vi];
    let mass = pm.w;
    if mass <= 0.0 {
        return;
    }
    let xi = pm.xyz;
    let tp = target_pin[vi];
    let rest_entry = rest_pos[vi];
    let ri = rest_entry.xyz;

    // 1. Inertial term: (m / dt^2) * (x_i - y_i)
    let m_h2 = mass * u.params.x;
    var g = m_h2 * (xi - tp.xyz);
    var h00 = m_h2;
    var h11 = m_h2;
    var h22 = m_h2;
    var h01 = 0.0;
    var h02 = 0.0;
    var h12 = 0.0;

    // 2. DEC cotangent membrane stretch: ks * sum_j w_ij * ((x_i - r_i) - (x_j - r_j))
    let ks = u.params.y;
    if ks > 0.0 {
        let di = xi - ri;
        let r0 = row_ptr[vi];
        let r1 = row_ptr[vi + 1u];
        var w_sum = 0.0;
        var lap = vec3<f32>(0.0);
        for (var e: u32 = r0; e < r1; e += 1u) {
            let vj = col_idx[e];
            let w = edge_weights[e];
            let dj = pos_mass[vj].xyz - rest_pos[vj].xyz;
            lap += w * (di - dj);
            w_sum += w;
        }
        g += ks * lap;
        let kh = ks * w_sum;
        h00 += kh;
        h11 += kh;
        h22 += kh;
    }

    // 3. Optional compliant soft-pin toward pin target (or rest_pos if no custom target).
    if tp.w > 0.0 {
        var pin_tgt = ri;
        if rest_entry.w > 0.5 {
            pin_tgt = rest_pos[u.counts.w + vi].xyz;
        }
        g += tp.w * (xi - pin_tgt);
        h00 += tp.w;
        h11 += tp.w;
        h22 += tp.w;
    }

    // 4. Augmented VBD IPC C2 log-barriers against up to 4 half-space planes dot(x, n) - offset > 0
    //    with per-iteration escalated penalty u.params.z and optional tangential Coulomb friction.
    let plane_count = min(u.counts.z, 4u);
    let d_hat = u.params.w;
    let kappa = u.params.z;
    let mu = u.avbd.y;
    for (var pi: u32 = 0u; pi < plane_count; pi += 1u) {
        let pl = get_plane(pi);
        let n = pl.xyz;
        let d = dot(xi, n) - pl.w;
        if d < d_hat {
            let d_safe = max(d, 1e-4);
            let gap = d_safe - d_hat;
            let ln_r = log(d_safe / d_hat);
            let db = -2.0 * gap * ln_r - (gap * gap) / d_safe;
            let d2b = max(-2.0 * ln_r - 4.0 * gap / d_safe + (gap * gap) / (d_safe * d_safe), 0.0);
            let fn_mag = max(-kappa * db, 0.0);
            g += (kappa * db) * n;
            let kh = kappa * d2b;
            h00 += kh * n.x * n.x;
            h01 += kh * n.x * n.y;
            h02 += kh * n.x * n.z;
            h11 += kh * n.y * n.y;
            h12 += kh * n.y * n.z;
            h22 += kh * n.z * n.z;

            // Smooth tangential IPC friction regularizer opposing slip relative to inertial target.
            if mu > 0.0 && fn_mag > 0.0 {
                let rel = xi - tp.xyz;
                let rel_t = rel - n * dot(rel, n);
                let slip = length(rel_t);
                let eps_f = 1e-3;
                let denom = sqrt(slip * slip + eps_f * eps_f);
                let kf = (mu * fn_mag) / denom;
                g += kf * rel_t;
                // Tangential projector I - n n^T added to Hessian for unconditional SPD descent.
                h00 += kf * (1.0 - n.x * n.x);
                h01 += kf * (-n.x * n.y);
                h02 += kf * (-n.x * n.z);
                h11 += kf * (1.0 - n.y * n.y);
                h12 += kf * (-n.y * n.z);
                h22 += kf * (1.0 - n.z * n.z);
            }
        }
    }

    let dx = solve_spd_3x3(h00, h01, h02, h11, h12, h22, -g);
    let omega = clamp(u.avbd.x, 0.25, 1.85);
    var x_next = xi + omega * dx;
    for (var pi: u32 = 0u; pi < plane_count; pi += 1u) {
        let pl = get_plane(pi);
        let n = pl.xyz;
        let d_next = dot(x_next, n) - pl.w;
        if d_next < 1e-4 {
            x_next += n * (1e-4 - d_next);
        }
    }
    pos_mass[vi] = vec4<f32>(x_next, mass);
}
