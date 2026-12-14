// Graph-Colored Vertex Block Descent / Augmented VBD (Chen et al., SIGGRAPH 2024/2025)
// GPU compute kernel solving exact per-vertex 3x3 local Newton systems in parallel per color group.

struct VbdUniforms {
    // color_offset, color_count, plane_enabled, sphere_count
    counts: vec4<u32>,
    // inv_dt_sq, stretch_k, contact_kappa, d_hat
    params: vec4<f32>,
    // plane_nx, plane_ny, plane_nz, plane_offset (plane: dot(x, n) >= offset)
    plane: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VbdUniforms;
// Current vertex positions [x, y, z, mass] (mass <= 0 => hard-pinned).
@group(0) @binding(1) var<storage, read_write> pos_mass: array<vec4<f32>>;
// Inertial target y = x_n + dt*v_n + dt^2*g [yx, yy, yz, pin_stiffness].
@group(0) @binding(2) var<storage, read> target_pin: array<vec4<f32>>;
// Rest positions [rx, ry, rz, 0] (for linearized DEC stretch) or soft pin target [px, py, pz, has_pin].
@group(0) @binding(3) var<storage, read> rest_pos: array<vec4<f32>>;
// CSR adjacency row_ptr (len = n + 1).
@group(0) @binding(4) var<storage, read> row_ptr: array<u32>;
// CSR adjacency col_idx (len = nnz).
@group(0) @binding(5) var<storage, read> col_idx: array<u32>;
// CSR edge weights w_ij >= 0 (len = nnz).
@group(0) @binding(6) var<storage, read> edge_weights: array<f32>;
// Color-grouped vertex index list.
@group(0) @binding(7) var<storage, read> color_verts: array<u32>;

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
    let ri = rest_pos[vi].xyz;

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

    // 3. Optional compliant soft-pin toward rest position if tp.w > 0.
    if tp.w > 0.0 {
        g += tp.w * (xi - ri);
        h00 += tp.w;
        h11 += tp.w;
        h22 += tp.w;
    }

    // 4. Optional IPC C2 log-barrier against half-space plane dot(x, n) - offset > 0.
    if u.counts.z != 0u {
        let n = u.plane.xyz;
        let d = dot(xi, n) - u.plane.w;
        let d_hat = u.params.w;
        let kappa = u.params.z;
        if d < d_hat {
            let d_safe = max(d, 1e-4);
            let gap = d_safe - d_hat;
            let ln_r = log(d_safe / d_hat);
            let db = -2.0 * gap * ln_r - (gap * gap) / d_safe;
            let d2b = max(-2.0 * ln_r - 4.0 * gap / d_safe + (gap * gap) / (d_safe * d_safe), 0.0);
            g += (kappa * db) * n;
            let kh = kappa * d2b;
            h00 += kh * n.x * n.x;
            h01 += kh * n.x * n.y;
            h02 += kh * n.x * n.z;
            h11 += kh * n.y * n.y;
            h12 += kh * n.y * n.z;
            h22 += kh * n.z * n.z;
        }
    }

    let dx = solve_spd_3x3(h00, h01, h02, h11, h12, h22, -g);
    var x_next = xi + dx;
    if u.counts.z != 0u {
        let n = u.plane.xyz;
        let d_next = dot(x_next, n) - u.plane.w;
        if d_next < 1e-4 {
            x_next += n * (1e-4 - d_next);
        }
    }
    pos_mass[vi] = vec4<f32>(x_next, mass);
}
