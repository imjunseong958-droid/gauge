// 3D MAC staggered-grid Eulerian fluid compute kernels (divergence, Red-Black SOR Poisson pressure
// projection, Hodge-Helmholtz gradient subtraction, and semi-Lagrangian scalar advection).
// Pure gather/stencil kernels (zero atomics), 100% OpenCL-C portable.

struct FluidUniforms {
    // nx, ny, nz, flags (bit 0 = open_top, bit 1 = parity for Red-Black SOR)
    dims: vec4<u32>,
    // inv_dx, dx_sq, omega, dt_inv_dx
    params: vec4<f32>,
    // decay (exp(-dissipation * dt)), unused, unused, unused
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FluidUniforms;
@group(0) @binding(1) var<storage, read_write> vel_u: array<f32>;
@group(0) @binding(2) var<storage, read_write> vel_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> vel_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> div_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> press_buf: array<f32>;

fn idx_cell(i: u32, j: u32, k: u32) -> u32 {
    return i + u.dims.x * (j + u.dims.y * k);
}

fn idx_u(i: u32, j: u32, k: u32) -> u32 {
    return i + (u.dims.x + 1u) * (j + u.dims.y * k);
}

fn idx_v(i: u32, j: u32, k: u32) -> u32 {
    return i + u.dims.x * (j + (u.dims.y + 1u) * k);
}

fn idx_w(i: u32, j: u32, k: u32) -> u32 {
    return i + u.dims.x * (j + u.dims.y * k);
}

@compute @workgroup_size(4, 4, 4)
fn compute_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i >= u.dims.x || j >= u.dims.y || k >= u.dims.z {
        return;
    }
    let du = vel_u[idx_u(i + 1u, j, k)] - vel_u[idx_u(i, j, k)];
    let dv = vel_v[idx_v(i, j + 1u, k)] - vel_v[idx_v(i, j, k)];
    let dw = vel_w[idx_w(i, j, k + 1u)] - vel_w[idx_w(i, j, k)];
    let c = idx_cell(i, j, k);
    div_buf[c] = (du + dv + dw) * u.params.x;
    press_buf[c] = 0.0;
}

@compute @workgroup_size(4, 4, 4)
fn sor_pressure_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    if i >= nx || j >= ny || k >= nz {
        return;
    }
    let parity = (u.dims.w >> 1u) & 1u;
    if ((i + j + k) & 1u) != parity {
        return;
    }
    let open_top = (u.dims.w & 1u) != 0u;
    var sum_p = 0.0;
    var count = 0.0;

    if i > 0u {
        sum_p += press_buf[idx_cell(i - 1u, j, k)];
        count += 1.0;
    }
    if i + 1u < nx {
        sum_p += press_buf[idx_cell(i + 1u, j, k)];
        count += 1.0;
    }
    if j > 0u {
        sum_p += press_buf[idx_cell(i, j - 1u, k)];
        count += 1.0;
    }
    if j + 1u < ny {
        sum_p += press_buf[idx_cell(i, j + 1u, k)];
        count += 1.0;
    } else if open_top {
        // Dirichlet p = 0 at open top boundary.
        count += 1.0;
    }
    if k > 0u {
        sum_p += press_buf[idx_cell(i, j, k - 1u)];
        count += 1.0;
    }
    if k + 1u < nz {
        sum_p += press_buf[idx_cell(i, j, k + 1u)];
        count += 1.0;
    }
    if count > 0.0 {
        let c = idx_cell(i, j, k);
        let p_gs = (sum_p - div_buf[c] * u.params.y) / count;
        let old_p = press_buf[c];
        press_buf[c] = old_p + u.params.z * (p_gs - old_p);
    }
}

@compute @workgroup_size(4, 4, 4)
fn subtract_gradient_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i > u.dims.x || j >= u.dims.y || k >= u.dims.z {
        return;
    }
    let uidx = idx_u(i, j, k);
    if i == 0u || i == u.dims.x {
        vel_u[uidx] = 0.0;
        return;
    }
    let dp = press_buf[idx_cell(i, j, k)] - press_buf[idx_cell(i - 1u, j, k)];
    vel_u[uidx] -= dp * u.params.x;
}

@compute @workgroup_size(4, 4, 4)
fn subtract_gradient_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i >= u.dims.x || j > u.dims.y || k >= u.dims.z {
        return;
    }
    let vidx = idx_v(i, j, k);
    if j == 0u {
        vel_v[vidx] = 0.0;
        return;
    }
    let open_top = (u.dims.w & 1u) != 0u;
    if j == u.dims.y {
        if open_top {
            vel_v[vidx] += press_buf[idx_cell(i, u.dims.y - 1u, k)] * u.params.x;
        } else {
            vel_v[vidx] = 0.0;
        }
        return;
    }
    let dp = press_buf[idx_cell(i, j, k)] - press_buf[idx_cell(i, j - 1u, k)];
    vel_v[vidx] -= dp * u.params.x;
}

@compute @workgroup_size(4, 4, 4)
fn subtract_gradient_w(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i >= u.dims.x || j >= u.dims.y || k > u.dims.z {
        return;
    }
    let widx = idx_w(i, j, k);
    if k == 0u || k == u.dims.z {
        vel_w[widx] = 0.0;
        return;
    }
    let dp = press_buf[idx_cell(i, j, k)] - press_buf[idx_cell(i, j, k - 1u)];
    vel_w[widx] -= dp * u.params.x;
}

fn sample_scalar_trilin(gx: f32, gy: f32, gz: f32) -> f32 {
    let nx = i32(u.dims.x);
    let ny = i32(u.dims.y);
    let nz = i32(u.dims.z);
    let cx = clamp(gx, 0.0, f32(nx - 1));
    let cy = clamp(gy, 0.0, f32(ny - 1));
    let cz = clamp(gz, 0.0, f32(nz - 1));
    let ix = min(i32(floor(cx)), nx - 1);
    let iy = min(i32(floor(cy)), ny - 1);
    let iz = min(i32(floor(cz)), nz - 1);
    let ix1 = min(ix + 1, nx - 1);
    let iy1 = min(iy + 1, ny - 1);
    let iz1 = min(iz + 1, nz - 1);
    let fx = cx - f32(ix);
    let fy = cy - f32(iy);
    let fz = cz - f32(iz);

    let c000 = div_buf[idx_cell(u32(ix), u32(iy), u32(iz))];
    let c100 = div_buf[idx_cell(u32(ix1), u32(iy), u32(iz))];
    let c010 = div_buf[idx_cell(u32(ix), u32(iy1), u32(iz))];
    let c110 = div_buf[idx_cell(u32(ix1), u32(iy1), u32(iz))];
    let c001 = div_buf[idx_cell(u32(ix), u32(iy), u32(iz1))];
    let c101 = div_buf[idx_cell(u32(ix1), u32(iy), u32(iz1))];
    let c011 = div_buf[idx_cell(u32(ix), u32(iy1), u32(iz1))];
    let c111 = div_buf[idx_cell(u32(ix1), u32(iy1), u32(iz1))];

    let c00 = c000 + (c100 - c000) * fx;
    let c10 = c010 + (c110 - c010) * fx;
    let c01 = c001 + (c101 - c001) * fx;
    let c11 = c011 + (c111 - c011) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    return c0 + (c1 - c0) * fz;
}

// Semi-Lagrangian scalar advection: reads source field from `div_buf`, writes advected field to `press_buf`.
@compute @workgroup_size(4, 4, 4)
fn advect_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i >= u.dims.x || j >= u.dims.y || k >= u.dims.z {
        return;
    }
    let vx = 0.5 * (vel_u[idx_u(i, j, k)] + vel_u[idx_u(i + 1u, j, k)]);
    let vy = 0.5 * (vel_v[idx_v(i, j, k)] + vel_v[idx_v(i, j + 1u, k)]);
    let vz = 0.5 * (vel_w[idx_w(i, j, k)] + vel_w[idx_w(i, j, k + 1u)]);
    let back_x = f32(i) - vx * u.params.w;
    let back_y = f32(j) - vy * u.params.w;
    let back_z = f32(k) - vz * u.params.w;
    press_buf[idx_cell(i, j, k)] = sample_scalar_trilin(back_x, back_y, back_z) * u.extra.x;
}
