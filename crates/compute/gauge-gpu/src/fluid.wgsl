// 3D MAC staggered-grid Eulerian fluid compute kernels:
// - Divergence, Red-Black SOR, and Geometric Multigrid V-Cycle (`mg_init_rhs`, `mg_rbgs_smooth`,
//   `mg_residual`, `mg_restrict`, `mg_prolong_add`) for O(N^3) grid-independent Poisson solves.
// - Hodge-Helmholtz velocity gradient subtraction and semi-Lagrangian / MacCormack scalar advection.
// Pure gather/stencil kernels (zero atomics), 100% OpenCL-C portable.

struct FluidUniforms {
    // nx, ny, nz, flags (bit 0 = open_top, bit 1 = parity for Red-Black sweeps)
    dims: vec4<u32>,
    // inv_dx, dx_sq, omega, dt_inv_dx
    params: vec4<f32>,
    // extra.x = decay (or fine/coarse nx), extra.y = fine/coarse ny, extra.z = fine/coarse nz, extra.w = unused
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FluidUniforms;
@group(0) @binding(1) var<storage, read_write> vel_u: array<f32>;
@group(0) @binding(2) var<storage, read_write> vel_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> vel_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> div_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> press_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> aux_buf: array<f32>;

fn idx_cell(i: u32, j: u32, k: u32) -> u32 {
    return i + u.dims.x * (j + u.dims.y * k);
}

fn idx_cell_dims(i: u32, j: u32, k: u32, nx: u32, ny: u32) -> u32 {
    return i + nx * (j + ny * k);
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

// Compute Poisson stencil RHS `b = -dx * (du + dv + dw)` directly for Geometric Multigrid
// (solves `deg * p - sum_nbr p = b` with zero pressure initial guess).
@compute @workgroup_size(4, 4, 4)
fn mg_init_rhs(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    // Notice: `-div * dx^2 = -((du+dv+dw)/dx) * dx^2 = -(du+dv+dw) * dx`, where `dx = dx_sq * inv_dx`.
    div_buf[c] = -(du + dv + dw) * (u.params.y * u.params.x);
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

    if i > 0u { sum_p += press_buf[idx_cell(i - 1u, j, k)]; count += 1.0; }
    if i + 1u < nx { sum_p += press_buf[idx_cell(i + 1u, j, k)]; count += 1.0; }
    if j > 0u { sum_p += press_buf[idx_cell(i, j - 1u, k)]; count += 1.0; }
    if j + 1u < ny {
        sum_p += press_buf[idx_cell(i, j + 1u, k)];
        count += 1.0;
    } else if open_top {
        count += 1.0;
    }
    if k > 0u { sum_p += press_buf[idx_cell(i, j, k - 1u)]; count += 1.0; }
    if k + 1u < nz { sum_p += press_buf[idx_cell(i, j, k + 1u)]; count += 1.0; }
    if count > 0.0 {
        let c = idx_cell(i, j, k);
        let p_gs = (sum_p - div_buf[c] * u.params.y) / count;
        let old_p = press_buf[c];
        press_buf[c] = old_p + u.params.z * (p_gs - old_p);
    }
}

// Red-Black Gauss-Seidel smoother for `A p = b` (`deg * p - sum_nbr p = div_buf[c]`).
@compute @workgroup_size(4, 4, 4)
fn mg_rbgs_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    if i >= nx || j >= ny || k >= nz { return; }
    let parity = (u.dims.w >> 1u) & 1u;
    if ((i + j + k) & 1u) != parity { return; }
    let open_top = (u.dims.w & 1u) != 0u;
    var sum_p = 0.0;
    var count = 0.0;

    if i > 0u { sum_p += press_buf[idx_cell(i - 1u, j, k)]; count += 1.0; }
    if i + 1u < nx { sum_p += press_buf[idx_cell(i + 1u, j, k)]; count += 1.0; }
    if j > 0u { sum_p += press_buf[idx_cell(i, j - 1u, k)]; count += 1.0; }
    if j + 1u < ny {
        sum_p += press_buf[idx_cell(i, j + 1u, k)];
        count += 1.0;
    } else if open_top {
        count += 1.0;
    }
    if k > 0u { sum_p += press_buf[idx_cell(i, j, k - 1u)]; count += 1.0; }
    if k + 1u < nz { sum_p += press_buf[idx_cell(i, j, k + 1u)]; count += 1.0; }
    if count > 0.0 {
        let c = idx_cell(i, j, k);
        let p_gs = (sum_p + div_buf[c]) / count;
        let old_p = press_buf[c];
        press_buf[c] = old_p + u.params.z * (p_gs - old_p);
    }
}

// Residual `r = b - A p`, written into `vel_u` (binding 1) from `div_buf` (b) & `press_buf` (p).
@compute @workgroup_size(4, 4, 4)
fn mg_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    if i >= nx || j >= ny || k >= nz { return; }
    let open_top = (u.dims.w & 1u) != 0u;
    var sum_p = 0.0;
    var count = 0.0;

    if i > 0u { sum_p += press_buf[idx_cell(i - 1u, j, k)]; count += 1.0; }
    if i + 1u < nx { sum_p += press_buf[idx_cell(i + 1u, j, k)]; count += 1.0; }
    if j > 0u { sum_p += press_buf[idx_cell(i, j - 1u, k)]; count += 1.0; }
    if j + 1u < ny {
        sum_p += press_buf[idx_cell(i, j + 1u, k)];
        count += 1.0;
    } else if open_top {
        count += 1.0;
    }
    if k > 0u { sum_p += press_buf[idx_cell(i, j, k - 1u)]; count += 1.0; }
    if k + 1u < nz { sum_p += press_buf[idx_cell(i, j, k + 1u)]; count += 1.0; }

    let c = idx_cell(i, j, k);
    let ap = count * press_buf[c] - sum_p;
    vel_u[c] = div_buf[c] - ap;
}

// 2x2x2 restriction: reads fine residual from `vel_u` (dims in `u.extra.xyz`), writes coarse RHS
// `b_coarse = 4 * mean(r_fine)` into `div_buf` and zeroes `press_buf` (dims = coarse `u.dims.xyz`).
@compute @workgroup_size(4, 4, 4)
fn mg_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let cj = gid.y;
    let ck = gid.z;
    let cnx = u.dims.x;
    let cny = u.dims.y;
    let cnz = u.dims.z;
    if ci >= cnx || cj >= cny || ck >= cnz { return; }

    let fnx = u32(round(u.extra.x));
    let fny = u32(round(u.extra.y));
    let fnz = u32(round(u.extra.z));

    var acc = 0.0;
    var cnt = 0.0;
    for (var dz: u32 = 0u; dz < 2u; dz += 1u) {
        let fz = ck * 2u + dz;
        if fz >= fnz { continue; }
        for (var dy: u32 = 0u; dy < 2u; dy += 1u) {
            let fy = cj * 2u + dy;
            if fy >= fny { continue; }
            for (var dx: u32 = 0u; dx < 2u; dx += 1u) {
                let fx = ci * 2u + dx;
                if fx >= fnx { continue; }
                acc += vel_u[idx_cell_dims(fx, fy, fz, fnx, fny)];
                cnt += 1.0;
            }
        }
    }
    let cid = idx_cell(ci, cj, ck);
    div_buf[cid] = select(0.0, 4.0 * (acc / cnt), cnt > 0.0);
    press_buf[cid] = 0.0;
}

// Trilinear prolongation & coarse-grid correction: reads coarse `e_coarse` from `vel_u`
// (coarse dims in `u.extra.xyz`), adds interpolated correction onto fine `press_buf` (`u.dims.xyz`).
@compute @workgroup_size(4, 4, 4)
fn mg_prolong_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fi = gid.x;
    let fj = gid.y;
    let fk = gid.z;
    if fi >= u.dims.x || fj >= u.dims.y || fk >= u.dims.z { return; }

    let cnx = i32(round(u.extra.x));
    let cny = i32(round(u.extra.y));
    let cnz = i32(round(u.extra.z));

    let cx = clamp((f32(fi) + 0.5) * 0.5 - 0.5, 0.0, f32(cnx - 1));
    let cy = clamp((f32(fj) + 0.5) * 0.5 - 0.5, 0.0, f32(cny - 1));
    let cz = clamp((f32(fk) + 0.5) * 0.5 - 0.5, 0.0, f32(cnz - 1));
    let i0 = min(i32(floor(cx)), cnx - 1);
    let j0 = min(i32(floor(cy)), cny - 1);
    let k0 = min(i32(floor(cz)), cnz - 1);
    let i1 = min(i0 + 1, cnx - 1);
    let j1 = min(j0 + 1, cny - 1);
    let k1 = min(k0 + 1, cnz - 1);
    let tx = cx - f32(i0);
    let ty = cy - f32(j0);
    let tz = cz - f32(k0);

    let unx = u32(cnx);
    let uny = u32(cny);
    let c000 = vel_u[idx_cell_dims(u32(i0), u32(j0), u32(k0), unx, uny)];
    let c100 = vel_u[idx_cell_dims(u32(i1), u32(j0), u32(k0), unx, uny)];
    let c010 = vel_u[idx_cell_dims(u32(i0), u32(j1), u32(k0), unx, uny)];
    let c110 = vel_u[idx_cell_dims(u32(i1), u32(j1), u32(k0), unx, uny)];
    let c001 = vel_u[idx_cell_dims(u32(i0), u32(j0), u32(k1), unx, uny)];
    let c101 = vel_u[idx_cell_dims(u32(i1), u32(j0), u32(k1), unx, uny)];
    let c011 = vel_u[idx_cell_dims(u32(i0), u32(j1), u32(k1), unx, uny)];
    let c111 = vel_u[idx_cell_dims(u32(i1), u32(j1), u32(k1), unx, uny)];

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    let corr = c0 + (c1 - c0) * tz;

    let fid = idx_cell(fi, fj, fk);
    press_buf[fid] += corr;
}

@compute @workgroup_size(4, 4, 4)
fn subtract_gradient_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i > u.dims.x || j >= u.dims.y || k >= u.dims.z { return; }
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
    if i >= u.dims.x || j > u.dims.y || k >= u.dims.z { return; }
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
    if i >= u.dims.x || j >= u.dims.y || k > u.dims.z { return; }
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

@compute @workgroup_size(4, 4, 4)
fn advect_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i >= u.dims.x || j >= u.dims.y || k >= u.dims.z { return; }
    let vx = 0.5 * (vel_u[idx_u(i, j, k)] + vel_u[idx_u(i + 1u, j, k)]);
    let vy = 0.5 * (vel_v[idx_v(i, j, k)] + vel_v[idx_v(i, j + 1u, k)]);
    let vz = 0.5 * (vel_w[idx_w(i, j, k)] + vel_w[idx_w(i, j, k + 1u)]);
    let back_x = f32(i) - vx * u.params.w;
    let back_y = f32(j) - vy * u.params.w;
    let back_z = f32(k) - vz * u.params.w;
    press_buf[idx_cell(i, j, k)] = sample_scalar_trilin(back_x, back_y, back_z) * u.extra.x;
}

@compute @workgroup_size(4, 4, 4)
fn advect_scalar_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i >= u.dims.x || j >= u.dims.y || k >= u.dims.z { return; }
    let vx = 0.5 * (vel_u[idx_u(i, j, k)] + vel_u[idx_u(i + 1u, j, k)]);
    let vy = 0.5 * (vel_v[idx_v(i, j, k)] + vel_v[idx_v(i, j + 1u, k)]);
    let vz = 0.5 * (vel_w[idx_w(i, j, k)] + vel_w[idx_w(i, j, k + 1u)]);
    let fwd_x = f32(i) + vx * u.params.w;
    let fwd_y = f32(j) + vy * u.params.w;
    let fwd_z = f32(k) + vz * u.params.w;
    press_buf[idx_cell(i, j, k)] = sample_scalar_trilin(fwd_x, fwd_y, fwd_z);
}

// Second-order MacCormack scalar correction clamped to the 8-corner local min/max of `div_buf`
// (`phi_n`) at the backtraced departure cell, updating `press_buf` (`phi_hat`) in place.
@compute @workgroup_size(4, 4, 4)
fn advect_scalar_maccormack_clamp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if i >= u.dims.x || j >= u.dims.y || k >= u.dims.z { return; }
    let vx = 0.5 * (vel_u[idx_u(i, j, k)] + vel_u[idx_u(i + 1u, j, k)]);
    let vy = 0.5 * (vel_v[idx_v(i, j, k)] + vel_v[idx_v(i, j + 1u, k)]);
    let vz = 0.5 * (vel_w[idx_w(i, j, k)] + vel_w[idx_w(i, j, k + 1u)]);
    let nx = i32(u.dims.x);
    let ny = i32(u.dims.y);
    let nz = i32(u.dims.z);
    let back_x = clamp(f32(i) - vx * u.params.w, 0.0, f32(nx - 1));
    let back_y = clamp(f32(j) - vy * u.params.w, 0.0, f32(ny - 1));
    let back_z = clamp(f32(k) - vz * u.params.w, 0.0, f32(nz - 1));
    let ix = min(i32(floor(back_x)), nx - 1);
    let iy = min(i32(floor(back_y)), ny - 1);
    let iz = min(i32(floor(back_z)), nz - 1);
    let ix1 = min(ix + 1, nx - 1);
    let iy1 = min(iy + 1, ny - 1);
    let iz1 = min(iz + 1, nz - 1);

    let c000 = div_buf[idx_cell(u32(ix), u32(iy), u32(iz))];
    let c100 = div_buf[idx_cell(u32(ix1), u32(iy), u32(iz))];
    let c010 = div_buf[idx_cell(u32(ix), u32(iy1), u32(iz))];
    let c110 = div_buf[idx_cell(u32(ix1), u32(iy1), u32(iz))];
    let c001 = div_buf[idx_cell(u32(ix), u32(iy), u32(iz1))];
    let c101 = div_buf[idx_cell(u32(ix1), u32(iy), u32(iz1))];
    let c011 = div_buf[idx_cell(u32(ix), u32(iy1), u32(iz1))];
    let c111 = div_buf[idx_cell(u32(ix1), u32(iy1), u32(iz1))];

    let lo = min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111)));
    let hi = max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111)));

    let c = idx_cell(i, j, k);
    let phi_n = div_buf[c];
    let phi_hat = press_buf[c];
    let phi_back = aux_buf[c];
    let corr = phi_hat + 0.5 * (phi_n - phi_back);
    press_buf[c] = clamp(corr, lo, hi) * u.extra.x;
}
