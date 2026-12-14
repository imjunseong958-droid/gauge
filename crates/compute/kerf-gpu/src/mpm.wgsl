// Batched multi-environment 3D MLS-MPM / APIC continuum compute kernels (Clear -> P2G -> Grid
// Update -> G2P). Uses commutative two's-complement fixed-point `atomic<u32>` accumulation so
// scatter is deterministic across GPU thread schedules and 100% OpenCL-C portable.

struct MpmUniforms {
    // nx, ny, nz, batch_size
    dims: vec4<u32>,
    // particles_per_env, total_particles, pad, material_kind (0 = liquid, 1 = neo_hookean)
    counts: vec4<u32>,
    // origin.x, origin.y, origin.z, dx
    origin_dx: vec4<f32>,
    // gx, gy, gz, dt
    gravity_dt: vec4<f32>,
    // bulk_or_mu, gamma_or_lambda, damping, friction
    mat_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MpmUniforms;
@group(0) @binding(1) var<storage, read_write> p_pos_mass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> p_vel_vol: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> p_c_mat: array<f32>;
@group(0) @binding(4) var<storage, read_write> p_f_mat: array<f32>;
@group(0) @binding(5) var<storage, read_write> grid_fixed: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> grid_vel: array<vec4<f32>>;

const FIXED_SCALE: f32 = 65536.0;
const INV_FIXED_SCALE: f32 = 1.5258789e-5;

fn encode_fixed(v: f32) -> u32 {
    let clamped = clamp(v * FIXED_SCALE, -2.0e9, 2.0e9);
    return bitcast<u32>(i32(round(clamped)));
}

fn decode_fixed(bits: u32) -> f32 {
    return f32(bitcast<i32>(bits)) * INV_FIXED_SCALE;
}

fn bspline_w0(f: f32) -> f32 {
    let a = 1.5 - f;
    return 0.5 * a * a;
}

fn bspline_w1(f: f32) -> f32 {
    let a = f - 1.0;
    return 0.75 - a * a;
}

fn bspline_w2(f: f32) -> f32 {
    let a = f - 0.5;
    return 0.5 * a * a;
}

fn bspline_w(k: u32, f: f32) -> f32 {
    if k == 0u {
        return bspline_w0(f);
    }
    if k == 1u {
        return bspline_w1(f);
    }
    return bspline_w2(f);
}

@compute @workgroup_size(64)
fn mpm_clear_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    let total_cells = u.dims.x * u.dims.y * u.dims.z * u.dims.w;
    if cell >= total_cells {
        return;
    }
    let base = cell * 4u;
    atomicStore(&grid_fixed[base], 0u);
    atomicStore(&grid_fixed[base + 1u], 0u);
    atomicStore(&grid_fixed[base + 2u], 0u);
    atomicStore(&grid_fixed[base + 3u], 0u);
}

@compute @workgroup_size(64)
fn mpm_p2g(@builtin(global_invocation_id) id: vec3<u32>) {
    let pi = id.x;
    if pi >= u.counts.y {
        return;
    }
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let cells_per_env = nx * ny * nz;
    let env_id = pi / max(u.counts.x, 1u);
    let env_cell_base = env_id * cells_per_env;

    let pm = p_pos_mass[pi];
    let vv = p_vel_vol[pi];
    let mass = pm.w;
    let vol0 = vv.w;
    let dx = u.origin_dx.w;
    let inv_dx = 1.0 / dx;
    let dt = u.gravity_dt.w;
    let c_base = pi * 9u;

    // Load APIC C matrix (row-major 3x3).
    let c00 = p_c_mat[c_base];
    let c01 = p_c_mat[c_base + 1u];
    let c02 = p_c_mat[c_base + 2u];
    let c10 = p_c_mat[c_base + 3u];
    let c11 = p_c_mat[c_base + 4u];
    let c12 = p_c_mat[c_base + 5u];
    let c20 = p_c_mat[c_base + 6u];
    let c21 = p_c_mat[c_base + 7u];
    let c22 = p_c_mat[c_base + 8u];

    // Constitutive stress matrix S = -(4 * dt * inv_dx^2 * vol0) * (P F^T)
    let scale = -4.0 * dt * inv_dx * inv_dx * vol0;
    var s00 = 0.0;
    var s01 = 0.0;
    var s02 = 0.0;
    var s10 = 0.0;
    var s11 = 0.0;
    var s12 = 0.0;
    var s20 = 0.0;
    var s21 = 0.0;
    var s22 = 0.0;

    if u.counts.w == 0u {
        // Weakly compressible Tait-EOS Liquid: J stored in p_f_mat[c_base].
        let j_val = clamp(p_f_mat[c_base], 0.25, 4.0);
        let bulk = u.mat_params.x;
        let gamma = u.mat_params.y;
        let pressure = max(bulk * (pow(1.0 / j_val, gamma) - 1.0), 0.0);
        let p_diag = scale * (-pressure * j_val);
        s00 = p_diag;
        s11 = p_diag;
        s22 = p_diag;
    } else {
        // Compressible Neo-Hookean hyperelastic solid: P F^T = mu*(F F^T - I) + lambda*ln(J)*I.
        let f00 = p_f_mat[c_base];
        let f01 = p_f_mat[c_base + 1u];
        let f02 = p_f_mat[c_base + 2u];
        let f10 = p_f_mat[c_base + 3u];
        let f11 = p_f_mat[c_base + 4u];
        let f12 = p_f_mat[c_base + 5u];
        let f20 = p_f_mat[c_base + 6u];
        let f21 = p_f_mat[c_base + 7u];
        let f22 = p_f_mat[c_base + 8u];
        let det = f00 * (f11 * f22 - f12 * f21)
            - f01 * (f10 * f22 - f12 * f20)
            + f02 * (f10 * f21 - f11 * f20);
        let j_safe = max(det, 0.2);
        let mu = u.mat_params.x;
        let lam = u.mat_params.y;
        let lam_ln = lam * log(j_safe);
        let fft00 = f00 * f00 + f01 * f01 + f02 * f02;
        let fft01 = f00 * f10 + f01 * f11 + f02 * f12;
        let fft02 = f00 * f20 + f01 * f21 + f02 * f22;
        let fft11 = f10 * f10 + f11 * f11 + f12 * f12;
        let fft12 = f10 * f20 + f11 * f21 + f12 * f22;
        let fft22 = f20 * f20 + f21 * f21 + f22 * f22;
        s00 = scale * (mu * (fft00 - 1.0) + lam_ln);
        s01 = scale * (mu * fft01);
        s02 = scale * (mu * fft02);
        s10 = s01;
        s11 = scale * (mu * (fft11 - 1.0) + lam_ln);
        s12 = scale * (mu * fft12);
        s20 = s02;
        s21 = s12;
        s22 = scale * (mu * (fft22 - 1.0) + lam_ln);
    }

    // Combined affine scatter matrix Q = S + mass * C.
    let q00 = s00 + mass * c00;
    let q01 = s01 + mass * c01;
    let q02 = s02 + mass * c02;
    let q10 = s10 + mass * c10;
    let q11 = s11 + mass * c11;
    let q12 = s12 + mass * c12;
    let q20 = s20 + mass * c20;
    let q21 = s21 + mass * c21;
    let q22 = s22 + mass * c22;

    let gx = (pm.x - u.origin_dx.x) * inv_dx;
    let gy = (pm.y - u.origin_dx.y) * inv_dx;
    let gz = (pm.z - u.origin_dx.z) * inv_dx;
    let bx = i32(floor(gx - 0.5));
    let by = i32(floor(gy - 0.5));
    let bz = i32(floor(gz - 0.5));
    let fx = gx - f32(bx);
    let fy = gy - f32(by);
    let fz = gz - f32(bz);

    let mvx = mass * vv.x;
    let mvy = mass * vv.y;
    let mvz = mass * vv.z;
    let stride_z = nx * ny;

    for (var dz: u32 = 0u; dz < 3u; dz += 1u) {
        let iz = bz + i32(dz);
        if iz < 0 || iz >= i32(nz) {
            continue;
        }
        let wz = bspline_w(dz, fz);
        let dpos_z = (f32(dz) - fz) * dx;
        let base_z = env_cell_base + u32(iz) * stride_z;
        for (var dy: u32 = 0u; dy < 3u; dy += 1u) {
            let iy = by + i32(dy);
            if iy < 0 || iy >= i32(ny) {
                continue;
            }
            let w_yz = bspline_w(dy, fy) * wz;
            let dpos_y = (f32(dy) - fy) * dx;
            let base_yz = base_z + u32(iy) * nx;
            for (var dx_i: u32 = 0u; dx_i < 3u; dx_i += 1u) {
                let ix = bx + i32(dx_i);
                if ix < 0 || ix >= i32(nx) {
                    continue;
                }
                let w = bspline_w(dx_i, fx) * w_yz;
                if w <= 0.0 {
                    continue;
                }
                let dpos_x = (f32(dx_i) - fx) * dx;
                let cell = base_yz + u32(ix);
                let gbase = cell * 4u;
                let dm = w * mass;
                let dpx = w * (mvx + q00 * dpos_x + q01 * dpos_y + q02 * dpos_z);
                let dpy = w * (mvy + q10 * dpos_x + q11 * dpos_y + q12 * dpos_z);
                let dpz = w * (mvz + q20 * dpos_x + q21 * dpos_y + q22 * dpos_z);
                atomicAdd(&grid_fixed[gbase], encode_fixed(dm));
                atomicAdd(&grid_fixed[gbase + 1u], encode_fixed(dpx));
                atomicAdd(&grid_fixed[gbase + 2u], encode_fixed(dpy));
                atomicAdd(&grid_fixed[gbase + 3u], encode_fixed(dpz));
            }
        }
    }
}

@compute @workgroup_size(64)
fn mpm_grid_update(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let cells_per_env = nx * ny * nz;
    let total_cells = cells_per_env * u.dims.w;
    if cell >= total_cells {
        return;
    }
    let gbase = cell * 4u;
    let m = decode_fixed(atomicLoad(&grid_fixed[gbase]));
    if m <= 1e-6 {
        grid_vel[cell] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }
    let inv_m = 1.0 / m;
    let dt = u.gravity_dt.w;
    let damp = exp(-max(u.mat_params.z, 0.0) * dt);
    var vx = (decode_fixed(atomicLoad(&grid_fixed[gbase + 1u])) * inv_m + u.gravity_dt.x * dt) * damp;
    var vy = (decode_fixed(atomicLoad(&grid_fixed[gbase + 2u])) * inv_m + u.gravity_dt.y * dt) * damp;
    var vz = (decode_fixed(atomicLoad(&grid_fixed[gbase + 3u])) * inv_m + u.gravity_dt.z * dt) * damp;

    let local_cell = cell % cells_per_env;
    let stride_z = nx * ny;
    let iz = local_cell / stride_z;
    let rem = local_cell - iz * stride_z;
    let iy = rem / nx;
    let ix = rem - iy * nx;
    let pad = u.counts.z;
    let hi_x = nx - 1u - pad;
    let hi_y = ny - 1u - pad;
    let hi_z = nz - 1u - pad;
    let fric = clamp(u.mat_params.w, 0.0, 1.0);

    if (ix <= pad && vx < 0.0) || (ix >= hi_x && vx > 0.0) {
        vx = 0.0;
        vy *= 1.0 - fric;
        vz *= 1.0 - fric;
    }
    if (iy <= pad && vy < 0.0) || (iy >= hi_y && vy > 0.0) {
        vy = 0.0;
        vx *= 1.0 - fric;
        vz *= 1.0 - fric;
    }
    if (iz <= pad && vz < 0.0) || (iz >= hi_z && vz > 0.0) {
        vz = 0.0;
        vx *= 1.0 - fric;
        vy *= 1.0 - fric;
    }
    grid_vel[cell] = vec4<f32>(vx, vy, vz, m);
}

@compute @workgroup_size(64)
fn mpm_g2p(@builtin(global_invocation_id) id: vec3<u32>) {
    let pi = id.x;
    if pi >= u.counts.y {
        return;
    }
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let cells_per_env = nx * ny * nz;
    let env_id = pi / max(u.counts.x, 1u);
    let env_cell_base = env_id * cells_per_env;
    let stride_z = nx * ny;

    let pm = p_pos_mass[pi];
    let vv = p_vel_vol[pi];
    let dx = u.origin_dx.w;
    let inv_dx = 1.0 / dx;
    let dt = u.gravity_dt.w;

    let gx = (pm.x - u.origin_dx.x) * inv_dx;
    let gy = (pm.y - u.origin_dx.y) * inv_dx;
    let gz = (pm.z - u.origin_dx.z) * inv_dx;
    let bx = i32(floor(gx - 0.5));
    let by = i32(floor(gy - 0.5));
    let bz = i32(floor(gz - 0.5));
    let fx = gx - f32(bx);
    let fy = gy - f32(by);
    let fz = gz - f32(bz);

    var vx_new = 0.0;
    var vy_new = 0.0;
    var vz_new = 0.0;
    var c00 = 0.0;
    var c01 = 0.0;
    var c02 = 0.0;
    var c10 = 0.0;
    var c11 = 0.0;
    var c12 = 0.0;
    var c20 = 0.0;
    var c21 = 0.0;
    var c22 = 0.0;
    let apic_k = 4.0 * inv_dx * inv_dx;

    for (var dz: u32 = 0u; dz < 3u; dz += 1u) {
        let iz = bz + i32(dz);
        if iz < 0 || iz >= i32(nz) {
            continue;
        }
        let wz = bspline_w(dz, fz);
        let dpos_z = (f32(dz) - fz) * dx;
        let base_z = env_cell_base + u32(iz) * stride_z;
        for (var dy: u32 = 0u; dy < 3u; dy += 1u) {
            let iy = by + i32(dy);
            if iy < 0 || iy >= i32(ny) {
                continue;
            }
            let w_yz = bspline_w(dy, fy) * wz;
            let dpos_y = (f32(dy) - fy) * dx;
            let base_yz = base_z + u32(iy) * nx;
            for (var dx_i: u32 = 0u; dx_i < 3u; dx_i += 1u) {
                let ix = bx + i32(dx_i);
                if ix < 0 || ix >= i32(nx) {
                    continue;
                }
                let w = bspline_w(dx_i, fx) * w_yz;
                if w <= 0.0 {
                    continue;
                }
                let dpos_x = (f32(dx_i) - fx) * dx;
                let gv = grid_vel[base_yz + u32(ix)];
                vx_new += w * gv.x;
                vy_new += w * gv.y;
                vz_new += w * gv.z;
                let wk = w * apic_k;
                c00 += wk * gv.x * dpos_x;
                c01 += wk * gv.x * dpos_y;
                c02 += wk * gv.x * dpos_z;
                c10 += wk * gv.y * dpos_x;
                c11 += wk * gv.y * dpos_y;
                c12 += wk * gv.y * dpos_z;
                c20 += wk * gv.z * dpos_x;
                c21 += wk * gv.z * dpos_y;
                c22 += wk * gv.z * dpos_z;
            }
        }
    }

    let pad = f32(u.counts.z);
    let min_x = u.origin_dx.x + (pad + 0.5) * dx;
    let min_y = u.origin_dx.y + (pad + 0.5) * dx;
    let min_z = u.origin_dx.z + (pad + 0.5) * dx;
    let max_x = u.origin_dx.x + (f32(nx - 1u) - pad - 0.5) * dx;
    let max_y = u.origin_dx.y + (f32(ny - 1u) - pad - 0.5) * dx;
    let max_z = u.origin_dx.z + (f32(nz - 1u) - pad - 0.5) * dx;

    let px_new = clamp(pm.x + dt * vx_new, min_x, max_x);
    let py_new = clamp(pm.y + dt * vy_new, min_y, max_y);
    let pz_new = clamp(pm.z + dt * vz_new, min_z, max_z);

    p_pos_mass[pi] = vec4<f32>(px_new, py_new, pz_new, pm.w);
    p_vel_vol[pi] = vec4<f32>(vx_new, vy_new, vz_new, vv.w);

    let c_base = pi * 9u;
    p_c_mat[c_base] = c00;
    p_c_mat[c_base + 1u] = c01;
    p_c_mat[c_base + 2u] = c02;
    p_c_mat[c_base + 3u] = c10;
    p_c_mat[c_base + 4u] = c11;
    p_c_mat[c_base + 5u] = c12;
    p_c_mat[c_base + 6u] = c20;
    p_c_mat[c_base + 7u] = c21;
    p_c_mat[c_base + 8u] = c22;

    if u.counts.w == 0u {
        let j_old = p_f_mat[c_base];
        let j_new = clamp(j_old * (1.0 + dt * (c00 + c11 + c22)), 0.25, 4.0);
        p_f_mat[c_base] = j_new;
    } else {
        let a00 = 1.0 + dt * c00;
        let a01 = dt * c01;
        let a02 = dt * c02;
        let a10 = dt * c10;
        let a11 = 1.0 + dt * c11;
        let a12 = dt * c12;
        let a20 = dt * c20;
        let a21 = dt * c21;
        let a22 = 1.0 + dt * c22;
        let f00 = p_f_mat[c_base];
        let f01 = p_f_mat[c_base + 1u];
        let f02 = p_f_mat[c_base + 2u];
        let f10 = p_f_mat[c_base + 3u];
        let f11 = p_f_mat[c_base + 4u];
        let f12 = p_f_mat[c_base + 5u];
        let f20 = p_f_mat[c_base + 6u];
        let f21 = p_f_mat[c_base + 7u];
        let f22 = p_f_mat[c_base + 8u];
        p_f_mat[c_base] = a00 * f00 + a01 * f10 + a02 * f20;
        p_f_mat[c_base + 1u] = a00 * f01 + a01 * f11 + a02 * f21;
        p_f_mat[c_base + 2u] = a00 * f02 + a01 * f12 + a02 * f22;
        p_f_mat[c_base + 3u] = a10 * f00 + a11 * f10 + a12 * f20;
        p_f_mat[c_base + 4u] = a10 * f01 + a11 * f11 + a12 * f21;
        p_f_mat[c_base + 5u] = a10 * f02 + a11 * f12 + a12 * f22;
        p_f_mat[c_base + 6u] = a20 * f00 + a21 * f10 + a22 * f20;
        p_f_mat[c_base + 7u] = a20 * f01 + a21 * f11 + a22 * f21;
        p_f_mat[c_base + 8u] = a20 * f02 + a21 * f12 + a22 * f22;
    }
}
