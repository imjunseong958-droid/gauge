// Batched multi-environment 3D MLS-MPM / APIC continuum compute kernels:
// - Fused G2P2G (`mpm_g2p2g`, Wang et al., SIGGRAPH 2020) keeping updated velocity, APIC `C`,
//   and Kirchhoff stress in registers between substeps (zero intermediate particle write/read).
// - Unified constitutive models: Liquid (Tait EOS), Neo-Hookean, and Fixed-Corotated Snow with
//   exact 3x3 Givens-Jacobi SVD singular-value yield clamping & exponential hardening.
// - Analytic GPU dynamic solid SDF boundary coupling (`GpuSolidSdf`: Sphere / Box / Capsule)
//   inside `mpm_grid_update` with Coulomb friction.
// - Commutative two's-complement fixed-point `atomic<u32>` P2G scatter (deterministic, OpenCL-C portable).

struct MpmUniforms {
    // nx, ny, nz, batch_size
    dims: vec4<u32>,
    // particles_per_env, total_particles, pad, material_kind (0=liquid, 1=neo_hookean, 2=snow, 3=sand, 4=metal)
    counts: vec4<u32>,
    // origin.x, origin.y, origin.z, dx
    origin_dx: vec4<f32>,
    // gx, gy, gz, dt
    gravity_dt: vec4<f32>,
    // bulk_or_mu, gamma_or_lambda, damping, friction
    mat_params: vec4<f32>,
    // snow: [smin, smax, hardening, visc]; sand: [alpha, cohesion, 0, 0]; metal: [yield_stress, hardening, 0, 0]
    snow_params: vec4<f32>,
    // solid_count, unused, unused, unused
    extra: vec4<u32>,
};

struct GpuSolidSdf {
    // xyz = world position, w = kind (0 = sphere, 1 = box, 2 = capsule, 3 = cup)
    pos_kind: vec4<f32>,
    // xyzw = unit quaternion rotating local -> world
    rot_quat: vec4<f32>,
    // xyz = extents (sphere: [r,0,0], box: [hx,hy,hz], capsule: [r,length,0], cup: [r_out,r_in,height]), w = friction
    extents_fric: vec4<f32>,
    // xyz = surface linear velocity, w = margin
    vel_margin: vec4<f32>,
    // x = env_id (0xFFFFFFFFu = all envs), y = f32 bits of cup bottom_thickness, zw = reserved
    env_meta: vec4<u32>,
};

// 7 storage buffers total (<= 8 WebGPU/OpenCL limit, offset == 0).
@group(0) @binding(0) var<uniform> u: MpmUniforms;
@group(0) @binding(1) var<storage, read_write> p_pos_mass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> p_vel_vol: array<vec4<f32>>;
// Packed per-particle state (stride 19 f32): [0..9) = APIC C, [9..18) = F, [18] = Jp.
@group(0) @binding(3) var<storage, read_write> p_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> grid_fixed: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> grid_vel: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> solids: array<GpuSolidSdf>;
// Per-solid two-way reaction impulses (stride 8 atomic<u32>): [jx, jy, jz, tx, ty, tz, added_mass, count].
@group(0) @binding(7) var<storage, read_write> solid_impulses: array<atomic<u32>>;

const FIXED_SCALE: f32 = 65536.0;
const INV_FIXED_SCALE: f32 = 1.5258789e-5;
const P_STATE_STRIDE: u32 = 19u;

struct Mat3 {
    m00: f32, m01: f32, m02: f32,
    m10: f32, m11: f32, m12: f32,
    m20: f32, m21: f32, m22: f32,
};

struct Svd3 {
    u: Mat3,
    s: vec3<f32>,
    v: Mat3,
};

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

fn m3_mul(a: Mat3, b: Mat3) -> Mat3 {
    return Mat3(
        a.m00 * b.m00 + a.m01 * b.m10 + a.m02 * b.m20,
        a.m00 * b.m01 + a.m01 * b.m11 + a.m02 * b.m21,
        a.m00 * b.m02 + a.m01 * b.m12 + a.m02 * b.m22,
        a.m10 * b.m00 + a.m11 * b.m10 + a.m12 * b.m20,
        a.m10 * b.m01 + a.m11 * b.m11 + a.m12 * b.m21,
        a.m10 * b.m02 + a.m11 * b.m12 + a.m12 * b.m22,
        a.m20 * b.m00 + a.m21 * b.m10 + a.m22 * b.m20,
        a.m20 * b.m01 + a.m21 * b.m11 + a.m22 * b.m21,
        a.m20 * b.m02 + a.m21 * b.m12 + a.m22 * b.m22,
    );
}

fn m3_mul_t(a: Mat3, b: Mat3) -> Mat3 {
    // a * b^T
    return Mat3(
        a.m00 * b.m00 + a.m01 * b.m01 + a.m02 * b.m02,
        a.m00 * b.m10 + a.m01 * b.m11 + a.m02 * b.m12,
        a.m00 * b.m20 + a.m01 * b.m21 + a.m02 * b.m22,
        a.m10 * b.m00 + a.m11 * b.m01 + a.m12 * b.m02,
        a.m10 * b.m10 + a.m11 * b.m11 + a.m12 * b.m12,
        a.m10 * b.m20 + a.m11 * b.m21 + a.m12 * b.m22,
        a.m20 * b.m00 + a.m21 * b.m01 + a.m22 * b.m02,
        a.m20 * b.m10 + a.m21 * b.m11 + a.m22 * b.m12,
        a.m20 * b.m20 + a.m21 * b.m21 + a.m22 * b.m22,
    );
}

fn m3_det(a: Mat3) -> f32 {
    return a.m00 * (a.m11 * a.m22 - a.m12 * a.m21)
        - a.m01 * (a.m10 * a.m22 - a.m12 * a.m20)
        + a.m02 * (a.m10 * a.m21 - a.m11 * a.m20);
}

// 3x3 SVD via 5-sweep cyclic Jacobi eigendecomposition of S = F^T F.
fn svd3_jacobi(f: Mat3) -> Svd3 {
    var s00 = f.m00 * f.m00 + f.m10 * f.m10 + f.m20 * f.m20;
    var s01 = f.m00 * f.m01 + f.m10 * f.m11 + f.m20 * f.m21;
    var s02 = f.m00 * f.m02 + f.m10 * f.m12 + f.m20 * f.m22;
    var s11 = f.m01 * f.m01 + f.m11 * f.m11 + f.m21 * f.m21;
    var s12 = f.m01 * f.m02 + f.m11 * f.m12 + f.m21 * f.m22;
    var s22 = f.m02 * f.m02 + f.m12 * f.m12 + f.m22 * f.m22;

    var v00 = 1.0; var v01 = 0.0; var v02 = 0.0;
    var v10 = 0.0; var v11 = 1.0; var v12 = 0.0;
    var v20 = 0.0; var v21 = 0.0; var v22 = 1.0;

    for (var sweep: u32 = 0u; sweep < 5u; sweep += 1u) {
        // Pair (0, 1)
        if abs(s01) > 1e-7 {
            let tau = (s11 - s00) / (2.0 * s01);
            let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);
            let c = inverseSqrt(1.0 + t * t);
            let sn = t * c;
            let ns00 = s00 - t * s01;
            let ns11 = s11 + t * s01;
            let ns02 = c * s02 - sn * s12;
            let ns12 = sn * s02 + c * s12;
            s00 = ns00; s11 = ns11; s01 = 0.0; s02 = ns02; s12 = ns12;
            let nv00 = c * v00 - sn * v01; let nv01 = sn * v00 + c * v01;
            let nv10 = c * v10 - sn * v11; let nv11 = sn * v10 + c * v11;
            let nv20 = c * v20 - sn * v21; let nv21 = sn * v20 + c * v21;
            v00 = nv00; v01 = nv01; v10 = nv10; v11 = nv11; v20 = nv20; v21 = nv21;
        }
        // Pair (0, 2)
        if abs(s02) > 1e-7 {
            let tau = (s22 - s00) / (2.0 * s02);
            let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);
            let c = inverseSqrt(1.0 + t * t);
            let sn = t * c;
            let ns00 = s00 - t * s02;
            let ns22 = s22 + t * s02;
            let ns01 = c * s01 - sn * s12;
            let ns12 = sn * s01 + c * s12;
            s00 = ns00; s22 = ns22; s02 = 0.0; s01 = ns01; s12 = ns12;
            let nv00 = c * v00 - sn * v02; let nv02 = sn * v00 + c * v02;
            let nv10 = c * v10 - sn * v12; let nv12 = sn * v10 + c * v12;
            let nv20 = c * v20 - sn * v22; let nv22 = sn * v20 + c * v22;
            v00 = nv00; v02 = nv02; v10 = nv10; v12 = nv12; v20 = nv20; v22 = nv22;
        }
        // Pair (1, 2)
        if abs(s12) > 1e-7 {
            let tau = (s22 - s11) / (2.0 * s12);
            let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);
            let c = inverseSqrt(1.0 + t * t);
            let sn = t * c;
            let ns11 = s11 - t * s12;
            let ns22 = s22 + t * s12;
            let ns01 = c * s01 - sn * s02;
            let ns02 = sn * s01 + c * s02;
            s11 = ns11; s22 = ns22; s12 = 0.0; s01 = ns01; s02 = ns02;
            let nv01 = c * v01 - sn * v02; let nv02 = sn * v01 + c * v02;
            let nv11 = c * v11 - sn * v12; let nv12 = sn * v11 + c * v12;
            let nv21 = c * v21 - sn * v22; let nv22 = sn * v21 + c * v22;
            v01 = nv01; v02 = nv02; v11 = nv11; v12 = nv12; v21 = nv21; v22 = nv22;
        }
    }

    var v = Mat3(v00, v01, v02, v10, v11, v12, v20, v21, v22);
    if m3_det(v) < 0.0 {
        v.m02 = -v.m02; v.m12 = -v.m12; v.m22 = -v.m22;
    }

    let b = m3_mul(f, v);
    var c0 = vec3<f32>(b.m00, b.m10, b.m20);
    var c1 = vec3<f32>(b.m01, b.m11, b.m21);
    var c2 = vec3<f32>(b.m02, b.m12, b.m22);
    var sig0 = length(c0);
    var sig1 = length(c1);
    var sig2 = length(c2);

    var u0 = select(vec3<f32>(1.0, 0.0, 0.0), c0 / sig0, sig0 > 1e-6);
    var u1 = select(vec3<f32>(0.0, 1.0, 0.0), c1 / sig1, sig1 > 1e-6);
    u1 = u1 - dot(u1, u0) * u0;
    let u1l = length(u1);
    if u1l > 1e-6 {
        u1 = u1 / u1l;
    } else {
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(u0.x) > 0.9);
        u1 = normalize(cross(u0, axis));
    }
    var u2 = cross(u0, u1);
    if dot(u2, c2) < 0.0 {
        sig2 = -sig2;
    }
    let umat = Mat3(u0.x, u1.x, u2.x, u0.y, u1.y, u2.y, u0.z, u1.z, u2.z);
    return Svd3(umat, vec3<f32>(sig0, sig1, sig2), v);
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_inv_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qi = vec4<f32>(-q.xyz, q.w);
    return quat_rot(qi, v);
}

fn cup_sdf(p: vec3<f32>, r_out: f32, r_in: f32, height: f32, bottom: f32) -> f32 {
    let r_xz = length(vec2<f32>(p.x, p.z));
    let d_out_r = r_xz - r_out;
    let d_out_y = max(p.y - height, -p.y);
    let d_outer = length(vec2<f32>(max(d_out_r, 0.0), max(d_out_y, 0.0))) + min(max(d_out_r, d_out_y), 0.0);
    let d_in_r = r_xz - r_in;
    let d_in_y = bottom - p.y;
    let d_cavity = length(vec2<f32>(max(d_in_r, 0.0), max(d_in_y, 0.0))) + min(max(d_in_r, d_in_y), 0.0);
    return max(d_outer, -d_cavity);
}

// Compute Kirchhoff stress scaled by `scale = -4 * dt * inv_dx^2 * vol0`.
fn compute_scaled_stress(c: Mat3, f: Mat3, jp_val: f32, scale: f32) -> Mat3 {
    if u.counts.w == 0u {
        let j_val = clamp(f.m00, 0.25, 4.0);
        let bulk = u.mat_params.x;
        let gamma = u.mat_params.y;
        let visc = max(u.snow_params.w, 0.0);
        let pressure = max(bulk * (pow(1.0 / j_val, gamma) - 1.0), 0.0);
        let p_diag = -pressure * j_val;
        // Newtonian viscous shear stress: 2 * mu * sym(C) = mu * (C + C^T)
        let s00 = scale * (p_diag + 2.0 * visc * c.m00);
        let s11 = scale * (p_diag + 2.0 * visc * c.m11);
        let s22 = scale * (p_diag + 2.0 * visc * c.m22);
        let s01 = scale * (visc * (c.m01 + c.m10));
        let s02 = scale * (visc * (c.m02 + c.m20));
        let s12 = scale * (visc * (c.m12 + c.m21));
        return Mat3(s00, s01, s02, s01, s11, s12, s02, s12, s22);
    }
    if u.counts.w == 2u {
        // Fixed-corotated elasto-plastic Snow (Stomakhin et al. 2013).
        let svd = svd3_jacobi(f);
        let r_mat = m3_mul_t(svd.u, svd.v);
        let j = max(m3_det(f), 0.1);
        let harden = exp(clamp(u.snow_params.z * (1.0 - jp_val), -6.0, 6.0));
        let mu = u.mat_params.x * harden;
        let lam = u.mat_params.y * harden;
        let f_minus_r = Mat3(
            f.m00 - r_mat.m00, f.m01 - r_mat.m01, f.m02 - r_mat.m02,
            f.m10 - r_mat.m10, f.m11 - r_mat.m11, f.m12 - r_mat.m12,
            f.m20 - r_mat.m20, f.m21 - r_mat.m21, f.m22 - r_mat.m22,
        );
        let corot = m3_mul_t(f_minus_r, f);
        let p_vol = lam * j * (j - 1.0);
        return Mat3(
            scale * (2.0 * mu * corot.m00 + p_vol), scale * (2.0 * mu * corot.m01), scale * (2.0 * mu * corot.m02),
            scale * (2.0 * mu * corot.m10), scale * (2.0 * mu * corot.m11 + p_vol), scale * (2.0 * mu * corot.m12),
            scale * (2.0 * mu * corot.m20), scale * (2.0 * mu * corot.m21), scale * (2.0 * mu * corot.m22 + p_vol),
        );
    }
    if u.counts.w == 3u || u.counts.w == 4u {
        // Hencky logarithmic-strain Kirchhoff stress shared by Sand (Drucker-Prager) & Metal (Von Mises J2).
        let svd = svd3_jacobi(f);
        let e0 = log(max(svd.s.x, 1e-4));
        let e1 = log(max(svd.s.y, 1e-4));
        let e2 = log(max(svd.s.z, 1e-4));
        let tr = e0 + e1 + e2;
        let mu = u.mat_params.x;
        let lam = u.mat_params.y;
        let d0 = scale * (2.0 * mu * e0 + lam * tr);
        let d1 = scale * (2.0 * mu * e1 + lam * tr);
        let d2 = scale * (2.0 * mu * e2 + lam * tr);
        let um = svd.u;
        return Mat3(
            um.m00 * d0 * um.m00 + um.m01 * d1 * um.m01 + um.m02 * d2 * um.m02,
            um.m00 * d0 * um.m10 + um.m01 * d1 * um.m11 + um.m02 * d2 * um.m12,
            um.m00 * d0 * um.m20 + um.m01 * d1 * um.m21 + um.m02 * d2 * um.m22,
            um.m10 * d0 * um.m00 + um.m11 * d1 * um.m01 + um.m12 * d2 * um.m02,
            um.m10 * d0 * um.m10 + um.m11 * d1 * um.m11 + um.m12 * d2 * um.m12,
            um.m10 * d0 * um.m20 + um.m11 * d1 * um.m21 + um.m12 * d2 * um.m22,
            um.m20 * d0 * um.m00 + um.m21 * d1 * um.m01 + um.m22 * d2 * um.m02,
            um.m20 * d0 * um.m10 + um.m21 * d1 * um.m11 + um.m22 * d2 * um.m12,
            um.m20 * d0 * um.m20 + um.m21 * d1 * um.m21 + um.m22 * d2 * um.m22,
        );
    }
    // Compressible Neo-Hookean: P F^T = mu*(F F^T - I) + lambda*ln(J)*I.
    let j_safe = max(m3_det(f), 0.2);
    let mu = u.mat_params.x;
    let lam_ln = u.mat_params.y * log(j_safe);
    let fft00 = f.m00 * f.m00 + f.m01 * f.m01 + f.m02 * f.m02;
    let fft01 = f.m00 * f.m10 + f.m01 * f.m11 + f.m02 * f.m12;
    let fft02 = f.m00 * f.m20 + f.m01 * f.m21 + f.m02 * f.m22;
    let fft11 = f.m10 * f.m10 + f.m11 * f.m11 + f.m12 * f.m12;
    let fft12 = f.m10 * f.m20 + f.m11 * f.m21 + f.m12 * f.m22;
    let fft22 = f.m20 * f.m20 + f.m21 * f.m21 + f.m22 * f.m22;
    return Mat3(
        scale * (mu * (fft00 - 1.0) + lam_ln), scale * (mu * fft01), scale * (mu * fft02),
        scale * (mu * fft01), scale * (mu * (fft11 - 1.0) + lam_ln), scale * (mu * fft12),
        scale * (mu * fft02), scale * (mu * fft12), scale * (mu * (fft22 - 1.0) + lam_ln),
    );
}

fn load_mat3(off: u32) -> Mat3 {
    return Mat3(
        p_state[off], p_state[off + 1u], p_state[off + 2u],
        p_state[off + 3u], p_state[off + 4u], p_state[off + 5u],
        p_state[off + 6u], p_state[off + 7u], p_state[off + 8u],
    );
}

fn store_mat3(off: u32, m: Mat3) {
    p_state[off] = m.m00;
    p_state[off + 1u] = m.m01;
    p_state[off + 2u] = m.m02;
    p_state[off + 3u] = m.m10;
    p_state[off + 4u] = m.m11;
    p_state[off + 5u] = m.m12;
    p_state[off + 6u] = m.m20;
    p_state[off + 7u] = m.m21;
    p_state[off + 8u] = m.m22;
}

fn scatter_particle_p2g(
    pos: vec3<f32>,
    vel: vec3<f32>,
    mass: f32,
    vol0: f32,
    c: Mat3,
    f: Mat3,
    jp_val: f32,
    env_cell_base: u32,
) {
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let dx = u.origin_dx.w;
    let inv_dx = 1.0 / dx;
    let dt = u.gravity_dt.w;
    let scale = -4.0 * dt * inv_dx * inv_dx * vol0;
    let s = compute_scaled_stress(c, f, jp_val, scale);

    let q00 = s.m00 + mass * c.m00; let q01 = s.m01 + mass * c.m01; let q02 = s.m02 + mass * c.m02;
    let q10 = s.m10 + mass * c.m10; let q11 = s.m11 + mass * c.m11; let q12 = s.m12 + mass * c.m12;
    let q20 = s.m20 + mass * c.m20; let q21 = s.m21 + mass * c.m21; let q22 = s.m22 + mass * c.m22;

    let gx = (pos.x - u.origin_dx.x) * inv_dx;
    let gy = (pos.y - u.origin_dx.y) * inv_dx;
    let gz = (pos.z - u.origin_dx.z) * inv_dx;
    let bx = i32(floor(gx - 0.5));
    let by = i32(floor(gy - 0.5));
    let bz = i32(floor(gz - 0.5));
    let fx = gx - f32(bx);
    let fy = gy - f32(by);
    let fz = gz - f32(bz);

    let mvx = mass * vel.x;
    let mvy = mass * vel.y;
    let mvz = mass * vel.z;
    let stride_z = nx * ny;

    for (var dz: u32 = 0u; dz < 3u; dz += 1u) {
        let iz = bz + i32(dz);
        if iz < 0 || iz >= i32(nz) { continue; }
        let wz = bspline_w(dz, fz);
        let dpos_z = (f32(dz) - fz) * dx;
        let base_z = env_cell_base + u32(iz) * stride_z;
        for (var dy: u32 = 0u; dy < 3u; dy += 1u) {
            let iy = by + i32(dy);
            if iy < 0 || iy >= i32(ny) { continue; }
            let w_yz = bspline_w(dy, fy) * wz;
            let dpos_y = (f32(dy) - fy) * dx;
            let base_yz = base_z + u32(iy) * nx;
            for (var dx_i: u32 = 0u; dx_i < 3u; dx_i += 1u) {
                let ix = bx + i32(dx_i);
                if ix < 0 || ix >= i32(nx) { continue; }
                let w = bspline_w(dx_i, fx) * w_yz;
                if w <= 0.0 { continue; }
                let dpos_x = (f32(dx_i) - fx) * dx;
                let gbase = (base_yz + u32(ix)) * 4u;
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

struct G2pOut {
    pos: vec3<f32>,
    vel: vec3<f32>,
    c: Mat3,
    f: Mat3,
    jp: f32,
};

fn gather_and_update_particle(pi: u32, env_cell_base: u32) -> G2pOut {
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let stride_z = nx * ny;
    let pm = p_pos_mass[pi];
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

    var vx_new = 0.0; var vy_new = 0.0; var vz_new = 0.0;
    var c00 = 0.0; var c01 = 0.0; var c02 = 0.0;
    var c10 = 0.0; var c11 = 0.0; var c12 = 0.0;
    var c20 = 0.0; var c21 = 0.0; var c22 = 0.0;
    let apic_k = 4.0 * inv_dx * inv_dx;

    for (var dz: u32 = 0u; dz < 3u; dz += 1u) {
        let iz = bz + i32(dz);
        if iz < 0 || iz >= i32(nz) { continue; }
        let wz = bspline_w(dz, fz);
        let dpos_z = (f32(dz) - fz) * dx;
        let base_z = env_cell_base + u32(iz) * stride_z;
        for (var dy: u32 = 0u; dy < 3u; dy += 1u) {
            let iy = by + i32(dy);
            if iy < 0 || iy >= i32(ny) { continue; }
            let w_yz = bspline_w(dy, fy) * wz;
            let dpos_y = (f32(dy) - fy) * dx;
            let base_yz = base_z + u32(iy) * nx;
            for (var dx_i: u32 = 0u; dx_i < 3u; dx_i += 1u) {
                let ix = bx + i32(dx_i);
                if ix < 0 || ix >= i32(nx) { continue; }
                let w = bspline_w(dx_i, fx) * w_yz;
                if w <= 0.0 { continue; }
                let dpos_x = (f32(dx_i) - fx) * dx;
                let gv = grid_vel[base_yz + u32(ix)];
                vx_new += w * gv.x;
                vy_new += w * gv.y;
                vz_new += w * gv.z;
                let wk = w * apic_k;
                c00 += wk * gv.x * dpos_x; c01 += wk * gv.x * dpos_y; c02 += wk * gv.x * dpos_z;
                c10 += wk * gv.y * dpos_x; c11 += wk * gv.y * dpos_y; c12 += wk * gv.y * dpos_z;
                c20 += wk * gv.z * dpos_x; c21 += wk * gv.z * dpos_y; c22 += wk * gv.z * dpos_z;
            }
        }
    }

    let pad = f32(u.counts.z);
    let min_p = u.origin_dx.xyz + vec3<f32>((pad + 0.5) * dx);
    let max_p = max(
        min_p,
        u.origin_dx.xyz + vec3<f32>(
            (f32(nx - 1u) - pad - 0.5) * dx,
            (f32(ny - 1u) - pad - 0.5) * dx,
            (f32(nz - 1u) - pad - 0.5) * dx,
        ),
    );
    let vel_new = vec3<f32>(vx_new, vy_new, vz_new);
    let pos_new = clamp(pm.xyz + dt * vel_new, min_p, max_p);
    let c_new = Mat3(c00, c01, c02, c10, c11, c12, c20, c21, c22);

    let s_base = pi * P_STATE_STRIDE;
    var f_new = load_mat3(s_base + 9u);
    var jp_new = p_state[s_base + 18u];

    if u.counts.w == 0u {
        let j_new = clamp(f_new.m00 * (1.0 + dt * (c00 + c11 + c22)), 0.25, 4.0);
        f_new.m00 = j_new;
        jp_new = j_new;
    } else {
        let inc = Mat3(
            1.0 + dt * c00, dt * c01, dt * c02,
            dt * c10, 1.0 + dt * c11, dt * c12,
            dt * c20, dt * c21, 1.0 + dt * c22,
        );
        f_new = m3_mul(inc, f_new);
        if u.counts.w == 2u {
            // Snow SVD singular-value plastic clamping + plastic Jp update.
            let svd = svd3_jacobi(f_new);
            let smin = u.snow_params.x;
            let smax = u.snow_params.y;
            let s_clamped = clamp(svd.s, vec3<f32>(smin), vec3<f32>(smax));
            let old_det = svd.s.x * svd.s.y * svd.s.z;
            let new_det = max(s_clamped.x * s_clamped.y * s_clamped.z, 1e-4);
            jp_new = clamp(jp_new * (old_det / new_det), 0.1, 20.0);
            let us = Mat3(
                svd.u.m00 * s_clamped.x, svd.u.m01 * s_clamped.y, svd.u.m02 * s_clamped.z,
                svd.u.m10 * s_clamped.x, svd.u.m11 * s_clamped.y, svd.u.m12 * s_clamped.z,
                svd.u.m20 * s_clamped.x, svd.u.m21 * s_clamped.y, svd.u.m22 * s_clamped.z,
            );
            f_new = m3_mul_t(us, svd.v);
        } else if u.counts.w == 3u {
            // Klar et al. (SIGGRAPH 2016) Drucker-Prager cone projection in Hencky log-strain space.
            let svd = svd3_jacobi(f_new);
            let mu = u.mat_params.x;
            let lam = u.mat_params.y;
            let e = vec3<f32>(
                log(clamp(svd.s.x, 1e-4, 1e2)),
                log(clamp(svd.s.y, 1e-4, 1e2)),
                log(clamp(svd.s.z, 1e-4, 1e2)),
            );
            let tr = e.x + e.y + e.z;
            let bulk3 = max(3.0 * lam + 2.0 * mu, 1e-6);
            let e_coh = max(u.snow_params.y, 0.0) / bulk3;
            let tr_eff = tr - e_coh;
            let e_hat = e - vec3<f32>(tr / 3.0);
            let e_hat_norm = length(e_hat);
            let alpha = u.snow_params.x;
            var e_proj = e;
            if tr_eff > 0.0 || e_hat_norm <= 1e-6 {
                e_proj = vec3<f32>(e_coh / 3.0);
            } else {
                let dg = e_hat_norm + (bulk3 / max(2.0 * mu, 1e-6)) * alpha * tr_eff;
                if dg > 0.0 {
                    e_proj = vec3<f32>(tr / 3.0) + e_hat * (1.0 - dg / e_hat_norm);
                }
            }
            let sp = exp(clamp(e_proj, vec3<f32>(-3.0), vec3<f32>(2.0)));
            let us = Mat3(
                svd.u.m00 * sp.x, svd.u.m01 * sp.y, svd.u.m02 * sp.z,
                svd.u.m10 * sp.x, svd.u.m11 * sp.y, svd.u.m12 * sp.z,
                svd.u.m20 * sp.x, svd.u.m21 * sp.y, svd.u.m22 * sp.z,
            );
            f_new = m3_mul_t(us, svd.v);
        } else if u.counts.w == 4u {
            // Von Mises (J2) deviatoric return mapping with isotropic linear work hardening.
            let svd = svd3_jacobi(f_new);
            let mu = u.mat_params.x;
            let e = vec3<f32>(
                log(clamp(svd.s.x, 1e-4, 1e2)),
                log(clamp(svd.s.y, 1e-4, 1e2)),
                log(clamp(svd.s.z, 1e-4, 1e2)),
            );
            let tr = e.x + e.y + e.z;
            let e_hat = e - vec3<f32>(tr / 3.0);
            let e_hat_norm = length(e_hat);
            let hard = max(u.snow_params.y, 0.0);
            let sy = max(u.snow_params.x, 1.0) + hard * max(jp_new - 1.0, 0.0);
            let sqrt23 = 0.8164966;
            let f_yield = 2.0 * mu * e_hat_norm - sqrt23 * sy;
            var e_proj = e;
            if f_yield > 0.0 && e_hat_norm > 1e-6 {
                let dg = f_yield / max(2.0 * mu + 0.6666667 * hard, 1e-6);
                let shrink = max(1.0 - dg / e_hat_norm, 0.0);
                jp_new = clamp(jp_new + sqrt23 * dg, 1.0, 20.0);
                e_proj = vec3<f32>(tr / 3.0) + e_hat * shrink;
            }
            let sp = exp(clamp(e_proj, vec3<f32>(-3.0), vec3<f32>(2.0)));
            let us = Mat3(
                svd.u.m00 * sp.x, svd.u.m01 * sp.y, svd.u.m02 * sp.z,
                svd.u.m10 * sp.x, svd.u.m11 * sp.y, svd.u.m12 * sp.z,
                svd.u.m20 * sp.x, svd.u.m21 * sp.y, svd.u.m22 * sp.z,
            );
            f_new = m3_mul_t(us, svd.v);
        } else {
            // Neo-Hookean SVD clamp: prevent element inversion / degenerate F blowup.
            let det_f = m3_det(f_new);
            let max_f = max(
                max(max(abs(f_new.m00), abs(f_new.m01)), max(abs(f_new.m02), abs(f_new.m10))),
                max(max(abs(f_new.m11), abs(f_new.m12)), max(max(abs(f_new.m20), abs(f_new.m21)), abs(f_new.m22))),
            );
            if det_f < 0.25 || det_f > 4.0 || max_f > 4.0 {
                let svd = svd3_jacobi(f_new);
                let sc = clamp(svd.s, vec3<f32>(0.25), vec3<f32>(4.0));
                let us = Mat3(
                    svd.u.m00 * sc.x, svd.u.m01 * sc.y, svd.u.m02 * sc.z,
                    svd.u.m10 * sc.x, svd.u.m11 * sc.y, svd.u.m12 * sc.z,
                    svd.u.m20 * sc.x, svd.u.m21 * sc.y, svd.u.m22 * sc.z,
                );
                f_new = m3_mul_t(us, svd.v);
            }
        }
    }

    return G2pOut(pos_new, vel_new, c_new, f_new, jp_new);
}

@compute @workgroup_size(64)
fn mpm_clear_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    let total_cells = u.dims.x * u.dims.y * u.dims.z * u.dims.w;
    if cell >= total_cells { return; }
    let base = cell * 4u;
    atomicStore(&grid_fixed[base], 0u);
    atomicStore(&grid_fixed[base + 1u], 0u);
    atomicStore(&grid_fixed[base + 2u], 0u);
    atomicStore(&grid_fixed[base + 3u], 0u);
}

@compute @workgroup_size(64)
fn mpm_p2g(@builtin(global_invocation_id) id: vec3<u32>) {
    let pi = id.x;
    if pi >= u.counts.y { return; }
    let cells_per_env = u.dims.x * u.dims.y * u.dims.z;
    let env_id = pi / max(u.counts.x, 1u);
    let env_cell_base = env_id * cells_per_env;
    let pm = p_pos_mass[pi];
    let vv = p_vel_vol[pi];
    let sb = pi * P_STATE_STRIDE;
    let c = load_mat3(sb);
    let f = load_mat3(sb + 9u);
    let jp_val = p_state[sb + 18u];
    scatter_particle_p2g(pm.xyz, vv.xyz, pm.w, vv.w, c, f, jp_val, env_cell_base);
}

@compute @workgroup_size(64)
fn mpm_grid_update(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let cells_per_env = nx * ny * nz;
    let total_cells = cells_per_env * u.dims.w;
    if cell >= total_cells { return; }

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

    let env_id = cell / cells_per_env;
    let local_cell = cell - env_id * cells_per_env;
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
        vx = 0.0; vy *= 1.0 - fric; vz *= 1.0 - fric;
    }
    if (iy <= pad && vy < 0.0) || (iy >= hi_y && vy > 0.0) {
        vy = 0.0; vx *= 1.0 - fric; vz *= 1.0 - fric;
    }
    if (iz <= pad && vz < 0.0) || (iz >= hi_z && vz > 0.0) {
        vz = 0.0; vx *= 1.0 - fric; vy *= 1.0 - fric;
    }

    // Analytic GPU dynamic solid SDF boundary projection (Sphere / Box / Capsule) with per-env
    // filtering and Newton 3rd-law atomic impulse writeback into `solid_impulses`.
    let n_solids = u.extra.x;
    if n_solids > 0u {
        let dx = u.origin_dx.w;
        let xg = u.origin_dx.xyz + vec3<f32>(f32(ix), f32(iy), f32(iz)) * dx;
        var vel = vec3<f32>(vx, vy, vz);
        for (var si: u32 = 0u; si < n_solids; si += 1u) {
            let s = solids[si];
            if s.env_meta.x != 0xFFFFFFFFu && s.env_meta.x != env_id {
                continue;
            }
            let lp = quat_inv_rot(s.rot_quat, xg - s.pos_kind.xyz);
            var phi = 1e6;
            var n_loc = vec3<f32>(0.0, 1.0, 0.0);
            let kind = u32(round(s.pos_kind.w));
            if kind == 0u {
                let d = length(lp);
                phi = d - s.extents_fric.x;
                n_loc = select(vec3<f32>(0.0, 1.0, 0.0), lp / d, d > 1e-6);
            } else if kind == 1u {
                let h = s.extents_fric.xyz;
                let q = abs(lp) - h;
                let out_v = max(q, vec3<f32>(0.0));
                let out_d = length(out_v);
                phi = out_d + min(max(q.x, max(q.y, q.z)), 0.0);
                if out_d > 1e-6 {
                    n_loc = (out_v / out_d) * sign(lp);
                } else if q.x >= q.y && q.x >= q.z {
                    n_loc = vec3<f32>(select(-1.0, 1.0, lp.x >= 0.0), 0.0, 0.0);
                } else if q.y >= q.z {
                    n_loc = vec3<f32>(0.0, select(-1.0, 1.0, lp.y >= 0.0), 0.0);
                } else {
                    n_loc = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, lp.z >= 0.0));
                }
            } else if kind == 2u {
                let half_len = 0.5 * max(s.extents_fric.y, 0.0);
                let cz = clamp(lp.z, -half_len, half_len);
                let diff = vec3<f32>(lp.x, lp.y, lp.z - cz);
                let d = length(diff);
                phi = d - s.extents_fric.x;
                n_loc = select(vec3<f32>(0.0, 1.0, 0.0), diff / d, d > 1e-6);
            } else {
                // Analytical open-top cylindrical Cup SDF matching `gauge-sim/src/coupling.rs::cup_sdf`.
                let r_out = s.extents_fric.x;
                let r_in = s.extents_fric.y;
                let ch = s.extents_fric.z;
                let bot = bitcast<f32>(s.env_meta.y);
                phi = cup_sdf(lp, r_out, r_in, ch, bot);
                let eps = 1e-3;
                let gx = cup_sdf(lp + vec3<f32>(eps, 0.0, 0.0), r_out, r_in, ch, bot)
                    - cup_sdf(lp - vec3<f32>(eps, 0.0, 0.0), r_out, r_in, ch, bot);
                let gy = cup_sdf(lp + vec3<f32>(0.0, eps, 0.0), r_out, r_in, ch, bot)
                    - cup_sdf(lp - vec3<f32>(0.0, eps, 0.0), r_out, r_in, ch, bot);
                let gz = cup_sdf(lp + vec3<f32>(0.0, 0.0, eps), r_out, r_in, ch, bot)
                    - cup_sdf(lp - vec3<f32>(0.0, 0.0, eps), r_out, r_in, ch, bot);
                let g = vec3<f32>(gx, gy, gz);
                let gl = length(g);
                n_loc = select(vec3<f32>(0.0, 1.0, 0.0), g / gl, gl > 1e-6);
            }
            if phi <= s.vel_margin.w {
                let n = normalize(quat_rot(s.rot_quat, n_loc));
                let v_old = vel;
                let v_rel = vel - s.vel_margin.xyz;
                let vn = dot(v_rel, n);
                if vn < 0.0 {
                    let vt = v_rel - n * vn;
                    let vtl = length(vt);
                    let mu_f = max(s.extents_fric.w, 0.0);
                    let v_proj = select(vt * max(1.0 + mu_f * vn / vtl, 0.0), vec3<f32>(0.0), vtl <= -mu_f * vn || vtl <= 1e-6);
                    vel = s.vel_margin.xyz + v_proj;
                    let imp = -m * (vel - v_old);
                    let torque = cross(xg - s.pos_kind.xyz, imp);
                    let ib = si * 8u;
                    atomicAdd(&solid_impulses[ib], encode_fixed(imp.x));
                    atomicAdd(&solid_impulses[ib + 1u], encode_fixed(imp.y));
                    atomicAdd(&solid_impulses[ib + 2u], encode_fixed(imp.z));
                    atomicAdd(&solid_impulses[ib + 3u], encode_fixed(torque.x));
                    atomicAdd(&solid_impulses[ib + 4u], encode_fixed(torque.y));
                    atomicAdd(&solid_impulses[ib + 5u], encode_fixed(torque.z));
                    atomicAdd(&solid_impulses[ib + 6u], encode_fixed(m));
                    atomicAdd(&solid_impulses[ib + 7u], 1u);
                }
            }
        }
        vx = vel.x; vy = vel.y; vz = vel.z;
    }

    grid_vel[cell] = vec4<f32>(vx, vy, vz, m);
}

@compute @workgroup_size(64)
fn mpm_g2p(@builtin(global_invocation_id) id: vec3<u32>) {
    let pi = id.x;
    if pi >= u.counts.y { return; }
    let cells_per_env = u.dims.x * u.dims.y * u.dims.z;
    let env_id = pi / max(u.counts.x, 1u);
    let env_cell_base = env_id * cells_per_env;
    let pm = p_pos_mass[pi];
    let vv = p_vel_vol[pi];
    let res = gather_and_update_particle(pi, env_cell_base);
    p_pos_mass[pi] = vec4<f32>(res.pos, pm.w);
    p_vel_vol[pi] = vec4<f32>(res.vel, vv.w);
    let sb = pi * P_STATE_STRIDE;
    store_mat3(sb, res.c);
    store_mat3(sb + 9u, res.f);
    p_state[sb + 18u] = res.jp;
}

// Fused G2P2G kernel (Wang et al., SIGGRAPH 2020): gathers step k velocity/C from `grid_vel`,
// updates pos/F/Jp in registers, and immediately scatters step k+1 momentum & stress into
// `grid_fixed` without writing or re-reading `p_vel_vol` or `C` between substeps.
@compute @workgroup_size(64)
fn mpm_g2p2g(@builtin(global_invocation_id) id: vec3<u32>) {
    let pi = id.x;
    if pi >= u.counts.y { return; }
    let cells_per_env = u.dims.x * u.dims.y * u.dims.z;
    let env_id = pi / max(u.counts.x, 1u);
    let env_cell_base = env_id * cells_per_env;
    let pm = p_pos_mass[pi];
    let vv = p_vel_vol[pi];
    let res = gather_and_update_particle(pi, env_cell_base);
    p_pos_mass[pi] = vec4<f32>(res.pos, pm.w);
    let sb = pi * P_STATE_STRIDE;
    store_mat3(sb + 9u, res.f);
    p_state[sb + 18u] = res.jp;
    scatter_particle_p2g(res.pos, res.vel, pm.w, vv.w, res.c, res.f, res.jp, env_cell_base);
}
