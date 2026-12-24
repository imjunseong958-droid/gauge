// GLINT Metric-Nyquist Gates, Strang-Fix EWA Weight Builder, Kalman/EWA Base Fusion,
// Fast Forward/Adjoint EWA, Dual Woodbury PCG (Zero CPU-GPU Sync), and Noise Shaping.

const PI: f32 = 3.14159265358979323846;

fn is_fin_e(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn clean_e(v: f32, nan_val: f32, posinf_val: f32, neginf_val: f32) -> f32 {
    let b = bitcast<u32>(v);
    if ((b & 0x7f800000u) == 0x7f800000u) {
        if ((b & 0x007fffffu) != 0u) {
            return nan_val;
        }
        return select(posinf_val, neginf_val, (b & 0x80000000u) != 0u);
    }
    return v;
}

fn encode_log_e(x_in: f32) -> f32 {
    let x = clean_e(x_in, 0.0, 1e4, -1e4);
    if (x == 0.0) {
        return 0.0;
    }
    let s = select(-1.0, 1.0, x > 0.0);
    return s * log(1.0 + abs(x));
}

fn decode_log_e(u_in: f32) -> f32 {
    let u = clamp(u_in, -10.0, 10.0);
    if (u == 0.0) {
        return 0.0;
    }
    let s = select(-1.0, 1.0, u > 0.0);
    return s * (exp(abs(u)) - 1.0);
}

// ============================================================================
// Pass A: Build Metric-Nyquist Gates (eigen_2x2 + masks + cond_buf[24..29])
// ============================================================================
struct GateBuildParams {
    w: u32,
    h: u32,
    flags: u32, // bit0: has_prec, bit1: has_aniso, bit2: use_nyquist, bit3: has_depth, bit4: has_preserve_thresh
    _pad: u32,
    prior_tau: f32,
    lock_stiffness: f32,
    preserve_thresh: f32,
    physics_anchor_weight: f32,
};

@group(0) @binding(0) var<uniform> gbp: GateBuildParams;
@group(0) @binding(1) var<storage, read> obs_pack_g: array<f32>; // [4HW..5HW] prec, [5HW..8HW] aniso
@group(0) @binding(2) var<storage, read> depth_g: array<f32>;
// gate_pack_f32 [8*HW]: [0] lam_max, [1] lam_min, [2..4] u_max, [4..6] u_min, [6] unlocked_f, [7] lam_ratio
@group(0) @binding(3) var<storage, read_write> gate_pack: array<f32>;
@group(0) @binding(4) var<storage, read_write> gate_flags: array<u32>; // bit0: sub_nyq, bit1: hard_obs, bit2: hard_lock, bit3: nothing
@group(0) @binding(5) var<storage, read_write> cond_g: array<f32>;
@group(0) @binding(6) var<storage, read_write> gate_stats: array<atomic<u32>>; // [0]=sub_nyq_cnt, [1]=locked_cnt, [2]=open_cnt

@compute @workgroup_size(16, 16, 1)
fn build_gates_gpu(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= gbp.w || gid.y >= gbp.h) {
        return;
    }
    let hw = gbp.w * gbp.h;
    let idx = gid.y * gbp.w + gid.x;

    let has_prec = (gbp.flags & 1u) != 0u;
    let has_aniso = (gbp.flags & 2u) != 0u;
    let use_nyquist = (gbp.flags & 4u) != 0u;
    let has_depth = (gbp.flags & 8u) != 0u;
    let has_thresh = (gbp.flags & 16u) != 0u;

    let prec = select(0.0, max(clean_e(obs_pack_g[4u * hw + idx], 0.0, 1e6, 0.0), 0.0), has_prec);

    var lmax: f32 = 1.0;
    var lmin: f32 = 1.0;
    var ux: f32 = 1.0;
    var uy: f32 = 0.0;
    var vx: f32 = 0.0;
    var vy: f32 = 1.0;

    if (has_aniso) {
        let g11 = clean_e(obs_pack_g[5u * hw + idx], 1.0, 1e4, 0.0);
        let g12 = clean_e(obs_pack_g[6u * hw + idx], 0.0, 0.0, 0.0);
        let g22 = clean_e(obs_pack_g[7u * hw + idx], 1.0, 1e4, 0.0);
        let tr = g11 + g22;
        let diff = g11 - g22;
        let disc = sqrt(max(diff * diff + 4.0 * g12 * g12, 0.0) + 1e-24);
        lmax = max(0.5 * (tr + disc), 0.0);
        lmin = max(0.5 * (tr - disc), 0.0);

        let vx1 = lmax - g22;
        let vy1 = g12;
        let n1 = sqrt(vx1 * vx1 + vy1 * vy1 + 1e-24);
        let vx2 = g12;
        let vy2 = lmax - g11;
        let n2 = sqrt(vx2 * vx2 + vy2 * vy2 + 1e-24);

        let use1 = n1 >= n2;
        let tvx = select(vx2, vx1, use1);
        let tvy = select(vy2, vy1, use1);
        let tnrm = select(n2, n1, use1);
        let iso = abs(g12) <= 1e-10 && abs(diff) <= 1e-10;
        ux = select(tvx / max(tnrm, 1e-12), 1.0, iso);
        uy = select(tvy / max(tnrm, 1e-12), 0.0, iso);
        vx = -uy;
        vy = ux;
    }

    let sub_nyq = use_nyquist && has_aniso && (prec > 1e-8) && (lmin < 0.999);
    var hard_obs = false;
    var hard_lock = false;
    if (has_thresh && has_prec) {
        let thresh = select(gbp.preserve_thresh, max(gbp.preserve_thresh, 1.1754944e-38), gbp.preserve_thresh > 0.0);
        hard_obs = prec >= thresh;
        hard_lock = hard_obs && !sub_nyq;
    }

    let unlocked = select(1.0, 0.0, hard_lock);
    let tau = max(gbp.prior_tau, 1e-8);
    let m_obs = select(gbp.prior_tau / (prec + gbp.prior_tau), 0.0, hard_obs);

    var lr = prec / tau;
    if (hard_obs && sub_nyq) {
        lr = gbp.lock_stiffness;
    }
    if (hard_lock) {
        lr = 0.0;
    }
    if (gbp.physics_anchor_weight > 0.0 && prec <= 1e-6) {
        lr = gbp.physics_anchor_weight;
    }

    gate_pack[idx] = lmax;
    gate_pack[hw + idx] = lmin;
    gate_pack[2u * hw + idx] = ux;
    gate_pack[3u * hw + idx] = uy;
    gate_pack[4u * hw + idx] = vx;
    gate_pack[5u * hw + idx] = vy;
    gate_pack[6u * hw + idx] = unlocked;
    gate_pack[7u * hw + idx] = lr;

    var flg: u32 = 0u;
    if (sub_nyq) {
        flg = flg | 1u;
        atomicAdd(&gate_stats[0u], 1u);
    }
    if (hard_obs) {
        flg = flg | 2u;
    }
    if (hard_lock) {
        flg = flg | 4u;
        atomicAdd(&gate_stats[1u], 1u);
    }
    gate_flags[idx] = flg;

    if (has_depth) {
        let d = depth_g[idx];
        if (!is_fin_e(d) || d <= 0.0) {
            atomicAdd(&gate_stats[2u], 1u);
        }
    }

    // [24..29] Metric-Nyquist gates in cond_buf
    cond_g[24u * hw + idx] = m_obs;
    cond_g[25u * hw + idx] = log(1.0 + clamp(lmax, 0.0, 1e4));
    cond_g[26u * hw + idx] = log(1.0 + clamp(lmin, 0.0, 1e4));
    cond_g[27u * hw + idx] = ux * ux - uy * uy;
    cond_g[28u * hw + idx] = 2.0 * ux * uy;
}

// ============================================================================
// Pass B: Compute Normalized Strang-Fix EWA Weights [K^2 * HW]
// ============================================================================
struct EwaWeightParams {
    w: u32,
    h: u32,
    radius: u32,
    strang_fix: u32,
    physics_anchor_weight: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> ewp: EwaWeightParams;
@group(0) @binding(1) var<storage, read> obs_pack_ew: array<f32>;
@group(0) @binding(2) var<storage, read> gate_pack_ew: array<f32>;
@group(0) @binding(3) var<storage, read> gate_flags_ew: array<u32>;
@group(0) @binding(4) var<storage, read_write> ewa_w_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn compute_ewa_weights_gpu(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ewp.w || gid.y >= ewp.h) {
        return;
    }
    let hw = ewp.w * ewp.h;
    let idx = gid.y * ewp.w + gid.x;
    let r = i32(ewp.radius);
    let k_side = 2u * ewp.radius + 1u;
    let k_sq = k_side * k_side;
    let center_k = k_sq / 2u;

    let flg = gate_flags_ew[idx];
    let sub_nyq = (flg & 1u) != 0u;
    let prec = obs_pack_ew[4u * hw + idx];
    let use_anchor = (ewp.physics_anchor_weight > 0.0) && (prec <= 1e-6);

    var lmax_obs: f32 = 1.0;
    var lmin_obs: f32 = 1.0;
    if (use_anchor) {
        lmax_obs = 0.25;
        lmin_obs = 0.25;
    } else if (sub_nyq) {
        lmax_obs = gate_pack_ew[idx];
        lmin_obs = gate_pack_ew[hw + idx];
    }

    let eps: f32 = 1e-4;
    let su = min(0.5 * sqrt(max(1.0 / max(lmax_obs, eps) - 1.0, 0.0)), 4.0);
    let sv = min(0.5 * sqrt(max(1.0 / max(lmin_obs, eps) - 1.0, 0.0)), 4.0);
    let has_u = su >= 1e-4;
    let has_v = sv >= 1e-4;

    if (!has_u && !has_v) {
        for (var k: u32 = 0u; k < k_sq; k = k + 1u) {
            ewa_w_out[k * hw + idx] = select(0.0, 1.0, k == center_k);
        }
        return;
    }

    let ux = gate_pack_ew[2u * hw + idx];
    let uy = gate_pack_ew[3u * hw + idx];
    let vx = gate_pack_ew[4u * hw + idx];
    let vy = gate_pack_ew[5u * hw + idx];
    let inv_2su2 = select(0.0, 0.5 / max(su * su, 1e-8), has_u);
    let inv_2sv2 = select(0.0, 0.5 / max(sv * sv, 1e-8), has_v);
    let r_lim = f32(ewp.radius) + 0.5;

    var tmp: array<f32, 81>;
    var w_sum: f32 = 0.0;
    var k_idx: u32 = 0u;
    for (var dy_i: i32 = -r; dy_i <= r; dy_i = dy_i + 1) {
        for (var dx_i: i32 = -r; dx_i <= r; dx_i = dx_i + 1) {
            let dx = f32(dx_i);
            let dy = f32(dy_i);
            let au = dx * ux + dy * uy;
            let av = dx * vx + dy * vy;
            let expo = au * au * inv_2su2 + av * av * inv_2sv2;
            let mask_u = has_u || (abs(au) <= 0.5);
            let mask_v = has_v || (abs(av) <= 0.5);
            var w: f32 = 0.0;
            if (mask_u && mask_v && expo <= 9.0) {
                w = exp(-min(expo, 9.0));
                if (ewp.strang_fix != 0u && w > 0.0) {
                    if (has_u) {
                        let c = cos(0.5 * PI * min(abs(au) / r_lim, 1.0));
                        w = w * c * c;
                    }
                    if (has_v) {
                        let c = cos(0.5 * PI * min(abs(av) / r_lim, 1.0));
                        w = w * c * c;
                    }
                }
            }
            tmp[k_idx] = w;
            w_sum = w_sum + w;
            k_idx = k_idx + 1u;
        }
    }

    let inv_sum = 1.0 / max(w_sum, 1e-12);
    for (var k: u32 = 0u; k < k_sq; k = k + 1u) {
        tmp[k] = tmp[k] * inv_sum;
    }

    if (ewp.strang_fix != 0u) {
        let alpha_v = clamp((sv - 0.12) / 0.18, 0.0, 1.0);
        let alpha_u = clamp((su - 0.12) / 0.18, 0.0, 1.0);
        var s00: f32 = 0.0;
        var s01: f32 = 0.0;
        var s10: f32 = 0.0;
        var s11: f32 = 0.0;
        k_idx = 0u;
        for (var dy_i: i32 = -r; dy_i <= r; dy_i = dy_i + 1) {
            let oy = (abs(dy_i) & 1) == 1;
            for (var dx_i: i32 = -r; dx_i <= r; dx_i = dx_i + 1) {
                let ox = (abs(dx_i) & 1) == 1;
                if (!oy && !ox) {
                    s00 = s00 + tmp[k_idx];
                } else if (!oy && ox) {
                    s01 = s01 + tmp[k_idx];
                } else if (oy && !ox) {
                    s10 = s10 + tmp[k_idx];
                } else {
                    s11 = s11 + tmp[k_idx];
                }
                k_idx = k_idx + 1u;
            }
        }
        let diag_flag = select(0.0, 1.0, abs(vx) > 0.25 && abs(vy) > 0.25);
        let alpha_2d = max(min(alpha_u, alpha_v), alpha_v * diag_flag);
        let ok_2d = s00 > 1e-6 && s01 > 1e-6 && s10 > 1e-6 && s11 > 1e-6 && alpha_2d > 1e-5;

        if (ok_2d) {
            let sc00 = ((1.0 - alpha_2d) * s00 + 0.25 * alpha_2d) / max(s00, 1e-12);
            let sc01 = ((1.0 - alpha_2d) * s01 + 0.25 * alpha_2d) / max(s01, 1e-12);
            let sc10 = ((1.0 - alpha_2d) * s10 + 0.25 * alpha_2d) / max(s10, 1e-12);
            let sc11 = ((1.0 - alpha_2d) * s11 + 0.25 * alpha_2d) / max(s11, 1e-12);
            k_idx = 0u;
            for (var dy_i: i32 = -r; dy_i <= r; dy_i = dy_i + 1) {
                let oy = (abs(dy_i) & 1) == 1;
                for (var dx_i: i32 = -r; dx_i <= r; dx_i = dx_i + 1) {
                    let ox = (abs(dx_i) & 1) == 1;
                    var sc = sc00;
                    if (!oy && ox) {
                        sc = sc01;
                    } else if (oy && !ox) {
                        sc = sc10;
                    } else if (oy && ox) {
                        sc = sc11;
                    }
                    tmp[k_idx] = tmp[k_idx] * sc;
                    k_idx = k_idx + 1u;
                }
            }
        } else if (alpha_v > 1e-5) {
            let stretch_x = abs(vx) >= abs(vy);
            let s_odd = select(s10 + s11, s01 + s11, stretch_x);
            let s_even = select(s00 + s01, s00 + s10, stretch_x);
            if (s_odd > 1e-6 && s_even > 1e-6) {
                let t_odd = (1.0 - alpha_v) * s_odd + 0.5 * alpha_v;
                let t_even = 1.0 - t_odd;
                let sc_odd = t_odd / max(s_odd, 1e-12);
                let sc_even = t_even / max(s_even, 1e-12);
                k_idx = 0u;
                for (var dy_i: i32 = -r; dy_i <= r; dy_i = dy_i + 1) {
                    for (var dx_i: i32 = -r; dx_i <= r; dx_i = dx_i + 1) {
                        let is_odd = select((abs(dy_i) & 1) == 1, (abs(dx_i) & 1) == 1, stretch_x);
                        tmp[k_idx] = tmp[k_idx] * select(sc_even, sc_odd, is_odd);
                        k_idx = k_idx + 1u;
                    }
                }
            }
        }

        var renorm: f32 = 0.0;
        for (var k: u32 = 0u; k < k_sq; k = k + 1u) {
            renorm = renorm + tmp[k];
        }
        let inv_r = 1.0 / max(renorm, 1e-12);
        for (var k: u32 = 0u; k < k_sq; k = k + 1u) {
            tmp[k] = tmp[k] * inv_r;
        }
    }

    for (var k: u32 = 0u; k < k_sq; k = k + 1u) {
        ewa_w_out[k * hw + idx] = tmp[k];
    }
}

// ============================================================================
// Pass C: Fuse Metric-Nyquist Base `L_init`, `x0`, `cond[0..3]`, and `nothing` mask
// ============================================================================
struct FuseBaseParams {
    w: u32,
    h: u32,
    flags: u32, // bit0: has_footage, bit1: has_sub_nyquist, bit2: has_indirect, bit3: has_depth, bit4: has_footage_alpha
    mode: u32,
    prior_tau: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> fbp: FuseBaseParams;
@group(0) @binding(1) var<storage, read> fb_cand: array<f32>;
@group(0) @binding(2) var<storage, read> fb_ind_delta: array<f32>;
@group(0) @binding(3) var<storage, read> fb_obs_pack: array<f32>;
@group(0) @binding(4) var<storage, read> fb_y_low: array<f32>;
@group(0) @binding(5) var<storage, read> fb_c_low: array<f32>;
@group(0) @binding(6) var<storage, read> fb_gate_pack: array<f32>;
@group(0) @binding(7) var<storage, read> fb_flags: array<u32>;
@group(0) @binding(8) var<storage, read_write> fb_l_init: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn fuse_metric_nyquist_base(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fbp.w || gid.y >= fbp.h) {
        return;
    }
    let hw = fbp.w * fbp.h;
    let idx = gid.y * fbp.w + gid.x;
    let has_footage = (fbp.flags & 1u) != 0u;
    let has_sub = (fbp.flags & 2u) != 0u;
    let has_ind = (fbp.flags & 4u) != 0u;
    let has_falpha = (fbp.flags & 16u) != 0u;

    if (!has_footage) {
        for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
            fb_l_init[ch * hw + idx] = max(fb_cand[ch * hw + idx], 0.0);
        }
        return;
    }

    let flg = fb_flags[idx];
    let sub_nyq = (flg & 1u) != 0u;
    let hard_lock = (flg & 4u) != 0u;
    let prec = fb_obs_pack[4u * hw + idx];
    let cover = select(1.0, fb_obs_pack[3u * hw + idx], has_falpha);
    let ke = cover * (prec / (prec + max(fbp.prior_tau, 1e-8)));
    let lmin = fb_gate_pack[hw + idx];
    let w_hi = min(sqrt(max(lmin, 0.0)), 1.0);
    let k_hi = ke * w_hi;

    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        let off = ch * hw + idx;
        let cand = fb_cand[off];
        let foot = fb_obs_pack[off];
        var val: f32;
        if (has_sub && sub_nyq) {
            let yl = fb_y_low[off];
            let cl = fb_c_low[off];
            val = ((1.0 - ke) * cl + ke * yl) + ((1.0 - k_hi) * (cand - cl) + k_hi * (foot - yl));
        } else {
            val = (1.0 - ke) * cand + ke * foot;
        }
        if (fbp.mode == 3u && has_ind) {
            val = max(val + ke * fb_ind_delta[off], 0.0);
        }
        if (hard_lock) {
            val = foot;
        }
        fb_l_init[off] = max(val, 0.0);
    }
}

struct FinalizeBaseParams {
    w: u32,
    h: u32,
    flags: u32, // bit0: has_depth, bit1: on_drawn, bit2: has_footage, bit3: has_footage_alpha
    _pad: u32,
};

@group(0) @binding(0) var<uniform> fzp: FinalizeBaseParams;
@group(0) @binding(1) var<storage, read> fz_l_init: array<f32>;
@group(0) @binding(2) var<storage, read> fz_depth: array<f32>;
@group(0) @binding(3) var<storage, read> fz_obs_pack: array<f32>;
@group(0) @binding(4) var<storage, read_write> fz_x0: array<f32>;
@group(0) @binding(5) var<storage, read_write> fz_cond: array<f32>;
@group(0) @binding(6) var<storage, read_write> fz_flags: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn finalize_base_and_nothing(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fzp.w || gid.y >= fzp.h) {
        return;
    }
    let hw = fzp.w * fzp.h;
    let idx = gid.y * fzp.w + gid.x;

    let r = fz_l_init[idx];
    let g = fz_l_init[hw + idx];
    let b = fz_l_init[2u * hw + idx];
    let lr = encode_log_e(r);
    let lg = encode_log_e(g);
    let lb = encode_log_e(b);

    fz_x0[idx] = lr;
    fz_x0[hw + idx] = lg;
    fz_x0[2u * hw + idx] = lb;
    fz_cond[idx] = lr;
    fz_cond[hw + idx] = lg;
    fz_cond[2u * hw + idx] = lb;

    let has_depth = (fzp.flags & 1u) != 0u;
    let on_drawn = (fzp.flags & 2u) != 0u;
    if (has_depth && on_drawn) {
        let d = fz_depth[idx];
        let no_surf = !is_fin_e(d) || d <= 0.0;
        let dark = (r == 0.0) && (g == 0.0) && (b == 0.0);
        let prec = fz_obs_pack[4u * hw + idx];
        let has_footage = (fzp.flags & 4u) != 0u;
        let has_falpha = (fzp.flags & 8u) != 0u;
        var filmed = false;
        if (has_footage) {
            filmed = select(true, fz_obs_pack[3u * hw + idx] > 0.0, has_falpha);
        }
        if (no_surf && dark && prec <= 0.0 && !filmed) {
            fz_flags[idx] = fz_flags[idx] | 8u;
        }
    }
}

// ============================================================================
// Pass D: Core EWA Forward / Fast Exact Adjoint / Diagonal Woodbury / M-Jac / Shape-Noise
// ============================================================================
struct EwaParams {
    w: u32,
    h: u32,
    channels: u32,
    radius: u32,
    mode: u32,
    // 0: forward EWA L_G(src)
    // 1: exact adjoint L_G^T(src) (fast interior path + boundary clamp)
    // 2: diagonal Woodbury: dst = (src * unlocked) / max(1 + aux_diag, 1) * unlocked (aux_diag=m_sq*jac_u^2)
    // 3: apply_ewa_sq: forward EWA with ewa_w^2 on src^2, then dst = max(1 + aux_diag * acc, 1) (computes s_diag)
    // 4: shape_noise: src=eta_u, ewa_w=seen, aux_diag=g_term (m_sqrt*jac)^2 -> dst = (eta_u - (1 - 1/sqrt(1+g))*seen)
    // 5: pointwise mul: dst = src * aux_diag (for m_sqrt * filtered or jac_u * adj)
    // 6: pointwise residual: dst = src + aux_diag (for S(p) = p + A A^T p)
    // 7: pointwise sub: dst = src - aux_diag
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> ep: EwaParams;
@group(0) @binding(1) var<storage, read> src_buf: array<f32>;
@group(0) @binding(2) var<storage, read> ewa_w: array<f32>;
@group(0) @binding(3) var<storage, read> aux_diag: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst_buf: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn ewa_woodbury_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ep.w || gid.y >= ep.h) {
        return;
    }
    let hw = ep.w * ep.h;
    let idx = gid.y * ep.w + gid.x;

    if (ep.mode == 2u) {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            let off = ch * hw + idx;
            let denom = max(1.0 + aux_diag[off], 1.0);
            dst_buf[off] = src_buf[off] / denom;
        }
        return;
    }
    if (ep.mode == 4u) {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            let off = ch * hw + idx;
            let coeff = 1.0 - inverseSqrt(1.0 + max(aux_diag[off], 0.0));
            dst_buf[off] = src_buf[off] - coeff * ewa_w[off];
        }
        return;
    }
    if (ep.mode == 5u) {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            let off = ch * hw + idx;
            dst_buf[off] = src_buf[off] * aux_diag[off];
        }
        return;
    }
    if (ep.mode == 6u) {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            let off = ch * hw + idx;
            dst_buf[off] = src_buf[off] + aux_diag[off];
        }
        return;
    }
    if (ep.mode == 7u) {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            let off = ch * hw + idx;
            dst_buf[off] = src_buf[off] - aux_diag[off];
        }
        return;
    }

    let r = i32(ep.radius);
    let k_side = 2u * ep.radius + 1u;

    if (ep.mode == 0u || ep.mode == 3u) {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            var acc: f32 = 0.0;
            var k: u32 = 0u;
            for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
                let sy = u32(clamp(i32(gid.y) + dy, 0, i32(ep.h) - 1));
                for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
                    let sx = u32(clamp(i32(gid.x) + dx, 0, i32(ep.w) - 1));
                    let wk = ewa_w[k * hw + idx];
                    let s_val = src_buf[ch * hw + sy * ep.w + sx];
                    if (ep.mode == 3u) {
                        acc = acc + (wk * wk) * (s_val * s_val);
                    } else {
                        acc = acc + wk * s_val;
                    }
                    k = k + 1u;
                }
            }
            let off = ch * hw + idx;
            if (ep.mode == 3u) {
                dst_buf[off] = max(1.0 + aux_diag[off] * aux_diag[off] * acc, 1.0);
            } else {
                dst_buf[off] = acc;
            }
        }
        return;
    }

    // mode == 1: exact gather-form adjoint L_G^T (zero atomics)
    let x_i = i32(gid.x);
    let y_i = i32(gid.y);
    let is_interior = (x_i > 0) && (x_i < i32(ep.w) - 1) && (y_i > 0) && (y_i < i32(ep.h) - 1);
    let y_lo = max(0, y_i - r);
    let y_hi = min(i32(ep.h) - 1, y_i + r);
    let x_lo = max(0, x_i - r);
    let x_hi = min(i32(ep.w) - 1, x_i + r);

    if (is_interior) {
        // An interior pixel (x_i, y_i) is ONLY hit by stencil offsets (dx = x_i - nx, dy = y_i - ny)
        // with no clamping ambiguity -> O((2r+1)^2) instead of O((2r+1)^4).
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            var acc: f32 = 0.0;
            for (var ny: i32 = y_lo; ny <= y_hi; ny = ny + 1) {
                let dy = y_i - ny;
                let ky = u32(dy + r);
                for (var nx: i32 = x_lo; nx <= x_hi; nx = nx + 1) {
                    let dx = x_i - nx;
                    let k = ky * k_side + u32(dx + r);
                    let n_idx = u32(ny) * ep.w + u32(nx);
                    acc = acc + ewa_w[k * hw + n_idx] * src_buf[ch * hw + n_idx];
                }
            }
            dst_buf[ch * hw + idx] = acc;
        }
    } else {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            var acc: f32 = 0.0;
            for (var ny: i32 = y_lo; ny <= y_hi; ny = ny + 1) {
                for (var nx: i32 = x_lo; nx <= x_hi; nx = nx + 1) {
                    let n_idx = u32(ny) * ep.w + u32(nx);
                    let src_v = src_buf[ch * hw + n_idx];
                    var k: u32 = 0u;
                    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
                        let sy = clamp(ny + dy, 0, i32(ep.h) - 1);
                        for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
                            let sx = clamp(nx + dx, 0, i32(ep.w) - 1);
                            if (sx == x_i && sy == y_i) {
                                acc = acc + ewa_w[k * hw + n_idx] * src_v;
                            }
                            k = k + 1u;
                        }
                    }
                }
            }
            dst_buf[ch * hw + idx] = acc;
        }
    }
}

// ============================================================================
// Pass E: Compute Observation Weight `m_sqrt` and Tangent Jacobian `jac_u`
// ============================================================================
struct ObsWeightParams {
    hw: u32,
    flags: u32, // bit0: linear_hdr_tangent, bit1: fisher_exposure_norm, bit2: retract_only
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> owp: ObsWeightParams;
@group(0) @binding(1) var<storage, read> ow_u_state: array<f32>;
@group(0) @binding(2) var<storage, read> ow_l_obs: array<f32>;
@group(0) @binding(3) var<storage, read> ow_gate_pack: array<f32>; // [6HW] unlocked_f, [7HW] lam_ratio
@group(0) @binding(4) var<storage, read> ow_flags: array<u32>;
@group(0) @binding(5) var<storage, read_write> ow_m_sqrt: array<f32>;
@group(0) @binding(6) var<storage, read_write> ow_jac_u: array<f32>;
@group(0) @binding(7) var<storage, read_write> ow_g_term: array<f32>; // (m_sqrt * jac)^2

@compute @workgroup_size(256, 1, 1)
fn compute_obs_weights_gpu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = 3u * owp.hw;
    if (i >= n) {
        return;
    }
    let pix = i % owp.hw;
    let unlocked = ow_gate_pack[6u * owp.hw + pix];
    let lr = max(ow_gate_pack[7u * owp.hw + pix], 0.0);
    var base_m = sqrt(lr);
    if ((owp.flags & 4u) != 0u) {
        let flg = ow_flags[pix];
        if ((flg & 3u) != 3u) {
            base_m = 0.0;
        }
    }

    let linear_tan = (owp.flags & 1u) != 0u;
    let fisher_norm = (owp.flags & 2u) != 0u;
    var jac: f32 = 1.0;
    var m_s: f32 = base_m;
    if (linear_tan) {
        let max_u = select(6.0, 10.0, fisher_norm);
        jac = exp(min(abs(ow_u_state[i]), max_u));
        if (fisher_norm) {
            m_s = base_m / (1.0 + abs(ow_l_obs[i]));
        }
    }
    ow_m_sqrt[i] = m_s;
    ow_jac_u[i] = jac * unlocked;
    let mj = m_s * jac;
    ow_g_term[i] = mj * mj;
}

// ============================================================================
// Pass F: Zero-Sync GPU PCG Dot-Product Reduction + Scalar Step + Vector Update
// ============================================================================
struct PcgParams {
    n: u32,
    num_wg: u32,
    op_mode: u32,
    // dot_partial: 0=dot(a,b); finalize: slot index in scalars[0..8]
    // scalar_step: 0=init(b_norm2->tol2*b_norm2), 1=compute alpha=rz/pap, 2=compute beta=rz_new/rz & rz=rz_new
    // vec_update: 0: z = r / s_diag; 1: x += alpha*p, r -= alpha*ap; 2: p = z + beta*p
    slot: u32,
    tol2: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> pcgp: PcgParams;
@group(0) @binding(1) var<storage, read> pcg_a: array<f32>;
@group(0) @binding(2) var<storage, read> pcg_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> pcg_partial: array<f32>;

var<workgroup> pw_sum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn pcg_dot_partial(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let idx = wgid.x * 256u + tid;
    var v: f32 = 0.0;
    if (idx < pcgp.n) {
        v = pcg_a[idx] * pcg_b[idx];
    }
    pw_sum[tid] = v;
    workgroupBarrier();
    var s: u32 = 128u;
    while (s > 0u) {
        if (tid < s) {
            pw_sum[tid] = pw_sum[tid] + pw_sum[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        pcg_partial[wgid.x] = pw_sum[0u];
    }
}

// scalars layout [8]:
// [0] b_norm2, [1] r_norm2, [2] rz, [3] pap, [4] rz_new, [5] alpha, [6] beta, [7] active_flag (1.0 or 0.0)
@group(0) @binding(0) var<uniform> pfp: PcgParams;
@group(0) @binding(1) var<storage, read> pf_partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> pf_scalars: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn pcg_dot_finalize() {
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < pfp.num_wg; i = i + 1u) {
        acc = acc + pf_partial[i];
    }
    pf_scalars[pfp.slot] = acc;

    if (pfp.op_mode == 1u) {
        // Init: slot 0 = b_norm2 -> mark active = 1 if b_norm2 > 1e-24
        pf_scalars[0u] = max(acc, 1e-24);
        pf_scalars[1u] = acc;
        pf_scalars[7u] = select(0.0, 1.0, acc > 1e-24);
    } else if (pfp.op_mode == 2u) {
        // After computing pap (slot 3): compute alpha
        let b2 = pf_scalars[0u];
        let r2 = pf_scalars[1u];
        let rz = pf_scalars[2u];
        let pap = acc;
        let ok = (pf_scalars[7u] > 0.5) && (r2 > pfp.tol2 * b2) && (rz > 1e-24) && (pap > 1e-24);
        pf_scalars[5u] = select(0.0, rz / max(pap, 1e-24), ok);
        pf_scalars[7u] = select(0.0, 1.0, ok);
    } else if (pfp.op_mode == 3u) {
        // After computing rz_new (slot 4): compute beta & advance rz = rz_new
        let rz = pf_scalars[2u];
        let rz_new = acc;
        let ok = (pf_scalars[7u] > 0.5) && (rz_new > 1e-24);
        pf_scalars[6u] = select(0.0, rz_new / max(rz, 1e-24), ok);
        pf_scalars[2u] = rz_new;
        pf_scalars[7u] = select(0.0, 1.0, ok);
    }
}

@group(0) @binding(0) var<uniform> pup: PcgParams;
@group(0) @binding(1) var<storage, read> pu_scalars: array<f32>;
@group(0) @binding(2) var<storage, read> pu_in_a: array<f32>;
@group(0) @binding(3) var<storage, read> pu_in_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> pu_io_a: array<f32>;
@group(0) @binding(5) var<storage, read_write> pu_io_b: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn pcg_vec_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= pup.n) {
        return;
    }
    if (pup.op_mode == 0u) {
        // Preconditioner: io_a (z) = in_a (r) / max(in_b (s_diag), 1.0)
        pu_io_a[i] = pu_in_a[i] / max(pu_in_b[i], 1.0);
    } else if (pup.op_mode == 1u) {
        // x += alpha * p; r -= alpha * ap
        let alpha = pu_scalars[5u];
        pu_io_a[i] = pu_io_a[i] + alpha * pu_in_a[i];
        pu_io_b[i] = pu_io_b[i] - alpha * pu_in_b[i];
    } else if (pup.op_mode == 2u) {
        // p = z + beta * p
        let beta = pu_scalars[6u];
        pu_io_a[i] = pu_in_a[i] + beta * pu_io_a[i];
    }
}
