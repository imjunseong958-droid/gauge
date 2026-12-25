// GLINT Zero-Copy Full-AOV Conditioning Packer, SurfaceAovsOnGpu Unpacker,
// 9x9 `light_that_came`, ODE Combiners, Adelic/Radiometric Guard, and HDR Decoder.

fn is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn clean_finite(v: f32, nan_val: f32, posinf_val: f32, neginf_val: f32) -> f32 {
    let b = bitcast<u32>(v);
    if ((b & 0x7f800000u) == 0x7f800000u) {
        if ((b & 0x007fffffu) != 0u) {
            return nan_val;
        }
        return select(posinf_val, neginf_val, (b & 0x80000000u) != 0u);
    }
    return v;
}

fn encode_log_rad(x_in: f32) -> f32 {
    let x = clean_finite(x_in, 0.0, 1e4, -1e4);
    if (x == 0.0) {
        return 0.0;
    }
    let s = select(-1.0, 1.0, x > 0.0);
    return s * log(1.0 + abs(x));
}

fn decode_log_rad(u_in: f32) -> f32 {
    let u = clamp(u_in, -10.0, 10.0);
    if (u == 0.0) {
        return 0.0;
    }
    let s = select(-1.0, 1.0, u > 0.0);
    return s * (exp(abs(u)) - 1.0);
}

// ============================================================================
// Pass 1a: Pack base radiance + decomposed indirect passes + albedo + PBR
// ============================================================================
struct RadPackParams {
    w: u32,
    h: u32,
    flags: u32, // bit0: base_is_beauty, bit1: idiff, bit2: ispec, bit3: ivol, bit4: isss, bit5: albedo, bit6: pbr
    _pad: u32,
};

@group(0) @binding(0) var<uniform> rparams: RadPackParams;
@group(0) @binding(1) var tex_base: texture_2d<f32>;
@group(0) @binding(2) var tex_idiff: texture_2d<f32>;
@group(0) @binding(3) var tex_ispec: texture_2d<f32>;
@group(0) @binding(4) var tex_ivol: texture_2d<f32>;
@group(0) @binding(5) var tex_isss: texture_2d<f32>;
@group(0) @binding(6) var tex_albedo: texture_2d<f32>;
@group(0) @binding(7) var tex_pbr: texture_2d<f32>;
@group(0) @binding(8) var<storage, read_write> cand_buf: array<f32>;
@group(0) @binding(9) var<storage, read_write> ind_delta_buf: array<f32>;
@group(0) @binding(10) var<storage, read_write> sent_buf: array<f32>;
@group(0) @binding(11) var<storage, read_write> cond_buf: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn pack_radiance_and_surface(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rparams.w || gid.y >= rparams.h) {
        return;
    }
    let hw = rparams.w * rparams.h;
    let idx = gid.y * rparams.w + gid.x;
    let p = vec2<i32>(i32(gid.x), i32(gid.y));

    for (var ch: u32 = 0u; ch < 35u; ch = ch + 1u) {
        cond_buf[ch * hw + idx] = 0.0;
    }

    let base_px = textureLoad(tex_base, p, 0);
    let direct = vec3<f32>(
        clean_finite(base_px.r, 0.0, 1e4, 0.0),
        clean_finite(base_px.g, 0.0, 1e4, 0.0),
        clean_finite(base_px.b, 0.0, 1e4, 0.0),
    );

    var ind_delta = vec3<f32>(0.0);
    var sent = vec3<f32>(0.0);
    let has_idiff = (rparams.flags & 2u) != 0u;
    let has_ispec = (rparams.flags & 4u) != 0u;
    let has_ivol = (rparams.flags & 8u) != 0u;
    let has_isss = (rparams.flags & 16u) != 0u;
    let has_any_ind = has_idiff || has_ispec || has_ivol || has_isss;

    if (has_idiff) {
        let px = textureLoad(tex_idiff, p, 0);
        cond_buf[3u * hw + idx] = encode_log_rad(px.r);
        cond_buf[4u * hw + idx] = encode_log_rad(px.g);
        cond_buf[5u * hw + idx] = encode_log_rad(px.b);
        ind_delta = ind_delta + vec3<f32>(
            clean_finite(px.r, 0.0, 1e4, -1e4),
            clean_finite(px.g, 0.0, 1e4, -1e4),
            clean_finite(px.b, 0.0, 1e4, -1e4),
        );
        sent = sent + vec3<f32>(
            clean_finite(px.r, 0.0, 1e4, 0.0),
            clean_finite(px.g, 0.0, 1e4, 0.0),
            clean_finite(px.b, 0.0, 1e4, 0.0),
        );
    }
    if (has_ispec) {
        let px = textureLoad(tex_ispec, p, 0);
        cond_buf[6u * hw + idx] = encode_log_rad(px.r);
        cond_buf[7u * hw + idx] = encode_log_rad(px.g);
        cond_buf[8u * hw + idx] = encode_log_rad(px.b);
        ind_delta = ind_delta + vec3<f32>(
            clean_finite(px.r, 0.0, 1e4, -1e4),
            clean_finite(px.g, 0.0, 1e4, -1e4),
            clean_finite(px.b, 0.0, 1e4, -1e4),
        );
    }
    if (has_ivol) {
        let px = textureLoad(tex_ivol, p, 0);
        cond_buf[9u * hw + idx] = encode_log_rad(px.r);
        cond_buf[10u * hw + idx] = encode_log_rad(px.g);
        cond_buf[11u * hw + idx] = encode_log_rad(px.b);
        ind_delta = ind_delta + vec3<f32>(
            clean_finite(px.r, 0.0, 1e4, -1e4),
            clean_finite(px.g, 0.0, 1e4, -1e4),
            clean_finite(px.b, 0.0, 1e4, -1e4),
        );
    }
    if (has_isss) {
        let px = textureLoad(tex_isss, p, 0);
        cond_buf[12u * hw + idx] = encode_log_rad(px.r);
        cond_buf[13u * hw + idx] = encode_log_rad(px.g);
        cond_buf[14u * hw + idx] = encode_log_rad(px.b);
        ind_delta = ind_delta + vec3<f32>(
            clean_finite(px.r, 0.0, 1e4, -1e4),
            clean_finite(px.g, 0.0, 1e4, -1e4),
            clean_finite(px.b, 0.0, 1e4, -1e4),
        );
        sent = sent + vec3<f32>(
            clean_finite(px.r, 0.0, 1e4, 0.0),
            clean_finite(px.g, 0.0, 1e4, 0.0),
            clean_finite(px.b, 0.0, 1e4, 0.0),
        );
    }

    let base_is_beauty = (rparams.flags & 1u) != 0u;
    let cand = select(direct, direct + ind_delta, has_any_ind && !base_is_beauty);
    cand_buf[idx] = cand.r;
    cand_buf[hw + idx] = cand.g;
    cand_buf[2u * hw + idx] = cand.b;

    ind_delta_buf[idx] = ind_delta.r;
    ind_delta_buf[hw + idx] = ind_delta.g;
    ind_delta_buf[2u * hw + idx] = ind_delta.b;

    sent_buf[idx] = sent.r;
    sent_buf[hw + idx] = sent.g;
    sent_buf[2u * hw + idx] = sent.b;

    // [19..23] PBR (roughness, metallic, ao, log1p(emission))
    if ((rparams.flags & 64u) != 0u) {
        let pbr = textureLoad(tex_pbr, p, 0);
        cond_buf[19u * hw + idx] = clean_finite(pbr.r, 0.0, 1e4, -1e4);
        cond_buf[20u * hw + idx] = clean_finite(pbr.g, 0.0, 1e4, -1e4);
        cond_buf[21u * hw + idx] = clean_finite(pbr.b, 0.0, 1e4, -1e4);
        let em = clamp(clean_finite(pbr.a, 0.0, 1e4, 0.0), 0.0, 1e4);
        cond_buf[22u * hw + idx] = log(1.0 + em);
    }

    // [29..32] albedo (default white = 1.0)
    if ((rparams.flags & 32u) != 0u) {
        let alb = textureLoad(tex_albedo, p, 0);
        cond_buf[29u * hw + idx] = clamp(clean_finite(alb.r, 0.0, 1.0, 0.0), 0.0, 1.0);
        cond_buf[30u * hw + idx] = clamp(clean_finite(alb.g, 0.0, 1.0, 0.0), 0.0, 1.0);
        cond_buf[31u * hw + idx] = clamp(clean_finite(alb.b, 0.0, 1.0, 0.0), 0.0, 1.0);
    } else {
        cond_buf[29u * hw + idx] = 1.0;
        cond_buf[30u * hw + idx] = 1.0;
        cond_buf[31u * hw + idx] = 1.0;
    }
}

// ============================================================================
// Pass 1b: 9x9 avg_pool2d `light_that_came` -> cond_buf[32..35]
// ============================================================================
struct LightCameParams {
    w: u32,
    h: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> lcp: LightCameParams;
@group(0) @binding(1) var<storage, read> sent_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> cond_lc: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn light_that_came_9x9(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= lcp.w || gid.y >= lcp.h) {
        return;
    }
    let hw = lcp.w * lcp.h;
    let idx = gid.y * lcp.w + gid.x;
    let x0 = max(i32(gid.x) - 4, 0);
    let x1 = min(i32(gid.x) + 4, i32(lcp.w) - 1);
    let y0 = max(i32(gid.y) - 4, 0);
    let y1 = min(i32(gid.y) + 4, i32(lcp.h) - 1);

    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        let s_off = ch * hw;
        let a_off = (29u + ch) * hw;
        var sum_s: f32 = 0.0;
        var sum_a: f32 = 0.0;
        for (var sy: i32 = y0; sy <= y1; sy = sy + 1) {
            let row = u32(sy) * lcp.w;
            for (var sx: i32 = x0; sx <= x1; sx = sx + 1) {
                let p_idx = row + u32(sx);
                sum_s = sum_s + max(clean_finite(sent_in[s_off + p_idx], 0.0, 1e4, 0.0), 0.0);
                sum_a = sum_a + cond_lc[a_off + p_idx];
            }
        }
        let around_s = sum_s / 81.0;
        let around_a = sum_a / 81.0;
        let near = around_s / (around_a + 1e-4);
        let s_cur = max(clean_finite(sent_in[s_off + idx], 0.0, 1e4, 0.0), 0.0);
        let a_cur = cond_lc[a_off + idx];
        let came = (s_cur + 0.02 * near) / (a_cur + 0.02);
        cond_lc[(32u + ch) * hw + idx] = log(1.0 + max(came, 0.0));
    }
}

// ============================================================================
// Pass 1c: Unpack one horizontal band of `SurfaceAovsOnGpu` (16 u32 words/px)
// ============================================================================
struct SurfaceBandParams {
    w: u32,
    h: u32,
    y0: u32,
    rows: u32,
};

@group(0) @binding(0) var<uniform> sbp: SurfaceBandParams;
@group(0) @binding(1) var<storage, read> band_aovs: array<u32>;
@group(0) @binding(2) var<storage, read_write> sb_depth: array<f32>;
@group(0) @binding(3) var<storage, read_write> sb_cond: array<f32>;
@group(0) @binding(4) var<storage, read_write> sb_motion: array<f32>;
@group(0) @binding(5) var<storage, read_write> sb_canon: array<f32>;
@group(0) @binding(6) var<storage, read_write> sb_entity: array<u32>;

const VIS_EMPTY: u32 = 0xffffffffu;
const QNAN_BITS: u32 = 0x7fc00000u;

@compute @workgroup_size(16, 16, 1)
fn unpack_surface_aovs_band(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sbp.w || gid.y >= sbp.rows) {
        return;
    }
    let y = sbp.y0 + gid.y;
    if (y >= sbp.h) {
        return;
    }
    let hw = sbp.w * sbp.h;
    let idx = y * sbp.w + gid.x;
    let base = (gid.y * sbp.w + gid.x) * 16u;
    let ent = band_aovs[base + 12u];
    let flags = band_aovs[base + 14u];
    let qnan = bitcast<f32>(QNAN_BITS);

    if (ent == VIS_EMPTY) {
        sb_depth[idx] = 0.0;
        sb_cond[15u * hw + idx] = 0.0;
        sb_cond[16u * hw + idx] = 0.0;
        sb_cond[17u * hw + idx] = 0.0;
        sb_cond[18u * hw + idx] = 0.0;
        sb_motion[idx] = 0.0;
        sb_motion[hw + idx] = 0.0;
        sb_canon[idx] = qnan;
        sb_canon[hw + idx] = qnan;
        sb_canon[2u * hw + idx] = qnan;
        sb_entity[idx] = 0u;
        return;
    }

    let d_raw = bitcast<f32>(band_aovs[base]);
    let d_ok = is_finite_f32(d_raw) && d_raw > 0.0;
    let d_clean = select(0.0, clamp(d_raw, 0.0, 1e4), d_ok);
    sb_depth[idx] = select(0.0, d_raw, d_ok);
    sb_cond[18u * hw + idx] = log(1.0 + d_clean);

    sb_cond[15u * hw + idx] = clean_finite(bitcast<f32>(band_aovs[base + 1u]), 0.0, 0.0, 0.0);
    sb_cond[16u * hw + idx] = clean_finite(bitcast<f32>(band_aovs[base + 2u]), 0.0, 0.0, 0.0);
    sb_cond[17u * hw + idx] = clean_finite(bitcast<f32>(band_aovs[base + 3u]), 0.0, 0.0, 0.0);

    if ((flags & 256u) != 0u) {
        sb_motion[idx] = clean_finite(bitcast<f32>(band_aovs[base + 4u]), 0.0, 0.0, 0.0);
        sb_motion[hw + idx] = clean_finite(bitcast<f32>(band_aovs[base + 5u]), 0.0, 0.0, 0.0);
    } else {
        sb_motion[idx] = 0.0;
        sb_motion[hw + idx] = 0.0;
    }

    if ((flags & 512u) != 0u) {
        sb_canon[idx] = bitcast<f32>(band_aovs[base + 9u]);
        sb_canon[hw + idx] = bitcast<f32>(band_aovs[base + 10u]);
        sb_canon[2u * hw + idx] = bitcast<f32>(band_aovs[base + 11u]);
    } else {
        sb_canon[idx] = qnan;
        sb_canon[hw + idx] = qnan;
        sb_canon[2u * hw + idx] = qnan;
    }

    sb_entity[idx] = ent + 1u;
}

// ============================================================================
// Pass 1d: Pack explicit geometry & observation textures
// ============================================================================
struct GeomObsParams {
    w: u32,
    h: u32,
    flags: u32,
    // bit0: depth_tex, bit1: nrm_tex, bit2: motion_tex, bit3: disocc_tex,
    // bit4: footage_rgb, bit5: footage_alpha, bit6: prec, bit7: aniso,
    // bit8: canon_tex, bit9: ids_tex, bit10: has_surface_aovs, bit11: has_entity_slice
    _pad: u32,
};

@group(0) @binding(0) var<uniform> gop: GeomObsParams;
@group(0) @binding(1) var tex_depth: texture_2d<f32>;
@group(0) @binding(2) var tex_normals: texture_2d<f32>;
@group(0) @binding(3) var tex_motion: texture_2d<f32>;
@group(0) @binding(4) var tex_disocc: texture_2d<f32>;
@group(0) @binding(5) var tex_footage_rgb: texture_2d<f32>;
@group(0) @binding(6) var tex_footage_alpha: texture_2d<f32>;
@group(0) @binding(7) var tex_prec: texture_2d<f32>;
@group(0) @binding(8) var tex_aniso: texture_2d<f32>;
@group(0) @binding(9) var tex_canon: texture_2d<f32>;
@group(0) @binding(10) var tex_ids: texture_2d<f32>;
@group(0) @binding(11) var<storage, read_write> go_depth: array<f32>;
@group(0) @binding(12) var<storage, read_write> go_motion: array<f32>;
@group(0) @binding(13) var<storage, read_write> go_disocc: array<f32>;
@group(0) @binding(14) var<storage, read_write> go_obs_pack: array<f32>; // [0..3HW] footage, [3HW..4HW] f_alpha, [4HW..5HW] prec, [5HW..8HW] aniso
@group(0) @binding(15) var<storage, read_write> go_canon: array<f32>;
@group(0) @binding(16) var<storage, read_write> go_entity: array<u32>;
@group(0) @binding(17) var<storage, read_write> go_cond: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn pack_geom_and_obs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= gop.w || gid.y >= gop.h) {
        return;
    }
    let hw = gop.w * gop.h;
    let idx = gid.y * gop.w + gid.x;
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    let has_surf = (gop.flags & 1024u) != 0u;
    let qnan = bitcast<f32>(QNAN_BITS);

    if ((gop.flags & 1u) != 0u) {
        let d_raw = textureLoad(tex_depth, p, 0).r;
        let d_ok = is_finite_f32(d_raw) && d_raw > 0.0;
        let d_clean = select(0.0, clamp(d_raw, 0.0, 1e4), d_ok);
        go_depth[idx] = d_raw;
        go_cond[18u * hw + idx] = log(1.0 + d_clean);
    } else if (!has_surf) {
        go_depth[idx] = 0.0;
    }

    if ((gop.flags & 2u) != 0u) {
        let nrm = textureLoad(tex_normals, p, 0);
        go_cond[15u * hw + idx] = clean_finite(nrm.x, 0.0, 3.4e38, -3.4e38);
        go_cond[16u * hw + idx] = clean_finite(nrm.y, 0.0, 3.4e38, -3.4e38);
        go_cond[17u * hw + idx] = clean_finite(nrm.z, 0.0, 3.4e38, -3.4e38);
    }

    if ((gop.flags & 4u) != 0u) {
        let m = textureLoad(tex_motion, p, 0);
        go_motion[idx] = clean_finite(m.x, 0.0, 0.0, 0.0);
        go_motion[hw + idx] = clean_finite(m.y, 0.0, 0.0, 0.0);
    } else if (!has_surf) {
        go_motion[idx] = 0.0;
        go_motion[hw + idx] = 0.0;
    }

    if ((gop.flags & 8u) != 0u) {
        let d = textureLoad(tex_disocc, p, 0).r;
        let d_clamped = clamp(clean_finite(d, 0.0, 1.0, 0.0), 0.0, 1.0);
        go_disocc[idx] = d;
        go_cond[23u * hw + idx] = d_clamped;
    } else {
        go_disocc[idx] = 0.0;
        go_cond[23u * hw + idx] = 0.0;
    }

    if ((gop.flags & 16u) != 0u) {
        let f = textureLoad(tex_footage_rgb, p, 0);
        go_obs_pack[idx] = clean_finite(f.r, 0.0, 1e4, 0.0);
        go_obs_pack[hw + idx] = clean_finite(f.g, 0.0, 1e4, 0.0);
        go_obs_pack[2u * hw + idx] = clean_finite(f.b, 0.0, 1e4, 0.0);
    } else {
        go_obs_pack[idx] = 0.0;
        go_obs_pack[hw + idx] = 0.0;
        go_obs_pack[2u * hw + idx] = 0.0;
    }

    if ((gop.flags & 32u) != 0u) {
        let fa = textureLoad(tex_footage_alpha, p, 0).r;
        go_obs_pack[3u * hw + idx] = clamp(clean_finite(fa, 0.0, 1.0, 0.0), 0.0, 1.0);
    } else {
        go_obs_pack[3u * hw + idx] = 1.0;
    }

    if ((gop.flags & 64u) != 0u) {
        let pr = textureLoad(tex_prec, p, 0).r;
        go_obs_pack[4u * hw + idx] = max(clean_finite(pr, 0.0, 1e6, 0.0), 0.0);
    } else {
        go_obs_pack[4u * hw + idx] = 0.0;
    }

    if ((gop.flags & 128u) != 0u) {
        let an = textureLoad(tex_aniso, p, 0);
        go_obs_pack[5u * hw + idx] = an.r;
        go_obs_pack[6u * hw + idx] = an.g;
        go_obs_pack[7u * hw + idx] = an.b;
    } else {
        go_obs_pack[5u * hw + idx] = 1.0;
        go_obs_pack[6u * hw + idx] = 0.0;
        go_obs_pack[7u * hw + idx] = 1.0;
    }

    if ((gop.flags & 256u) != 0u) {
        let c = textureLoad(tex_canon, p, 0);
        go_canon[idx] = c.x;
        go_canon[hw + idx] = c.y;
        go_canon[2u * hw + idx] = c.z;
    } else if (!has_surf) {
        go_canon[idx] = qnan;
        go_canon[hw + idx] = qnan;
        go_canon[2u * hw + idx] = qnan;
    }

    if ((gop.flags & 512u) != 0u && (gop.flags & 2048u) == 0u && !has_surf) {
        let idv = textureLoad(tex_ids, p, 0).r;
        go_entity[idx] = u32(max(clean_finite(idv, 0.0, 0.0, 0.0), 0.0) + 0.5);
    } else if (!has_surf && (gop.flags & 2048u) == 0u) {
        go_entity[idx] = 0u;
    }
}

// ============================================================================
// Elementwise ODE / Surface-Light / Retract Combiner (strictly f32 buffers)
// ============================================================================
struct CombineParams {
    hw: u32,
    surface_light: u32,
    mode_flag: u32,
    // 0: 6ch->3ch surface_light combine
    // 1: vel = (x0 + change - x_cur) * a
    // 2: a * buf_a + b * buf_b + c * buf_c
    // 6: decode_log_rad(buf_a) -> buf_out
    // 7: gn_retract_step: clamp(buf_a + clamp(a * buf_b, -1.5, 1.5), -10.0, 10.0)
    _pad: u32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
};

@group(0) @binding(0) var<uniform> cparams: CombineParams;
@group(0) @binding(1) var<storage, read> buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read> buf_c: array<f32>;
@group(0) @binding(4) var<storage, read_write> buf_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn combine_surface_and_ode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = 3u * cparams.hw;
    if (i >= n) {
        return;
    }
    if (cparams.mode_flag == 0u) {
        if (cparams.surface_light != 0u) {
            let surf_delta = clamp(buf_a[i], -10.0, 20.0);
            let rest_delta = buf_a[n + i];
            let base_log = buf_b[i];
            let sent = (exp(buf_b[3u * cparams.hw + i]) - 1.0)
                + (exp(buf_b[12u * cparams.hw + i]) - 1.0);
            let albedo = buf_b[29u * cparams.hw + i];
            let share = clamp((albedo + sent) * exp(-abs(base_log)), 0.0, 1.0);
            let on_surf = log(1.0 + share * (exp(surf_delta) - 1.0));
            buf_out[i] = rest_delta + on_surf;
        } else {
            buf_out[i] = buf_a[i];
        }
    } else if (cparams.mode_flag == 1u) {
        let x1_hat = buf_a[i] + buf_b[i];
        buf_out[i] = (x1_hat - buf_c[i]) * cparams.a;
    } else if (cparams.mode_flag == 2u) {
        buf_out[i] = cparams.a * buf_a[i] + cparams.b * buf_b[i] + cparams.c * buf_c[i];
    } else if (cparams.mode_flag == 6u) {
        buf_out[i] = decode_log_rad(buf_a[i]);
    } else if (cparams.mode_flag == 7u) {
        let du = clamp(cparams.a * buf_b[i], -1.5, 1.5);
        buf_out[i] = clamp(buf_a[i] + du, -10.0, 10.0);
    } else if (cparams.mode_flag == 8u) {
        buf_out[i] = max(cparams.a * buf_a[i] + cparams.b * buf_b[i] + cparams.c * buf_c[i], 0.0);
    } else if (cparams.mode_flag == 9u) {
        buf_out[i] = abs(decode_log_rad(buf_a[i]));
    } else if (cparams.mode_flag == 10u) {
        buf_out[i] = max(decode_log_rad(buf_a[i]), 0.0);
    }
}

// ============================================================================
// Typed u32-Flag Mask / Trust-Scale / Guard-Clear Helper (FTZ-safe)
// ============================================================================
struct MaskTrustParams {
    hw: u32,
    total_n: u32,
    op_mode: u32,
    // 0: mask unlocked (bit2==0) & !nothing (bit3==0) on [3*HW]
    // 1: mask !nothing (bit3==0) only on [3*HW]
    // 2: apply_trust: out = x0 + (x - x0) * scale using u_flags[2]=open_cnt
    // 3: zero_if_guard_tripped on [total_n] using u_flags[0] != 0u
    // 4: select_b_if_guard_tripped: out = select(mt_a[i], mt_b[i], u_flags[0] != 0u)
    has_depth: u32,
    walled: f32,
    open_sky: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> mtp: MaskTrustParams;
@group(0) @binding(1) var<storage, read> mt_a: array<f32>;
@group(0) @binding(2) var<storage, read> mt_b: array<f32>;
@group(0) @binding(3) var<storage, read> mt_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> mt_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn apply_mask_trust_guard(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= mtp.total_n) {
        return;
    }
    if (mtp.op_mode == 3u) {
        let tripped = mt_u32[0u] != 0u;
        mt_out[i] = select(mt_a[i], 0.0, tripped);
        return;
    }
    if (mtp.op_mode == 4u) {
        let tripped = mt_u32[0u] != 0u;
        mt_out[i] = select(mt_a[i], mt_b[i], tripped);
        return;
    }
    if (mtp.op_mode == 2u) {
        var scale = mtp.walled;
        if (mtp.has_depth != 0u) {
            let share = f32(mt_u32[2u]) / f32(max(mtp.hw, 1u));
            scale = mtp.walled + (mtp.open_sky - mtp.walled) * share;
        }
        mt_out[i] = mt_b[i] + (mt_a[i] - mt_b[i]) * scale;
        return;
    }
    let pix = i % mtp.hw;
    let flg = mt_u32[pix];
    let not_nothing = (flg & 8u) == 0u;
    if (mtp.op_mode == 0u) {
        let unlocked = (flg & 4u) == 0u;
        mt_out[i] = select(0.0, mt_a[i], unlocked && not_nothing);
    } else {
        mt_out[i] = select(0.0, mt_a[i], not_nothing);
    }
}

// ============================================================================
// Tier-2 GLINT Adelic / Radiometric Runtime Guard (Spec E) + HDR Decoder
// ============================================================================
struct GuardParams {
    hw: u32,
    num_wg: u32,
    has_obs_check: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> gparams: GuardParams;
@group(0) @binding(1) var<storage, read> g_x_final: array<f32>;
@group(0) @binding(2) var<storage, read> g_l_init: array<f32>;
@group(0) @binding(3) var<storage, read> g_flags: array<u32>;
@group(0) @binding(4) var<storage, read> g_l_out_low: array<f32>;
@group(0) @binding(5) var<storage, read> g_y_obs_low: array<f32>;
@group(0) @binding(6) var<storage, read> g_l_init_low: array<f32>;
// Per-workgroup partial reductions: 6 floats per workgroup:
// [0] nonfinite_flag, [1] sum_out, [2] sum_init, [3] max_init, [4] obs_sq_sum, [5] obs_cnt
// Plus slot [6] hardlock_err_max
@group(0) @binding(7) var<storage, read_write> g_partial: array<f32>;

var<workgroup> gw_nf: array<f32, 256>;
var<workgroup> gw_sout: array<f32, 256>;
var<workgroup> gw_sinit: array<f32, 256>;
var<workgroup> gw_minit: array<f32, 256>;
var<workgroup> gw_osq: array<f32, 256>;
var<workgroup> gw_ocnt: array<f32, 256>;
var<workgroup> gw_hlerr: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn adelic_guard_reduce(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = 3u * gparams.hw;
    let tid = lid.x;
    let idx = wgid.x * 256u + tid;

    var nf: f32 = 0.0;
    var sout: f32 = 0.0;
    var sinit: f32 = 0.0;
    var minit: f32 = 0.0;
    var osq: f32 = 0.0;
    var ocnt: f32 = 0.0;
    var hlerr: f32 = 0.0;

    if (idx < n) {
        let xf = g_x_final[idx];
        let li = max(clean_finite(g_l_init[idx], 0.0, 1e4, 0.0), 0.0);
        sinit = li;
        minit = li;
        if (!is_finite_f32(xf)) {
            nf = 1.0;
        } else {
            let lo = max(decode_log_rad(xf), 0.0);
            if (!is_finite_f32(lo) || lo < 0.0) {
                nf = 1.0;
            } else {
                sout = lo;
                let pix = idx % gparams.hw;
                let flg = g_flags[pix];
                if ((flg & 4u) != 0u) {
                    let dx = abs(xf - encode_log_rad(li));
                    if (dx > 1e-6) {
                        hlerr = abs(lo - li);
                    }
                }
                if (gparams.has_obs_check != 0u && (flg & 3u) == 3u) {
                    // hard_obs (bit1) && sub_nyquist (bit0)
                    let s_obs = 1.0 / (1.0 + abs(g_l_init_low[idx]));
                    let diff = s_obs * (g_l_out_low[idx] - g_y_obs_low[idx]);
                    if (is_finite_f32(diff)) {
                        osq = diff * diff;
                        ocnt = 1.0;
                    } else {
                        nf = 1.0;
                    }
                }
            }
        }
    }

    gw_nf[tid] = nf;
    gw_sout[tid] = sout;
    gw_sinit[tid] = sinit;
    gw_minit[tid] = minit;
    gw_osq[tid] = osq;
    gw_ocnt[tid] = ocnt;
    gw_hlerr[tid] = hlerr;
    workgroupBarrier();

    var s: u32 = 128u;
    while (s > 0u) {
        if (tid < s) {
            gw_nf[tid] = max(gw_nf[tid], gw_nf[tid + s]);
            gw_sout[tid] = gw_sout[tid] + gw_sout[tid + s];
            gw_sinit[tid] = gw_sinit[tid] + gw_sinit[tid + s];
            gw_minit[tid] = max(gw_minit[tid], gw_minit[tid + s]);
            gw_osq[tid] = gw_osq[tid] + gw_osq[tid + s];
            gw_ocnt[tid] = gw_ocnt[tid] + gw_ocnt[tid + s];
            gw_hlerr[tid] = max(gw_hlerr[tid], gw_hlerr[tid + s]);
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        let base = wgid.x * 7u;
        g_partial[base] = gw_nf[0u];
        g_partial[base + 1u] = gw_sout[0u];
        g_partial[base + 2u] = gw_sinit[0u];
        g_partial[base + 3u] = gw_minit[0u];
        g_partial[base + 4u] = gw_osq[0u];
        g_partial[base + 5u] = gw_ocnt[0u];
        g_partial[base + 6u] = gw_hlerr[0u];
    }
}

@group(0) @binding(0) var<uniform> gf_params: GuardParams;
@group(0) @binding(1) var<storage, read> gf_partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> gf_guard_out: array<u32>; // [0]=tripped (0|1), [1]=reason_bits

@compute @workgroup_size(1, 1, 1)
fn adelic_guard_finalize() {
    var nf: f32 = 0.0;
    var sout: f32 = 0.0;
    var sinit: f32 = 0.0;
    var minit: f32 = 0.0;
    var osq: f32 = 0.0;
    var ocnt: f32 = 0.0;
    var hlerr: f32 = 0.0;

    for (var w: u32 = 0u; w < gf_params.num_wg; w = w + 1u) {
        let base = w * 7u;
        nf = max(nf, gf_partial[base]);
        sout = sout + gf_partial[base + 1u];
        sinit = sinit + gf_partial[base + 2u];
        minit = max(minit, gf_partial[base + 3u]);
        osq = osq + gf_partial[base + 4u];
        ocnt = ocnt + gf_partial[base + 5u];
        hlerr = max(hlerr, gf_partial[base + 6u]);
    }

    let n = f32(max(3u * gf_params.hw, 1u));
    let mean_out = sout / n;
    let mean_init = sinit / n;
    var reason: u32 = 0u;

    if (nf > 0.5 || !is_finite_f32(mean_out)) {
        reason = reason | 1u;
    }
    if (hlerr > 1e-6 * (1.0 + minit)) {
        reason = reason | 2u;
    }
    if (gf_params.has_obs_check != 0u && ocnt > 0.5) {
        let rms = sqrt(osq / ocnt);
        if (!is_finite_f32(rms) || rms > 5e-2) {
            reason = reason | 4u;
        }
    }
    if (mean_out > 16.0 * max(mean_init, 1e-2)) {
        reason = reason | 8u;
    }

    gf_guard_out[0u] = select(0u, 1u, reason != 0u);
    gf_guard_out[1u] = reason;
}

// ============================================================================
// Final HDR Decode (preserving alpha, exact hard_lock, and Adelic guard fallback)
// ============================================================================
struct DecodeParams {
    w: u32,
    h: u32,
    force_passthrough: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dparams: DecodeParams;
@group(0) @binding(1) var<storage, read> x_final: array<f32>;
@group(0) @binding(2) var<storage, read> l_init_dec: array<f32>;
@group(0) @binding(3) var<storage, read> dec_flags: array<u32>;
@group(0) @binding(4) var<storage, read> dec_guard: array<u32>;
@group(0) @binding(5) var tex_base_in: texture_2d<f32>;
@group(0) @binding(6) var tex_out_hdr: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16, 1)
fn decode_to_hdr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dparams.w || gid.y >= dparams.h) {
        return;
    }
    let hw = dparams.w * dparams.h;
    let idx = gid.y * dparams.w + gid.x;
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    let alpha = textureLoad(tex_base_in, p, 0).a;
    let use_init = (dparams.force_passthrough != 0u)
        || (dec_guard[0u] != 0u)
        || ((dec_flags[idx] & 4u) != 0u);

    var r: f32;
    var g: f32;
    var b: f32;
    if (use_init) {
        r = max(clean_finite(l_init_dec[idx], 0.0, 1e4, 0.0), 0.0);
        g = max(clean_finite(l_init_dec[hw + idx], 0.0, 1e4, 0.0), 0.0);
        b = max(clean_finite(l_init_dec[2u * hw + idx], 0.0, 1e4, 0.0), 0.0);
    } else {
        r = max(decode_log_rad(x_final[idx]), 0.0);
        g = max(decode_log_rad(x_final[hw + idx]), 0.0);
        b = max(decode_log_rad(x_final[2u * hw + idx]), 0.0);
    }
    textureStore(tex_out_hdr, p, vec4<f32>(r, g, b, alpha));
}
