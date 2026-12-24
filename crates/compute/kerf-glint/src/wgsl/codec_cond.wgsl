// GLINT Zero-Copy LogRadianceCodec + 35ch physical conditioning packer + ODE combine kernels.

struct CodecParams {
    w: u32,
    h: u32,
    has_depth: u32,
    has_normals: u32,
    has_motion: u32,
    surface_light: u32,
    cond_ch: u32,
    mem_ch: u32,
};

@group(0) @binding(0) var<uniform> params: CodecParams;
@group(0) @binding(1) var tex_base: texture_2d<f32>;
@group(0) @binding(2) var tex_depth: texture_2d<f32>;
@group(0) @binding(3) var tex_normals: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> x0_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> cond_buf: array<f32>;

fn encode_log_rad(x_in: f32) -> f32 {
    let x = clamp(x_in, -1e4, 1e4);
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

@compute @workgroup_size(16, 16, 1)
fn pack_base_and_cond(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let hw = params.w * params.h;
    let idx = gid.y * params.w + gid.x;
    let p = vec2<i32>(i32(gid.x), i32(gid.y));

    let rgba = textureLoad(tex_base, p, 0);
    let r = max(rgba.r, 0.0);
    let g = max(rgba.g, 0.0);
    let b = max(rgba.b, 0.0);

    let lr = encode_log_rad(r);
    let lg = encode_log_rad(g);
    let lb = encode_log_rad(b);

    x0_buf[idx] = lr;
    x0_buf[hw + idx] = lg;
    x0_buf[2u * hw + idx] = lb;

    // Zero all 35 conditioning channels then populate available Zero-Copy GPU passes.
    for (var ch: u32 = 0u; ch < 35u; ch = ch + 1u) {
        cond_buf[ch * hw + idx] = 0.0;
    }
    // [0..3] base_log_rgb
    cond_buf[idx] = lr;
    cond_buf[hw + idx] = lg;
    cond_buf[2u * hw + idx] = lb;

    // [15..18] normals_cam
    if (params.has_normals != 0u) {
        let nrm = textureLoad(tex_normals, p, 0);
        cond_buf[15u * hw + idx] = nrm.x;
        cond_buf[16u * hw + idx] = nrm.y;
        cond_buf[17u * hw + idx] = nrm.z;
    }

    // [18..19] depth_log
    if (params.has_depth != 0u) {
        let d_raw = textureLoad(tex_depth, p, 0).r;
        let d_clean = select(0.0, clamp(d_raw, 0.0, 1e4), d_raw > 0.0 && d_raw < 1e20);
        cond_buf[18u * hw + idx] = log(1.0 + d_clean);
    }

    // [24..29] Metric-Nyquist unobserved defaults: m_obs=1, log1p(1), log1p(1), cos2t=1, sin2t=0
    let ln2 = log(2.0);
    cond_buf[24u * hw + idx] = 1.0;
    cond_buf[25u * hw + idx] = ln2;
    cond_buf[26u * hw + idx] = ln2;
    cond_buf[27u * hw + idx] = 1.0;
    cond_buf[28u * hw + idx] = 0.0;

    // [29..32] default white albedo = 1.0
    cond_buf[29u * hw + idx] = 1.0;
    cond_buf[30u * hw + idx] = 1.0;
    cond_buf[31u * hw + idx] = 1.0;
}

struct DecodeParams {
    w: u32,
    h: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dparams: DecodeParams;
@group(0) @binding(1) var<storage, read> x_final: array<f32>;
@group(0) @binding(2) var tex_base_in: texture_2d<f32>;
@group(0) @binding(3) var tex_out_hdr: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16, 1)
fn decode_to_hdr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dparams.w || gid.y >= dparams.h) {
        return;
    }
    let hw = dparams.w * dparams.h;
    let idx = gid.y * dparams.w + gid.x;
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    let alpha = textureLoad(tex_base_in, p, 0).a;
    let r = max(decode_log_rad(x_final[idx]), 0.0);
    let g = max(decode_log_rad(x_final[hw + idx]), 0.0);
    let b = max(decode_log_rad(x_final[2u * hw + idx]), 0.0);
    textureStore(tex_out_hdr, p, vec4<f32>(r, g, b, alpha));
}

struct CombineParams {
    hw: u32,
    surface_light: u32,
    mode_flag: u32,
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
        // Combine 6ch out_proj (buf_a) + cond_phys (buf_b) into 3ch raw_v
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
        // vel = (x0 + raw_v - x_cur) * inv_1_minus_t
        // buf_a = x0, buf_b = raw_v, buf_c = x_cur, cparams.a = inv_1_minus_t
        let x1_hat = buf_a[i] + buf_b[i];
        buf_out[i] = (x1_hat - buf_c[i]) * cparams.a;
    } else if (cparams.mode_flag == 2u) {
        // Linear combination: a * buf_a + b * buf_b + c * buf_c
        buf_out[i] = cparams.a * buf_a[i] + cparams.b * buf_b[i] + cparams.c * buf_c[i];
    }
}
