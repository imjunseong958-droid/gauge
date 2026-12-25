// GLINT unified Conv2d (3x3 replicate/zero pad, stride 1/2, and 1x1) + GroupNorm + SiLU + AdaGN + Upsample.

struct ConvParams {
    in_c: u32,
    out_c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    k: u32,
    stride: u32,
    replicate_pad: u32,
    w_off: u32,
    b_off: u32,
    flags: u32, // bit0: add residual from aux, bit1: apply tanh to output
};

@group(0) @binding(0) var<uniform> cp: ConvParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> aux_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn conv2d_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let oc = gid.z;
    if (ox >= cp.out_w || oy >= cp.out_h || oc >= cp.out_c) {
        return;
    }
    let hw_in = cp.in_h * cp.in_w;
    let hw_out = cp.out_h * cp.out_w;
    var acc: f32 = weights[cp.b_off + oc];

    if (cp.k == 1u && cp.stride == 1u) {
        let px = oy * cp.in_w + ox;
        let w_base = cp.w_off + oc * cp.in_c;
        for (var ic: u32 = 0u; ic < cp.in_c; ic = ic + 1u) {
            acc = acc + x_in[ic * hw_in + px] * weights[w_base + ic];
        }
    } else {
        let pad = i32(cp.k / 2u);
        let iy_base = i32(oy * cp.stride) - pad;
        let ix_base = i32(ox * cp.stride) - pad;
        let kk = cp.k * cp.k;
        let w_oc = cp.w_off + oc * cp.in_c * kk;
        for (var ky: u32 = 0u; ky < cp.k; ky = ky + 1u) {
            let iy = iy_base + i32(ky);
            let valid_y = iy >= 0 && iy < i32(cp.in_h);
            if (cp.replicate_pad == 0u && !valid_y) {
                continue;
            }
            let sy = u32(clamp(iy, 0, i32(cp.in_h) - 1));
            for (var kx: u32 = 0u; kx < cp.k; kx = kx + 1u) {
                let ix = ix_base + i32(kx);
                let valid_x = ix >= 0 && ix < i32(cp.in_w);
                if (cp.replicate_pad == 0u && !valid_x) {
                    continue;
                }
                let sx = u32(clamp(ix, 0, i32(cp.in_w) - 1));
                let px = sy * cp.in_w + sx;
                let k_idx = ky * cp.k + kx;
                for (var ic: u32 = 0u; ic < cp.in_c; ic = ic + 1u) {
                    acc = acc + x_in[ic * hw_in + px] * weights[w_oc + ic * kk + k_idx];
                }
            }
        }
    }

    let out_idx = oc * hw_out + oy * cp.out_w + ox;
    if ((cp.flags & 1u) != 0u) {
        acc = acc + aux_in[out_idx];
    }
    if ((cp.flags & 2u) != 0u) {
        acc = tanh(acc);
    }
    y_out[out_idx] = acc;
}

struct GnParams {
    channels: u32,
    groups: u32,
    hw: u32,
    w_off: u32,
    b_off: u32,
    use_ada: u32,
    use_silu: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> gp: GnParams;
@group(0) @binding(1) var<storage, read> gn_in: array<f32>;
@group(0) @binding(2) var<storage, read> gn_weights: array<f32>;
@group(0) @binding(3) var<storage, read> ada_params: array<f32>; // [2 * channels]: scale, shift
@group(0) @binding(4) var<storage, read_write> gn_out: array<f32>;

var<workgroup> wg_sum: array<f32, 256>;
var<workgroup> wg_sq: array<f32, 256>;

fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}

@compute @workgroup_size(256, 1, 1)
fn group_norm_ada(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let g = wgid.x;
    if (g >= gp.groups) {
        return;
    }
    let c_per_g = gp.channels / gp.groups;
    let c0 = g * c_per_g;
    let total = c_per_g * gp.hw;
    let tid = lid.x;

    var local_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < total) {
        let ch = c0 + i / gp.hw;
        let px = i % gp.hw;
        local_sum = local_sum + gn_in[ch * gp.hw + px];
        i = i + 256u;
    }
    wg_sum[tid] = local_sum;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = wg_sum[0] / f32(max(total, 1u));

    var local_sq: f32 = 0.0;
    i = tid;
    while (i < total) {
        let ch = c0 + i / gp.hw;
        let px = i % gp.hw;
        let d = gn_in[ch * gp.hw + px] - mean;
        local_sq = local_sq + d * d;
        i = i + 256u;
    }
    wg_sq[tid] = local_sq;
    workgroupBarrier();

    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_sq[tid] = wg_sq[tid] + wg_sq[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_std = inverseSqrt(wg_sq[0] / f32(max(total, 1u)) + 1e-5);

    i = tid;
    while (i < total) {
        let ch = c0 + i / gp.hw;
        let px = i % gp.hw;
        let idx = ch * gp.hw + px;
        var val = (gn_in[idx] - mean) * inv_std * gn_weights[gp.w_off + ch] + gn_weights[gp.b_off + ch];
        if (gp.use_ada != 0u) {
            val = val * (1.0 + ada_params[ch]) + ada_params[gp.channels + ch];
        }
        if (gp.use_silu != 0u) {
            val = silu(val);
        }
        gn_out[idx] = val;
        i = i + 256u;
    }
}

struct UpConcatParams {
    c_up: u32,
    c_skip: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    mode: u32, // 0: upsample + concat skip; 1: concat3 (x_t + cond + mem)
    c_third: u32,
};

@group(0) @binding(0) var<uniform> up: UpConcatParams;
@group(0) @binding(1) var<storage, read> src_a: array<f32>;
@group(0) @binding(2) var<storage, read> src_b: array<f32>;
@group(0) @binding(3) var<storage, read> src_c: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst_cat: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn upsample_concat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    if (ox >= up.out_w || oy >= up.out_h) {
        return;
    }
    let hw_in = up.in_h * up.in_w;
    let hw_out = up.out_h * up.out_w;
    let px_out = oy * up.out_w + ox;

    if (up.mode == 1u) {
        // Stem concat: [src_a (c_up), src_b (c_skip), src_c (c_third)]
        for (var ch: u32 = 0u; ch < up.c_up; ch = ch + 1u) {
            dst_cat[ch * hw_out + px_out] = src_a[ch * hw_out + px_out];
        }
        for (var ch: u32 = 0u; ch < up.c_skip; ch = ch + 1u) {
            var v = src_b[ch * hw_out + px_out];
            if (up.c_skip == 29u && ch >= 19u && ch < 23u) {
                v = 0.0;
            }
            dst_cat[(up.c_up + ch) * hw_out + px_out] = v;
        }
        for (var ch: u32 = 0u; ch < up.c_third; ch = ch + 1u) {
            dst_cat[(up.c_up + up.c_skip + ch) * hw_out + px_out] = src_c[ch * hw_out + px_out];
        }
        return;
    }

    let scale_y = f32(up.in_h) / f32(max(up.out_h, 1u));
    let scale_x = f32(up.in_w) / f32(max(up.out_w, 1u));
    let sy = (f32(oy) + 0.5) * scale_y - 0.5;
    let sx = (f32(ox) + 0.5) * scale_x - 0.5;

    let max_y = f32(up.in_h - 1u);
    let max_x = f32(up.in_w - 1u);
    let sy_c = clamp(sy, 0.0, max_y);
    let sx_c = clamp(sx, 0.0, max_x);
    let y0 = u32(floor(sy_c));
    let x0 = u32(floor(sx_c));
    let y1 = min(y0 + 1u, up.in_h - 1u);
    let x1 = min(x0 + 1u, up.in_w - 1u);
    let wy = sy_c - f32(y0);
    let wx = sx_c - f32(x0);

    let w00 = (1.0 - wx) * (1.0 - wy);
    let w01 = wx * (1.0 - wy);
    let w10 = (1.0 - wx) * wy;
    let w11 = wx * wy;

    for (var ch: u32 = 0u; ch < up.c_up; ch = ch + 1u) {
        let off = ch * hw_in;
        let v = w00 * src_a[off + y0 * up.in_w + x0]
            + w01 * src_a[off + y0 * up.in_w + x1]
            + w10 * src_a[off + y1 * up.in_w + x0]
            + w11 * src_a[off + y1 * up.in_w + x1];
        dst_cat[ch * hw_out + px_out] = v;
    }
    for (var ch: u32 = 0u; ch < up.c_skip; ch = ch + 1u) {
        dst_cat[(up.c_up + ch) * hw_out + px_out] = src_b[ch * hw_out + px_out];
    }
}
