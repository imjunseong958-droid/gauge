// Fused linear-light OETF (sRGB / PQ / HLG / pre-encoded signal) + Y'CbCr color matrix +
// 2x2 chroma decimation directly into tightly packed 8-bit planar YUV 4:2:0 (`yuv420p`).
//
// Each invocation processes an 8x2 luma tile (four 2x2 chroma blocks):
//   - Row `y0`:     2 u32 words (8 Y samples)
//   - Row `y0 + 1`: 2 u32 words (8 Y samples, when `y0 + 1 < height`)
//   - Chroma row `ty`: 1 u32 word in U plane (4 Cb samples) and 1 u32 word in V plane (4 Cr samples)
//
// Row strides are rounded up to whole u32 words (`y_row_words = ceil(w / 4)`,
// `c_row_words = ceil(ceil(w / 2) / 4)`) so every thread writes disjoint u32 words for ANY
// width and height (including odd dimensions), while remaining 100% tight (zero row padding)
// for all widths divisible by 8 (4K, 1080p, 720p, 360p, 320x180, 160x90).

struct YuvUniforms {
    // [width, height, y_row_words, c_row_words]
    dims: vec4<u32>,
    // [u_base_word, v_base_word, transfer_mode (0=sRGB, 1=PQ, 2=HLG, 3=signal), flags]
    cfg: vec4<u32>,
    // Row 0..2 of quantized Y'CbCr matrix: dot(m.xyz, rgb') + m.w
    m_y: vec4<f32>,
    m_cb: vec4<f32>,
    m_cr: vec4<f32>,
    // BT.709 -> BT.2020 gamut matrix (used when transfer_mode is 1=PQ or 2=HLG)
    hdr_m0: vec4<f32>,
    hdr_m1: vec4<f32>,
    hdr_m2: vec4<f32>,
    // [bt2020_luma.r, bt2020_luma.g, bt2020_luma.b, hlg_scale]
    hdr_luma: vec4<f32>,
    // [hlg_gamma, 0.0, 0.0, 0.0]
    hdr_extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: YuvUniforms;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

const REFERENCE_WHITE_NITS: f32 = 203.0;

fn pq_inverse_eotf(y: f32) -> f32 {
    let p = pow(max(y, 0.0), 0.15930176);
    return pow((0.8359375 + 18.851563 * p) / (1.0 + 18.6875 * p), 78.84375);
}

fn hlg_oetf(l: f32) -> f32 {
    if l <= 1.0 / 12.0 {
        return sqrt(3.0 * max(l, 0.0));
    }
    return 0.17883277 * log(12.0 * l - 0.28466892) + 0.5599107;
}

fn desaturate_bt2020(c: vec3<f32>) -> vec3<f32> {
    let lowest = min(min(c.r, c.g), c.b);
    if lowest >= 0.0 {
        return c;
    }
    let y = dot(u.hdr_luma.xyz, c);
    if y <= 0.0 {
        return vec3(0.0);
    }
    let t = y / (y - lowest);
    return max(vec3(y) + (c - vec3(y)) * t, vec3(0.0));
}

fn encode_transfer(rgb: vec3<f32>) -> vec3<f32> {
    let mode = u.cfg.z;
    if mode == 0u {
        let c = clamp(rgb, vec3(0.0), vec3(1.0));
        let hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
        return select(hi, c * 12.92, c <= vec3(0.0031308));
    }
    if mode == 3u {
        return clamp(rgb, vec3(0.0), vec3(1.0));
    }
    let m = vec3(dot(u.hdr_m0.xyz, rgb), dot(u.hdr_m1.xyz, rgb), dot(u.hdr_m2.xyz, rgb));
    let c = desaturate_bt2020(m);
    if mode == 1u {
        let k = REFERENCE_WHITE_NITS / 10000.0;
        return clamp(
            vec3(pq_inverse_eotf(c.r * k), pq_inverse_eotf(c.g * k), pq_inverse_eotf(c.b * k)),
            vec3(0.0),
            vec3(1.0),
        );
    }
    let luma = dot(u.hdr_luma.xyz, c);
    if luma <= 0.0 {
        return vec3(0.0);
    }
    let hlg_scale = u.hdr_luma.w;
    let hlg_gamma = u.hdr_extra.x;
    let scene = pow(luma / hlg_scale, 1.0 / hlg_gamma);
    let scale = pow(scene, 1.0 - hlg_gamma) / hlg_scale;
    let e = min(c * scale, vec3(1.0));
    return clamp(vec3(hlg_oetf(e.r), hlg_oetf(e.g), hlg_oetf(e.b)), vec3(0.0), vec3(1.0));
}

fn load_encoded(x: i32, y: i32, max_x: i32, max_y: i32) -> vec3<f32> {
    let p = vec2<i32>(clamp(x, 0, max_x), clamp(y, 0, max_y));
    return encode_transfer(textureLoad(src, p, 0).rgb);
}

fn quant8(v: f32) -> u32 {
    return u32(clamp(v + 0.5, 0.0, 255.0));
}

fn luma8(rgb: vec3<f32>) -> u32 {
    return quant8(dot(u.m_y.xyz, rgb) + u.m_y.w);
}

fn cb8(rgb: vec3<f32>) -> u32 {
    return quant8(dot(u.m_cb.xyz, rgb) + u.m_cb.w);
}

fn cr8(rgb: vec3<f32>) -> u32 {
    return quant8(dot(u.m_cr.xyz, rgb) + u.m_cr.w);
}

@compute @workgroup_size(16, 8)
fn finish_yuv420(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    let y_row_words = u.dims.z;
    let c_row_words = u.dims.w;
    let ch = (h + 1u) / 2u;
    let tx = id.x;
    let ty = id.y;
    if tx >= c_row_words || ty >= ch {
        return;
    }

    let max_x = i32(w) - 1;
    let max_y = i32(h) - 1;
    let x0 = i32(tx * 8u);
    let y0 = i32(ty * 2u);
    let y1 = y0 + 1;

    // Load 8x2 tile once and apply fused OETF per pixel.
    let r00 = load_encoded(x0 + 0, y0, max_x, max_y);
    let r01 = load_encoded(x0 + 1, y0, max_x, max_y);
    let r02 = load_encoded(x0 + 2, y0, max_x, max_y);
    let r03 = load_encoded(x0 + 3, y0, max_x, max_y);
    let r04 = load_encoded(x0 + 4, y0, max_x, max_y);
    let r05 = load_encoded(x0 + 5, y0, max_x, max_y);
    let r06 = load_encoded(x0 + 6, y0, max_x, max_y);
    let r07 = load_encoded(x0 + 7, y0, max_x, max_y);

    let r10 = load_encoded(x0 + 0, y1, max_x, max_y);
    let r11 = load_encoded(x0 + 1, y1, max_x, max_y);
    let r12 = load_encoded(x0 + 2, y1, max_x, max_y);
    let r13 = load_encoded(x0 + 3, y1, max_x, max_y);
    let r14 = load_encoded(x0 + 4, y1, max_x, max_y);
    let r15 = load_encoded(x0 + 5, y1, max_x, max_y);
    let r16 = load_encoded(x0 + 6, y1, max_x, max_y);
    let r17 = load_encoded(x0 + 7, y1, max_x, max_y);

    let w0_idx = tx * 2u;
    let w1_idx = w0_idx + 1u;

    let row0_base = (ty * 2u) * y_row_words;
    let y0_w0 = luma8(r00) | (luma8(r01) << 8u) | (luma8(r02) << 16u) | (luma8(r03) << 24u);
    if w0_idx < y_row_words {
        dst[row0_base + w0_idx] = y0_w0;
    }
    if w1_idx < y_row_words {
        let y0_w1 = luma8(r04) | (luma8(r05) << 8u) | (luma8(r06) << 16u) | (luma8(r07) << 24u);
        dst[row0_base + w1_idx] = y0_w1;
    }

    if ty * 2u + 1u < h {
        let row1_base = (ty * 2u + 1u) * y_row_words;
        let y1_w0 = luma8(r10) | (luma8(r11) << 8u) | (luma8(r12) << 16u) | (luma8(r13) << 24u);
        if w0_idx < y_row_words {
            dst[row1_base + w0_idx] = y1_w0;
        }
        if w1_idx < y_row_words {
            let y1_w1 = luma8(r14) | (luma8(r15) << 8u) | (luma8(r16) << 16u) | (luma8(r17) << 24u);
            dst[row1_base + w1_idx] = y1_w1;
        }
    }

    // 2x2 chroma decimation aligned with FFmpeg swscale 4:2:0 sampling.
    let avg0 = (r00 + r01 + r10 + r11) * 0.25;
    let avg1 = (r02 + r03 + r12 + r13) * 0.25;
    let avg2 = (r04 + r05 + r14 + r15) * 0.25;
    let avg3 = (r06 + r07 + r16 + r17) * 0.25;

    let u_word = cb8(avg0) | (cb8(avg1) << 8u) | (cb8(avg2) << 16u) | (cb8(avg3) << 24u);
    let v_word = cr8(avg0) | (cr8(avg1) << 8u) | (cr8(avg2) << 16u) | (cr8(avg3) << 24u);

    let c_off = ty * c_row_words + tx;
    dst[u.cfg.x + c_off] = u_word;
    dst[u.cfg.y + c_off] = v_word;
}
