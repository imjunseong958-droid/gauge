// Packs two 16-bit sRGB-encoded grey pixels (or 10-bit rounded values for `Grey10`) per u32 into a
// storage buffer, cutting PCIe readback bandwidth 4x compared to Rgba16Uint for Depth/Relative passes.

struct GreyUniforms {
    width: u32,
    height: u32,
    ten_bit: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> u: GreyUniforms;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn encode_grey(idx: u32, w: u32, total: u32, ten_bit: bool) -> u32 {
    if idx >= total {
        return 0u;
    }
    let p = vec2<i32>(i32(idx % w), i32(idx / w));
    let r = clamp(textureLoad(src, p, 0).r, 0.0, 1.0);
    let hi = 1.055 * pow(r, 1.0 / 2.4) - 0.055;
    let encoded = select(hi, r * 12.92, r <= 0.0031308);
    var g = u32(encoded * 65535.0 + 0.5);
    if ten_bit {
        g = (g * 1023u + 32767u) / 65535u;
    }
    return g & 0xffffu;
}

@compute @workgroup_size(64)
fn finish_grey16(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = u.width;
    let total = w * u.height;
    let pairs = (total + 1u) / 2u;
    if id.x >= pairs {
        return;
    }
    let ten_bit = u.ten_bit != 0u;
    let g0 = encode_grey(id.x * 2u, w, total, ten_bit);
    let g1 = encode_grey(id.x * 2u + 1u, w, total, ten_bit);
    dst[id.x] = g0 | (g1 << 16u);
}
