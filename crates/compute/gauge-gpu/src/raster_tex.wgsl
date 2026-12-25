// How a part's pictures are read by the passes of the 3D mesh rasterizer: mipmapped RGBA8 levels
// packed in one buffer, which a module that takes this in binds as `raster_tex`. Level `k`'s
// `[offset, width, height, levels after it]` are its words `4k..4k+4` (the last read on a
// picture's first level only); its texels follow at `offset`, row by row, red in the low byte.

// Degree-5 minimax polynomial for IEC 61966-2-1 sRGB u8 -> linear f32.
// Max error across all 256 u8 levels is 5.28e-5 (~0.013/255), avoiding both per-texel `pow()`
// FP64 promotions under OpenCL GAUGE_EXACT and 1 KB private-array VGPR spilling on Wave64 GPUs.
fn raster_srgb1(u8_val: u32) -> f32 {
    if u8_val >= 255u {
        return 1.0;
    }
    let c = f32(u8_val) * (1.0 / 255.0);
    if c <= 0.04045 {
        return c * (1.0 / 12.92);
    }
    return ((((0.05407845 * c - 0.22468241) * c + 0.59403116) * c + 0.54689738) * c + 0.02860450) * c + 0.00110084;
}

fn raster_decode_texel(packed: u32) -> vec3<f32> {
    return vec3(
        raster_srgb1(packed & 255u),
        raster_srgb1((packed >> 8u) & 255u),
        raster_srgb1((packed >> 16u) & 255u),
    );
}

fn raster_wrap(at: i32, size: i32, mode: u32) -> i32 {
    if mode == 2u {
        return clamp(at, 0, size - 1);
    }
    if mode == 1u {
        let twice_sz = size * 2;
        var t = at % twice_sz;
        if t < 0 {
            t += twice_sz;
        }
        return select(twice_sz - 1 - t, t, t < size);
    }
    var r = at % size;
    if r < 0 {
        r += size;
    }
    return r;
}

fn raster_sample_level(entry: u32, u_coord: f32, v_coord: f32, wrap_u: u32, wrap_v: u32) -> vec3<f32> {
    let off = raster_tex[entry * 4u];
    let w = i32(raster_tex[entry * 4u + 1u]);
    let h = i32(raster_tex[entry * 4u + 2u]);
    let x = u_coord * f32(w) - 0.5;
    let y = v_coord * f32(h) - 0.5;
    let fl_x = floor(x);
    let fl_y = floor(y);
    let rs = x - fl_x;
    let bs = y - fl_y;
    let left = i32(fl_x);
    let top = i32(fl_y);
    let c0 = raster_wrap(left, w, wrap_u);
    let c1 = raster_wrap(left + 1, w, wrap_u);
    let r0 = raster_wrap(top, h, wrap_v);
    let r1 = raster_wrap(top + 1, h, wrap_v);
    let a = raster_decode_texel(raster_tex[off + u32(r0 * w + c0)]);
    let b = raster_decode_texel(raster_tex[off + u32(r0 * w + c1)]);
    let c = raster_decode_texel(raster_tex[off + u32(r1 * w + c0)]);
    let d = raster_decode_texel(raster_tex[off + u32(r1 * w + c1)]);
    let upper = a + (b - a) * rs;
    let lower = c + (d - c) * rs;
    return upper + (lower - upper) * bs;
}

fn raster_sample_tex(first_level: u32, uv: vec2<f32>, lod_in: f32, wrap_bits: u32) -> vec3<f32> {
    let max_lvl = raster_tex[first_level * 4u + 3u];
    let lod = select(0.0, clamp(lod_in, 0.0, f32(max_lvl)), lod_in >= 0.0);
    let finer = min(u32(floor(lod)), max_lvl);
    let share = lod - f32(finer);
    let wrap_u = wrap_bits & 3u;
    let wrap_v = (wrap_bits >> 2u) & 3u;
    let fine = raster_sample_level(first_level + finer, uv.x, uv.y, wrap_u, wrap_v);
    if !(share > 0.0) || finer >= max_lvl {
        return fine;
    }
    let coarse = raster_sample_level(first_level + finer + 1u, uv.x, uv.y, wrap_u, wrap_v);
    return fine + (coarse - fine) * share;
}

// The mip level a picture is read at where its place moves by `duv_dx` and `duv_dy` across one
// output pixel: by how many of ITS texels that is, so two pictures of different sizes read at the
// same place each have their own.
fn raster_lod(first_level: u32, duv_dx: vec2<f32>, duv_dy: vec2<f32>) -> f32 {
    let tex_size = vec2<f32>(
        f32(raster_tex[first_level * 4u + 1u]),
        f32(raster_tex[first_level * 4u + 2u]),
    );
    let rho = max(length(duv_dx * tex_size), length(duv_dy * tex_size));
    return log2(max(rho, 1.0));
}

fn raster_decode_texel_linear(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 255u),
        f32((packed >> 8u) & 255u),
        f32((packed >> 16u) & 255u),
        f32((packed >> 24u) & 255u),
    ) * (1.0 / 255.0);
}

fn raster_sample_level_linear(entry: u32, u_coord: f32, v_coord: f32, wrap_u: u32, wrap_v: u32) -> vec4<f32> {
    let off = raster_tex[entry * 4u];
    let w = i32(raster_tex[entry * 4u + 1u]);
    let h = i32(raster_tex[entry * 4u + 2u]);
    let x = u_coord * f32(w) - 0.5;
    let y = v_coord * f32(h) - 0.5;
    let fl_x = floor(x);
    let fl_y = floor(y);
    let rs = x - fl_x;
    let bs = y - fl_y;
    let left = i32(fl_x);
    let top = i32(fl_y);
    let c0 = raster_wrap(left, w, wrap_u);
    let c1 = raster_wrap(left + 1, w, wrap_u);
    let r0 = raster_wrap(top, h, wrap_v);
    let r1 = raster_wrap(top + 1, h, wrap_v);
    let a = raster_decode_texel_linear(raster_tex[off + u32(r0 * w + c0)]);
    let b = raster_decode_texel_linear(raster_tex[off + u32(r0 * w + c1)]);
    let c = raster_decode_texel_linear(raster_tex[off + u32(r1 * w + c0)]);
    let d = raster_decode_texel_linear(raster_tex[off + u32(r1 * w + c1)]);
    let upper = a + (b - a) * rs;
    let lower = c + (d - c) * rs;
    return upper + (lower - upper) * bs;
}

fn raster_sample_tex_linear(first_level: u32, uv: vec2<f32>, lod_in: f32, wrap_bits: u32) -> vec4<f32> {
    let max_lvl = raster_tex[first_level * 4u + 3u];
    let lod = select(0.0, clamp(lod_in, 0.0, f32(max_lvl)), lod_in >= 0.0);
    let finer = min(u32(floor(lod)), max_lvl);
    let share = lod - f32(finer);
    let wrap_u = wrap_bits & 3u;
    let wrap_v = (wrap_bits >> 2u) & 3u;
    let fine = raster_sample_level_linear(first_level + finer, uv.x, uv.y, wrap_u, wrap_v);
    if !(share > 0.0) || finer >= max_lvl {
        return fine;
    }
    let coarse = raster_sample_level_linear(first_level + finer + 1u, uv.x, uv.y, wrap_u, wrap_v);
    return fine + (coarse - fine) * share;
}

fn raster_sample_level_alpha(entry: u32, u_coord: f32, v_coord: f32, wrap_u: u32, wrap_v: u32) -> f32 {
    let off = raster_tex[entry * 4u];
    let w = i32(raster_tex[entry * 4u + 1u]);
    let h = i32(raster_tex[entry * 4u + 2u]);
    let x = u_coord * f32(w) - 0.5;
    let y = v_coord * f32(h) - 0.5;
    let fl_x = floor(x);
    let fl_y = floor(y);
    let rs = x - fl_x;
    let bs = y - fl_y;
    let left = i32(fl_x);
    let top = i32(fl_y);
    let c0 = raster_wrap(left, w, wrap_u);
    let c1 = raster_wrap(left + 1, w, wrap_u);
    let r0 = raster_wrap(top, h, wrap_v);
    let r1 = raster_wrap(top + 1, h, wrap_v);
    let inv = 1.0 / 255.0;
    let a = f32((raster_tex[off + u32(r0 * w + c0)] >> 24u) & 255u) * inv;
    let b = f32((raster_tex[off + u32(r0 * w + c1)] >> 24u) & 255u) * inv;
    let c = f32((raster_tex[off + u32(r1 * w + c0)] >> 24u) & 255u) * inv;
    let d = f32((raster_tex[off + u32(r1 * w + c1)] >> 24u) & 255u) * inv;
    let upper = a + (b - a) * rs;
    let lower = c + (d - c) * rs;
    return upper + (lower - upper) * bs;
}

fn raster_sample_tex_alpha(first_level: u32, uv: vec2<f32>, lod_in: f32, wrap_bits: u32) -> f32 {
    let max_lvl = raster_tex[first_level * 4u + 3u];
    let lod = select(0.0, clamp(lod_in, 0.0, f32(max_lvl)), lod_in >= 0.0);
    let finer = min(u32(floor(lod)), max_lvl);
    let share = lod - f32(finer);
    let wrap_u = wrap_bits & 3u;
    let wrap_v = (wrap_bits >> 2u) & 3u;
    let fine = raster_sample_level_alpha(first_level + finer, uv.x, uv.y, wrap_u, wrap_v);
    if !(share > 0.0) || finer >= max_lvl {
        return fine;
    }
    let coarse = raster_sample_level_alpha(first_level + finer + 1u, uv.x, uv.y, wrap_u, wrap_v);
    return fine + (coarse - fine) * share;
}
