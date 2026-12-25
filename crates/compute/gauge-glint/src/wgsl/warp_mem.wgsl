// GLINT Causal Backward Feature Warp + Variance-Preserving Lagrangian Unit-Noise Transport.
// Reads motion_buf [2*HW] and disocc_buf [HW] (populated from SurfaceAovsOnGpu or textures)
// and honors `has_disocc` (`1 - disocc`) and `in_bounds` matching CPU `unet.rs` & PyTorch `model.py`.

struct WarpParams {
    w: u32,
    h: u32,
    channels: u32,
    has_motion: u32,
    has_disocc: u32,
    is_noise: u32, // 0: bilinear feature warp; 1: nearest Lagrangian noise warp
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> wp: WarpParams;
@group(0) @binding(1) var<storage, read> prev_buf: array<f32>;
@group(0) @binding(2) var<storage, read> fresh_buf: array<f32>;
@group(0) @binding(3) var<storage, read> motion_buf: array<f32>;
@group(0) @binding(4) var<storage, read> disocc_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst_buf: array<f32>;

fn clean_warp_f32(v: f32, nan_val: f32, posinf_val: f32, neginf_val: f32) -> f32 {
    let b = bitcast<u32>(v);
    if ((b & 0x7f800000u) == 0x7f800000u) {
        if ((b & 0x007fffffu) != 0u) {
            return nan_val;
        }
        return select(posinf_val, neginf_val, (b & 0x80000000u) != 0u);
    }
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn warp_causal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= wp.w || gid.y >= wp.h) {
        return;
    }
    let hw = wp.w * wp.h;
    let idx = gid.y * wp.w + gid.x;

    var sx: f32 = f32(gid.x);
    var sy: f32 = f32(gid.y);
    var in_bounds: f32 = 1.0;
    if (wp.has_motion != 0u) {
        let fx = clean_warp_f32(motion_buf[idx], 0.0, 0.0, 0.0);
        let fy = clean_warp_f32(motion_buf[hw + idx], 0.0, 0.0, 0.0);
        sx = sx + fx;
        sy = sy + fy;
        let nx = 2.0 * (sx + 0.5) / f32(max(wp.w, 1u)) - 1.0;
        let ny = 2.0 * (sy + 0.5) / f32(max(wp.h, 1u)) - 1.0;
        in_bounds = select(0.0, 1.0, abs(nx) <= 1.0 && abs(ny) <= 1.0);
    }

    var disocc_keep: f32 = 1.0;
    if (wp.has_disocc != 0u) {
        let dis = clamp(clean_warp_f32(disocc_buf[idx], 1.0, 1.0, 0.0), 0.0, 1.0);
        disocc_keep = 1.0 - dis;
    }

    if (wp.is_noise != 0u) {
        let gx = u32(clamp(i32(floor(sx + 0.5)), 0, i32(wp.w) - 1));
        let gy = u32(clamp(i32(floor(sy + 0.5)), 0, i32(wp.h) - 1));
        let src_idx = gy * wp.w + gx;
        let keep_w = disocc_keep * in_bounds;
        let fresh_w = sqrt(max(1.0 - keep_w * keep_w, 0.0));
        for (var ch: u32 = 0u; ch < wp.channels; ch = ch + 1u) {
            let off = ch * hw;
            dst_buf[off + idx] = keep_w * prev_buf[off + src_idx] + fresh_w * fresh_buf[off + idx];
        }
    } else {
        let x0_i = i32(floor(sx));
        let y0_i = i32(floor(sy));
        let wx = sx - f32(x0_i);
        let wy = sy - f32(y0_i);
        let x0 = u32(clamp(x0_i, 0, i32(wp.w) - 1));
        let x1 = u32(clamp(x0_i + 1, 0, i32(wp.w) - 1));
        let y0 = u32(clamp(y0_i, 0, i32(wp.h) - 1));
        let y1 = u32(clamp(y0_i + 1, 0, i32(wp.h) - 1));
        let w00 = (1.0 - wx) * (1.0 - wy);
        let w01 = wx * (1.0 - wy);
        let w10 = (1.0 - wx) * wy;
        let w11 = wx * wy;
        for (var ch: u32 = 0u; ch < wp.channels; ch = ch + 1u) {
            let off = ch * hw;
            let v = w00 * prev_buf[off + y0 * wp.w + x0]
                + w01 * prev_buf[off + y0 * wp.w + x1]
                + w10 * prev_buf[off + y1 * wp.w + x0]
                + w11 * prev_buf[off + y1 * wp.w + x1];
            dst_buf[off + idx] = v * disocc_keep;
        }
    }
}
