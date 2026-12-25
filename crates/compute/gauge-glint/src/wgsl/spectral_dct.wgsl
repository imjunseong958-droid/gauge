// GLINT 1/8x Rank-M Pure-Real Neumann Mirror / DCT-II 1D Spectral Mixing Shader.
// Exact algebraic equivalence to PyTorch SpectralFnoBlock2d (2N mirror rfft/irfft norm="ortho",
// wi[..., 0] ignored, k < min(modes, N)).

struct SpectralParams {
    channels: u32,
    groups: u32,
    h: u32,
    w: u32,
    modes: u32,
    wx_off: u32,
    wy_off: u32,
    axis: u32, // 0: X pass -> spec_out; 1: Y pass + bypass + residual -> final_out
};

@group(0) @binding(0) var<uniform> sp: SpectralParams;
@group(0) @binding(1) var<storage, read> x_norm: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> bypass_buf: array<f32>;
@group(0) @binding(4) var<storage, read> x_res: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;

const PI: f32 = 3.14159265358979323846;

fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}

// Each invocation computes one (group, c_out, row/col, pos) element using pure-real Rank-M DCT-II
// analysis -> complex mix -> (cos, -sin) synthesis with zero complex FFT padding.
@compute @workgroup_size(16, 16, 1)
fn spectral_dct_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let ch_out = gid.z;
    if (x >= sp.w || y >= sp.h || ch_out >= sp.channels) {
        return;
    }
    let hw = sp.h * sp.w;
    let cg = sp.channels / sp.groups;
    let g = ch_out / cg;
    let co = ch_out % cg;
    let c_base = g * cg;

    if (sp.axis == 0u) {
        let m = min(sp.modes, sp.w);
        let inv_w = 1.0 / f32(sp.w);
        let two_inv_w = 2.0 * inv_w;
        var sum: f32 = 0.0;

        for (var k: u32 = 0u; k < m; k = k + 1u) {
            let theta_out = PI * f32(k) * (f32(x) + 0.5) * inv_w;
            let cos_o = cos(theta_out);
            let sin_o = sin(theta_out);
            var yr: f32 = 0.0;
            var yi: f32 = 0.0;
            for (var ci: u32 = 0u; ci < cg; ci = ci + 1u) {
                let row_off = (c_base + ci) * hw + y * sp.w;
                var ck: f32 = 0.0;
                for (var n: u32 = 0u; n < sp.w; n = n + 1u) {
                    let th = PI * f32(k) * (f32(n) + 0.5) * inv_w;
                    ck = ck + x_norm[row_off + n] * cos(th);
                }
                let w_idx = sp.wx_off + ((((g * cg + ci) * cg + co) * sp.modes + k) * 2u);
                yr = yr + ck * weights[w_idx];
                if (k > 0u) {
                    yi = yi + ck * weights[w_idx + 1u];
                }
            }
            if (k == 0u) {
                sum = sum + inv_w * yr;
            } else {
                sum = sum + two_inv_w * (yr * cos_o - yi * sin_o);
            }
        }
        out_buf[ch_out * hw + y * sp.w + x] = sum;
    } else {
        let m = min(sp.modes, sp.h);
        let inv_h = 1.0 / f32(sp.h);
        let two_inv_h = 2.0 * inv_h;
        var sum: f32 = 0.0;

        for (var k: u32 = 0u; k < m; k = k + 1u) {
            let theta_out = PI * f32(k) * (f32(y) + 0.5) * inv_h;
            let cos_o = cos(theta_out);
            let sin_o = sin(theta_out);
            var yr: f32 = 0.0;
            var yi: f32 = 0.0;
            for (var ci: u32 = 0u; ci < cg; ci = ci + 1u) {
                let ch_off = (c_base + ci) * hw;
                var ck: f32 = 0.0;
                for (var n: u32 = 0u; n < sp.h; n = n + 1u) {
                    let th = PI * f32(k) * (f32(n) + 0.5) * inv_h;
                    ck = ck + x_norm[ch_off + n * sp.w + x] * cos(th);
                }
                let w_idx = sp.wy_off + ((((g * cg + ci) * cg + co) * sp.modes + k) * 2u);
                yr = yr + ck * weights[w_idx];
                if (k > 0u) {
                    yi = yi + ck * weights[w_idx + 1u];
                }
            }
            if (k == 0u) {
                sum = sum + inv_h * yr;
            } else {
                sum = sum + two_inv_h * (yr * cos_o - yi * sin_o);
            }
        }
        let idx = ch_out * hw + y * sp.w + x;
        let spec_total = out_buf[idx] + sum;
        out_buf[idx] = x_res[idx] + silu(spec_total + bypass_buf[idx]);
    }
}
