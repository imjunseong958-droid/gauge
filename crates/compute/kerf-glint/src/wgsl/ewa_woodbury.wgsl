// GLINT Strang-Fix EWA Forward / Adjoint + Dual Woodbury Diagonal/PCG Step + GN Retraction Clamp.

struct EwaParams {
    w: u32,
    h: u32,
    channels: u32,
    radius: u32,
    mode: u32, // 0: forward EWA; 1: transpose/adjoint EWA; 2: diagonal Woodbury project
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
        // Diagonal H^{-1} projection when L_G == I: dst = src / max(1 + aux_diag, 1)
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            let off = ch * hw + idx;
            let denom = max(1.0 + aux_diag[off], 1.0);
            dst_buf[off] = src_buf[off] / denom;
        }
        return;
    }

    let r = i32(ep.radius);

    if (ep.mode == 0u) {
        for (var ch: u32 = 0u; ch < ep.channels; ch = ch + 1u) {
            var acc: f32 = 0.0;
            var k: u32 = 0u;
            for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
                let sy = u32(clamp(i32(gid.y) + dy, 0, i32(ep.h) - 1));
                for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
                    let sx = u32(clamp(i32(gid.x) + dx, 0, i32(ep.w) - 1));
                    let wk = ewa_w[k * hw + idx];
                    acc = acc + wk * src_buf[ch * hw + sy * ep.w + sx];
                    k = k + 1u;
                }
            }
            dst_buf[ch * hw + idx] = acc;
        }
    } else {
        // Gather-form exact adjoint L_G^T (zero atomics): accumulate from every neighbor whose
        // replicate-clamped stencil hits (gid.x, gid.y).
        let x_i = i32(gid.x);
        let y_i = i32(gid.y);
        let y_lo = max(0, y_i - r);
        let y_hi = min(i32(ep.h) - 1, y_i + r);
        let x_lo = max(0, x_i - r);
        let x_hi = min(i32(ep.w) - 1, x_i + r);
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
