// GPU-native audio-reactive visualizer (`Source::Sound` / `gen=sound`):
// - `mode == 0u`: Spectrum bars (exact analytical axis-aligned rectangle coverage per pixel)
// - `mode == 1u`: Waveform polyline (exact capsule distance stroke coverage matching `motion_shape.wgsl`)
// Uploads only the KB-scale per-frame audio band/sample buffer instead of a 133 MB 4K CPU image.

struct SoundU {
    // dims = [out_w, out_h, count, mode (0 = spectrum, 1 = waveform)]
    dims: vec4<u32>,
    // origin_box = [origin_x, origin_y, left_x, bottom_or_mid_y]
    origin_box: vec4<f32>,
    // geom = [wide, high, half_stroke_or_bar_ratio, step_x]
    geom: vec4<f32>,
    // premultiplied linear RGBA color
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SoundU;
@group(0) @binding(1) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<storage, read> values: array<f32>;

@compute @workgroup_size(16, 16)
fn sound_draw(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if id.x >= w || id.y >= h {
        return;
    }
    let count = i32(u.dims.z);
    let mode = u.dims.w;
    let left_x = u.origin_box.z;
    let high = u.geom.y;
    let step_x = max(u.geom.w, 1e-6);

    if mode == 0u {
        // Spectrum bars: `values[i]` holds normalized loudness in `[0, 1]`.
        let px0 = u.origin_box.x + f32(id.x);
        let py0 = u.origin_box.y + f32(id.y);
        let px1 = px0 + 1.0;
        let py1 = py0 + 1.0;
        let bottom_y = u.origin_box.w;
        let half_bar_w = step_x * u.geom.z * 0.5;
        let i_lo = max(0, i32(floor((px0 - left_x) / step_x)) - 1);
        let i_hi = min(count - 1, i32(floor((px1 - left_x) / step_x)) + 1);
        var cov = 0.0;
        for (var idx = i_lo; idx <= i_hi; idx++) {
            let bar_h = values[u32(idx)] * high;
            if bar_h <= 0.0 {
                continue;
            }
            let cx = left_x + step_x * (f32(idx) + 0.5);
            let bx0 = cx - half_bar_w;
            let bx1 = cx + half_bar_w;
            let by0 = bottom_y - bar_h;
            let by1 = bottom_y;
            let cx_ov = clamp(min(px1, bx1) - max(px0, bx0), 0.0, 1.0);
            if cx_ov <= 0.0 {
                continue;
            }
            // Match `gauge_motion` 4-subrow vertical scanline sampling (`0.125, 0.375, 0.625, 0.875`).
            var cy_ov = 0.0;
            for (var s = 0u; s < 4u; s++) {
                let sy = py0 + (f32(s) + 0.5) * 0.25;
                if sy >= by0 && sy < by1 {
                    cy_ov += 0.25;
                }
            }
            let c = cx_ov * cy_ov;
            if c > 0.0 {
                cov = cov + c * (1.0 - cov);
            }
        }
        textureStore(dst, vec2<i32>(id.xy), u.color * cov);
        return;
    }

    // Waveform polyline: `values[i]` holds clamped wave sample in `[-1, 1]`.
    let p = vec2<f32>(
        u.origin_box.x + f32(id.x) + 0.5,
        u.origin_box.y + f32(id.y) + 0.5,
    );
    let mid_y = u.origin_box.w;
    let half_w = u.geom.z;
    let half_h = high * 0.5;
    let margin = half_w + 1.5;
    let i_lo = max(0, i32(floor((p.x - margin - left_x) / step_x)));
    let i_hi = min(count - 2, i32(ceil((p.x + margin - left_x) / step_x)));
    var stroke_cov = 0.0;
    for (var i = i_lo; i <= i_hi; i++) {
        let a = vec2<f32>(left_x + f32(i) * step_x, mid_y - values[u32(i)] * half_h);
        let b = vec2<f32>(left_x + f32(i + 1) * step_x, mid_y - values[u32(i + 1)] * half_h);
        let ab = b - a;
        let along = dot(ab, ab);
        var t = 0.0;
        if along > 0.0 {
            t = clamp(dot(p - a, ab) / along, 0.0, 1.0);
        }
        let d = length(p - a - ab * t);
        stroke_cov = max(stroke_cov, clamp(half_w - d + 0.5, 0.0, 1.0));
    }
    textureStore(dst, vec2<i32>(id.xy), u.color * stroke_cov);
}
