// GPU coarse-to-fine pyramidal Lucas-Kanade optical flow + Baker et al. deterministic forward
// splatting + hole filling + motion-compensated warp/blend, matching `gauge_raster::flow::interpolate`.
// Packs both directions into 4-channel `rgba32float` textures (`ab.rg = (luma_a, luma_b)`,
// `flow = (f01.xy, f10.xy)`) and fuses horizontal/vertical box sums with gradient and solver steps
// to cut dispatch count by ~2.6x and uniform allocations by >20x while keeping exact parity.
// All kernels avoid workgroup shared memory and CAS so they run identically on Vulkan, Metal,
// DX12, llvmpipe, and `gauge-gpu-cl` OpenCL.

struct FlowU {
    // x: dst_w, y: dst_h, z: src_w / scale_s / chan / step, w: src_h
    a: vec4<u32>,
    // x: t, y: sf (work scale as f32), z: unused, w: unused
    p: vec4<f32>,
};

// Shared bind group (group 0) for all pyramid, LK, median, fill, and warp kernels.
@group(0) @binding(0) var<uniform> u: FlowU;
@group(0) @binding(1) var tex0: texture_2d<f32>;
@group(0) @binding(2) var tex1: texture_2d<f32>;
@group(0) @binding(3) var tex2: texture_2d<f32>;
@group(0) @binding(4) var tex3: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<rgba32float, write>;

const WIN: i32 = 4;
const DAMP: f32 = 0.0081;      // (2*4+1)^2 * 0.01^2
const SLACK: f32 = 0.002025;   // DAMP * 0.25
const MAX_STEP: f32 = 2.0;
const AGREE_PX: f32 = 1.0;
const STILL_LUMA: f32 = 0.004;

fn is_finite_f32(v: f32) -> bool {
    return v == v && abs(v) < 1e30;
}

fn luma_of(c: vec4<f32>) -> f32 {
    let l = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    if is_finite_f32(l) {
        return sqrt(clamp(l, 0.0, 16.0));
    }
    return 0.0;
}

fn load_clamped(t: texture_2d<f32>, x: i32, y: i32, w: i32, h: i32) -> vec4<f32> {
    let cx = clamp(x, 0, w - 1);
    let cy = clamp(y, 0, h - 1);
    return textureLoad(t, vec2<i32>(cx, cy), 0);
}

// Bilinear sample on working grid (pixel centers at integer coordinates), matching `flow::g_sample`
// and `Flow::sample`.
fn sample_grid(t: texture_2d<f32>, x_in: f32, y_in: f32, w: i32, h: i32) -> vec4<f32> {
    let x = select(0.0, x_in, is_finite_f32(x_in));
    let y = select(0.0, y_in, is_finite_f32(y_in));
    let x0f = floor(x);
    let y0f = floor(y);
    let fx = x - x0f;
    let fy = y - y0f;
    let x0 = i32(x0f);
    let y0 = i32(y0f);
    let a = load_clamped(t, x0, y0, w, h);
    let b = load_clamped(t, x0 + 1, y0, w, h);
    let c = load_clamped(t, x0, y0 + 1, w, h);
    let d = load_clamped(t, x0 + 1, y0 + 1, w, h);
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    return top + (bot - top) * fy;
}

// Bilinear sample on full-res image (pixel centers at x + 0.5), matching `Image::sample_bilinear_clamped`.
fn sample_image(t: texture_2d<f32>, x_in: f32, y_in: f32, w: i32, h: i32) -> vec4<f32> {
    let x = select(0.0, x_in, is_finite_f32(x_in));
    let y = select(0.0, y_in, is_finite_f32(y_in));
    let f = clamp(vec2(x, y) - 0.5, vec2(0.0), vec2(f32(w - 1), f32(h - 1)));
    let p0 = vec2<i32>(floor(f));
    let p1 = min(p0 + 1, vec2(w - 1, h - 1));
    let fr = f - vec2<f32>(p0);
    let a = textureLoad(t, p0, 0);
    let b = textureLoad(t, vec2(p1.x, p0.y), 0);
    let c = textureLoad(t, vec2(p0.x, p1.y), 0);
    let d = textureLoad(t, p1, 0);
    let top = a + (b - a) * fr.x;
    let bot = c + (d - c) * fr.x;
    return top + (bot - top) * fr.y;
}

// 1. Box-reduce both full-res linear RGBA frames (`tex0=a`, `tex1=b`) by `u.a.z` into packed
// working luma `(luma_a, luma_b, 0, 1)`.
@compute @workgroup_size(16, 16)
fn work_luma(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let s = u.a.z;
    let in_size = textureDimensions(tex0);
    let x0 = id.x * s;
    let y0 = id.y * s;
    let x1 = min(x0 + s, in_size.x);
    let y1 = min(y0 + s, in_size.y);
    var sum_a = 0.0;
    var sum_b = 0.0;
    var count = 0u;
    for (var yy = y0; yy < y1; yy++) {
        for (var xx = x0; xx < x1; xx++) {
            let q = vec2<i32>(i32(xx), i32(yy));
            sum_a += luma_of(textureLoad(tex0, q, 0));
            sum_b += luma_of(textureLoad(tex1, q, 0));
            count += 1u;
        }
    }
    let inv = select(0.0, 1.0 / f32(count), count > 0u);
    textureStore(dst, vec2<i32>(id.xy), vec4(sum_a * inv, sum_b * inv, 0.0, 1.0));
}

// 2a. 5-tap horizontal binomial blur [1, 4, 6, 4, 1]/16 on both `.rg` channels simultaneously.
@compute @workgroup_size(16, 16)
fn pyr_down_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let v = (load_clamped(tex0, x - 2, y, w, h).rg
        + 4.0 * load_clamped(tex0, x - 1, y, w, h).rg
        + 6.0 * load_clamped(tex0, x, y, w, h).rg
        + 4.0 * load_clamped(tex0, x + 1, y, w, h).rg
        + load_clamped(tex0, x + 2, y, w, h).rg) * 0.0625;
    textureStore(dst, vec2(x, y), vec4(v, 0.0, 1.0));
}

// 2b. 5-tap vertical binomial blur + 2x decimation on both `.rg` channels simultaneously.
@compute @workgroup_size(16, 16)
fn pyr_down_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let sw = i32(u.a.z);
    let sh = i32(u.a.w);
    let sx = i32(id.x) * 2;
    let sy = i32(id.y) * 2;
    let v = (load_clamped(tex0, sx, sy - 2, sw, sh).rg
        + 4.0 * load_clamped(tex0, sx, sy - 1, sw, sh).rg
        + 6.0 * load_clamped(tex0, sx, sy, sw, sh).rg
        + 4.0 * load_clamped(tex0, sx, sy + 1, sw, sh).rg
        + load_clamped(tex0, sx, sy + 2, sw, sh).rg) * 0.0625;
    textureStore(dst, vec2<i32>(id.xy), vec4(v, 0.0, 1.0));
}

// 3. Upsample coarse dual flow `tex0 = (f01.xy, f10.xy)` onto (u.a.x, u.a.y) and double vectors.
@compute @workgroup_size(16, 16)
fn flow_upsample(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let cw = i32(u.a.z);
    let ch = i32(u.a.w);
    let v = sample_grid(tex0, f32(id.x) * 0.5, f32(id.y) * 0.5, cw, ch) * 2.0;
    textureStore(dst, vec2<i32>(id.xy), v);
}

// 4a. Fused central-difference gradient outer products + horizontal box sum over [x-WIN, x+WIN].
// `tex0 = ab`, `u.a.z == 0u` selects channel `.r` (frame A), `1u` selects channel `.g` (frame B).
@compute @workgroup_size(16, 16)
fn grad_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let chan = u.a.z;
    let lo = max(0, x - WIN);
    let hi = min(w - 1, x + WIN);
    var acc = vec3(0.0);
    for (var i = lo; i <= hi; i++) {
        let l = load_clamped(tex0, i - 1, y, w, h);
        let r = load_clamped(tex0, i + 1, y, w, h);
        let t = load_clamped(tex0, i, y - 1, w, h);
        let b = load_clamped(tex0, i, y + 1, w, h);
        let gx = select((r.r - l.r) * 0.5, (r.g - l.g) * 0.5, chan != 0u);
        let gy = select((b.r - t.r) * 0.5, (b.g - t.g) * 0.5, chan != 0u);
        acc += vec3(gx * gx, gx * gy, gy * gy);
    }
    textureStore(dst, vec2(x, y), vec4(acc, 0.0));
}

// 4b. Truncated horizontal box sum over [max(0, x-WIN), min(w-1, x+WIN)] on all 4 channels.
@compute @workgroup_size(16, 16)
fn box_sum_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let x = i32(id.x);
    let y = i32(id.y);
    let lo = max(0, x - WIN);
    let hi = min(w - 1, x + WIN);
    var acc = vec4(0.0);
    for (var i = lo; i <= hi; i++) {
        acc += textureLoad(tex0, vec2(i, y), 0);
    }
    textureStore(dst, vec2(x, y), acc);
}

// 4c. Truncated vertical box sum over [max(0, y-WIN), min(h-1, y+WIN)] on all 4 channels.
@compute @workgroup_size(16, 16)
fn box_sum_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let lo = max(0, y - WIN);
    let hi = min(h - 1, y + WIN);
    var acc = vec4(0.0);
    for (var i = lo; i <= hi; i++) {
        acc += textureLoad(tex0, vec2(x, i), 0);
    }
    textureStore(dst, vec2(x, y), acc);
}

// 5a. Dual-direction Lucas-Kanade mismatch: `tex0 = ab`, `tex1 = dual_flow`.
// Outputs `[gx_a*e01, gy_a*e01, gx_b*e10, gy_b*e10]`.
@compute @workgroup_size(16, 16)
fn lk_mismatch(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let p = vec2(x, y);
    let l = load_clamped(tex0, x - 1, y, w, h).rg;
    let r = load_clamped(tex0, x + 1, y, w, h).rg;
    let t = load_clamped(tex0, x, y - 1, w, h).rg;
    let b = load_clamped(tex0, x, y + 1, w, h).rg;
    let gx = (r - l) * 0.5;
    let gy = (b - t) * 0.5;
    let cur_ab = textureLoad(tex0, p, 0).rg;
    let fl = textureLoad(tex1, p, 0);
    let e01 = sample_grid(tex0, f32(x) + fl.x, f32(y) + fl.y, w, h).g - cur_ab.x;
    let e10 = sample_grid(tex0, f32(x) + fl.z, f32(y) + fl.w, w, h).r - cur_ab.y;
    textureStore(dst, p, vec4(gx.x * e01, gy.x * e01, gx.y * e10, gy.y * e10));
}

fn solve_lk_2x2(fl_in: vec2<f32>, g: vec4<f32>, bv: vec2<f32>) -> vec2<f32> {
    var fl = fl_in;
    let gxx = g.x + DAMP;
    let gxy = g.y;
    let gyy = g.z + DAMP;
    let det = gxx * gyy - gxy * gxy;
    if det > 1e-12 {
        let dx = -(gyy * bv.x - gxy * bv.y) / det;
        let dy = -(gxx * bv.y - gxy * bv.x) / det;
        if is_finite_f32(dx) && is_finite_f32(dy) {
            fl += vec2(clamp(dx, -MAX_STEP, MAX_STEP), clamp(dy, -MAX_STEP, MAX_STEP));
        }
    }
    return fl;
}

// 5b. Fused vertical box sum + dual-direction Gauss-Newton step.
// `tex0 = dual_flow`, `tex1 = tensor_a`, `tex2 = tensor_b`, `tex3 = mm_h`.
@compute @workgroup_size(16, 16)
fn lk_step_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let p = vec2(x, y);
    let lo = max(0, y - WIN);
    let hi = min(h - 1, y + WIN);
    var bsum = vec4(0.0);
    for (var i = lo; i <= hi; i++) {
        bsum += textureLoad(tex3, vec2(x, i), 0);
    }
    let fl = textureLoad(tex0, p, 0);
    let ga = textureLoad(tex1, p, 0);
    let gb = textureLoad(tex2, p, 0);
    let f01 = solve_lk_2x2(fl.xy, ga, bsum.xy);
    let f10 = solve_lk_2x2(fl.zw, gb, bsum.zw);
    textureStore(dst, p, vec4(f01, f10));
}

// 6a. Dual-direction `prefer_still` squared residuals: `tex0 = ab`, `tex1 = dual_flow`.
// Outputs `[moved01^2, still^2, moved10^2, still^2]`.
@compute @workgroup_size(16, 16)
fn still_err(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let p = vec2(x, y);
    let fl = textureLoad(tex1, p, 0);
    let cur_ab = textureLoad(tex0, p, 0).rg;
    let moved01 = sample_grid(tex0, f32(x) + fl.x, f32(y) + fl.y, w, h).g - cur_ab.x;
    let moved10 = sample_grid(tex0, f32(x) + fl.z, f32(y) + fl.w, w, h).r - cur_ab.y;
    let still = cur_ab.y - cur_ab.x;
    let s2 = still * still;
    textureStore(dst, p, vec4(moved01 * moved01, s2, moved10 * moved10, s2));
}

// 6b. Fused vertical box sum + dual-direction `prefer_still` zeroing: `tex0 = dual_flow`, `tex1 = errs_h`.
@compute @workgroup_size(16, 16)
fn still_apply_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let p = vec2(x, y);
    let lo = max(0, y - WIN);
    let hi = min(h - 1, y + WIN);
    var e = vec4(0.0);
    for (var i = lo; i <= hi; i++) {
        e += textureLoad(tex1, vec2(x, i), 0);
    }
    let fl = textureLoad(tex0, p, 0);
    let f01 = select(fl.xy, vec2(0.0), e.y <= e.x + SLACK);
    let f10 = select(fl.zw, vec2(0.0), e.w <= e.z + SLACK);
    textureStore(dst, p, vec4(f01, f10));
}

// 7. Exact branchless 9-element median network per component (`flow::median3`), applied to all 4 channels.
fn median9(v0_i: f32, v1_i: f32, v2_i: f32, v3_i: f32, v4_i: f32, v5_i: f32, v6_i: f32, v7_i: f32, v8_i: f32) -> f32 {
    var a = v0_i; var b = v1_i; var c = v2_i;
    var d = v3_i; var e = v4_i; var f = v5_i;
    var g = v6_i; var h = v7_i; var i = v8_i;
    var lo = 0.0; var hi = 0.0;
    lo = min(a, b); hi = max(a, b); a = lo; b = hi;
    lo = min(b, c); hi = max(b, c); b = lo; c = hi;
    lo = min(a, b); hi = max(a, b); a = lo; b = hi;

    lo = min(d, e); hi = max(d, e); d = lo; e = hi;
    lo = min(e, f); hi = max(e, f); e = lo; f = hi;
    lo = min(d, e); hi = max(d, e); d = lo; e = hi;

    lo = min(g, h); hi = max(g, h); g = lo; h = hi;
    lo = min(h, i); hi = max(h, i); h = lo; i = hi;
    lo = min(g, h); hi = max(g, h); g = lo; h = hi;

    a = max(a, max(d, g));
    c = min(c, min(f, i));
    lo = min(b, e); hi = max(b, e); b = lo; e = hi;
    lo = min(e, h); hi = max(e, h); e = lo; h = hi;
    lo = min(b, e); hi = max(b, e); b = lo; e = hi;

    lo = min(a, e); hi = max(a, e); a = lo; e = hi;
    lo = min(e, c); hi = max(e, c); e = lo; c = hi;
    return max(a, e);
}

@compute @workgroup_size(16, 16)
fn median3(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let p0 = load_clamped(tex0, x - 1, y - 1, w, h);
    let p1 = load_clamped(tex0, x,     y - 1, w, h);
    let p2 = load_clamped(tex0, x + 1, y - 1, w, h);
    let p3 = load_clamped(tex0, x - 1, y,     w, h);
    let p4 = load_clamped(tex0, x,     y,     w, h);
    let p5 = load_clamped(tex0, x + 1, y,     w, h);
    let p6 = load_clamped(tex0, x - 1, y + 1, w, h);
    let p7 = load_clamped(tex0, x,     y + 1, w, h);
    let p8 = load_clamped(tex0, x + 1, y + 1, w, h);
    let mx0 = median9(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x);
    let my0 = median9(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y);
    let mx1 = median9(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z);
    let my1 = median9(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w);
    textureStore(dst, vec2(x, y), vec4(mx0, my0, mx1, my1));
}

// 8. 8-neighbor hole-filling dilation pass (`step = max(1, u.a.z)`). `.z > 0.5` marks valid.
// Running `step = 1` reproduces exact 8-neighbor diffusion; trailing jump-flood steps (`16, 8, 4, 2`)
// close rare wide holes without requiring 64 sequential dispatches.
@compute @workgroup_size(16, 16)
fn fill_step(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let x = i32(id.x);
    let y = i32(id.y);
    let step = max(1, i32(u.a.z));
    let cur = textureLoad(tex0, vec2(x, y), 0);
    if cur.z > 0.5 {
        textureStore(dst, vec2(x, y), cur);
        return;
    }
    var sum = vec2(0.0);
    var k = 0u;
    for (var dy = -1; dy <= 1; dy++) {
        let ny = y + dy * step;
        if ny < 0 || ny >= h {
            continue;
        }
        for (var dx = -1; dx <= 1; dx++) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x + dx * step;
            if nx < 0 || nx >= w {
                continue;
            }
            let nb = textureLoad(tex0, vec2(nx, ny), 0);
            if nb.z > 0.5 {
                sum += nb.xy;
                k += 1u;
            }
        }
    }
    if k > 0u {
        textureStore(dst, vec2(x, y), vec4(sum / f32(k), 1.0, 1.0));
    } else {
        textureStore(dst, vec2(x, y), vec4(0.0, 0.0, 0.0, 1.0));
    }
}

fn agree(d: f32) -> f32 {
    let q = d / AGREE_PX;
    return 1.0 / (1.0 + q * q);
}

// 9. Full-resolution motion-compensated warp and blend (`flow::interpolate`).
// `tex0 = a`, `tex1 = b`, `tex2 = ft`, `tex3 = dual_flow (f01.xy, f10.xy)`, `dst = out`.
@compute @workgroup_size(16, 16)
fn warp_blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let ww = i32(u.a.z);
    let wh = i32(u.a.w);
    let t = u.p.x;
    let sf = u.p.y;
    let p = vec2<i32>(id.xy);
    let px = f32(id.x) + 0.5;
    let py = f32(id.y) + 0.5;
    let fv = sample_grid(tex2, px / sf - 0.5, py / sf - 0.5, ww, wh).xy;
    let uv = fv * sf;
    let x0 = px - t * uv.x;
    let y0 = py - t * uv.y;
    let x1 = px + (1.0 - t) * uv.x;
    let y1 = py + (1.0 - t) * uv.y;
    let ua = sample_grid(tex3, x0 / sf - 0.5, y0 / sf - 0.5, ww, wh).xy;
    let ub = sample_grid(tex3, x1 / sf - 0.5, y1 / sf - 0.5, ww, wh).zw;
    let ka = agree(length(ua - fv));
    let kb = agree(length(ub + fv));
    let wa = (1.0 - t) * ka;
    let wb = t * kb;
    let ca = sample_image(tex0, x0, y0, w, h);
    let cb = sample_image(tex1, x1, y1, w, h);
    let pa = textureLoad(tex0, p, 0);
    let pb = textureLoad(tex1, p, 0);
    let sum = wa + wb;
    let ldiff = abs(luma_of(pa) - luma_of(pb));
    let adiff = abs(pa.a - pb.a);
    let raw_changed = max(ldiff, adiff);
    let changed = select(0.0, clamp((raw_changed - STILL_LUMA) / STILL_LUMA, 0.0, 1.0), is_finite_f32(raw_changed));
    let conf = max(ka, kb) * changed;
    let warped = select(ca * (1.0 - t) + cb * t, (ca * wa + cb * wb) / sum, sum > 1e-6);
    let plain = pa + (pb - pa) * t;
    textureStore(dst, p, plain + (warped - plain) * conf);
}
