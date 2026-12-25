// Gauge's picture kernels: the GPU side of `gauge_draw::image`, `gauge_draw::blend` and
// `gauge_draw::color`, which stay the reference these must agree with. Pictures are premultiplied
// linear-light RGBA f32. Every kernel reads `src` (and, where it needs a second picture, `aux`)
// and writes `dst`. Blend modes follow the W3C Compositing and Blending Level 1 definitions,
// applied to sRGB-encoded straight colour.

@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(3) var aux: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;

struct U {
    a: vec4<u32>,   // blend mode, the picture's transparency counts, roi origin x, roi origin y
    bounds: vec4<u32>, // x0, x1, y0, y1
    m0: vec4<f32>,  // inverse a, b, c, d
    m1: vec4<f32>,  // inverse e, f, across, down
    rect: vec4<f32>, // left, top, right, bottom
    range: vec4<f32>, // lo x, lo y, hi x, hi y
    p: vec4<f32>,   // opacity, or the color filled
};

@group(0) @binding(0) var<uniform> u: U;

// The sRGB transfer curve (IEC 61966-2-1): encoded values to linear light ...
fn decode_srgb(e: vec3<f32>) -> vec3<f32> {
    let toe = e / 12.92;
    let curve = pow((max(e, vec3(0.0)) + 0.055) / 1.055, vec3(2.4));
    return select(curve, toe, e <= vec3(0.04045));
}

// ... and back.
fn encode_srgb(l: vec3<f32>) -> vec3<f32> {
    let toe = l * 12.92;
    let curve = 1.055 * pow(max(l, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return select(curve, toe, l <= vec3(0.0031308));
}

fn inside(id: vec3<u32>) -> bool {
    let size = textureDimensions(dst);
    return id.x < size.x && id.y < size.y;
}

// Straight sRGB-encoded bytes into the working picture (`Image::from_rgba8`).
@compute @workgroup_size(16, 16)
fn decode(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let at = vec2<i32>(id.xy);
    let encoded = textureLoad(src, at, 0);
    let alpha = select(1.0, encoded.a, u.a.y != 0u);
    textureStore(dst, at, vec4(decode_srgb(encoded.rgb) * alpha, alpha));
}

// A picture of one color.
@compute @workgroup_size(16, 16)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    textureStore(dst, vec2<i32>(id.xy), u.p);
}

// The picture at half its size, each pixel the mean of four (`Image::downsample2`).
@compute @workgroup_size(16, 16)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let corner = vec2<i32>(id.xy) * 2;
    let last = vec2<i32>(textureDimensions(src)) - 1;
    let a = textureLoad(src, min(corner, last), 0);
    let b = textureLoad(src, min(corner + vec2(1, 0), last), 0);
    let c = textureLoad(src, min(corner + vec2(0, 1), last), 0);
    let d = textureLoad(src, min(corner + vec2(1, 1), last), 0);
    textureStore(dst, vec2<i32>(id.xy), (a + b + c + d) * 0.25);
}

// Bilinear sample of `aux`, the nearest edge pixel outside it (`Image::sample_bilinear_clamped`).
fn sample(x: f32, y: f32) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(aux));
    let f = clamp(vec2(x, y) - 0.5, vec2(0.0), vec2<f32>(size - 1));
    let p0 = vec2<i32>(floor(f));
    let p1 = min(p0 + 1, size - 1);
    let t = f - vec2<f32>(p0);
    let a = textureLoad(aux, p0, 0);
    let b = textureLoad(aux, vec2(p1.x, p0.y), 0);
    let c = textureLoad(aux, vec2(p0.x, p1.y), 0);
    let d = textureLoad(aux, p1, 0);
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

fn edge(distance: f32, scale: f32) -> f32 {
    return clamp(distance / scale + 0.5, 0.0, 1.0);
}

// ---------------------------------------------------------------------------------------------
// Dissolve's pattern: the same hash as the CPU's (`blend.rs`), a 64-bit multiply–xorshift mix of
// the pixel's column and row. WGSL has no 64-bit integers, so a 64-bit value is a pair of words
// `(low, high)`.

// The upper word of the full 64-bit product of two words, from their 16-bit halves.
fn product_high(a: u32, b: u32) -> u32 {
    let al = a & 0xffffu;
    let ah = a >> 16u;
    let bl = b & 0xffffu;
    let bh = b >> 16u;
    let cross_ab = ah * bl;
    let cross_ba = al * bh;
    let carry = ((al * bl) >> 16u) + (cross_ab & 0xffffu) + (cross_ba & 0xffffu);
    return ah * bh + (cross_ab >> 16u) + (cross_ba >> 16u) + (carry >> 16u);
}

// `a · k` modulo 2^64.
fn times(a: vec2<u32>, k: vec2<u32>) -> vec2<u32> {
    let high = product_high(a.x, k.x) + a.x * k.y + a.y * k.x;
    return vec2(a.x * k.x, high);
}

// `h ^ (h >> n)` for 0 < n < 32.
fn fold_down(h: vec2<u32>, n: u32) -> vec2<u32> {
    let shifted = vec2((h.x >> n) | (h.y << (32u - n)), h.y >> n);
    return h ^ shifted;
}

// A fraction in [0, 1) for the pixel at `at`: Dissolve keeps a pixel when it is under the alpha.
fn dissolve_threshold(at: vec2<u32>) -> f32 {
    let column = times(vec2(at.x, 0u), vec2(0x7F4A7C15u, 0x9E3779B9u));
    let row = times(vec2(at.y, 0u), vec2(0x27D4EB4Fu, 0xC2B2AE3Du));
    let mixed = fold_down(times(fold_down(column ^ row, 31u), vec2(0x1CE4E5B9u, 0xBF58476Du)), 29u);
    // The top 24 bits of the 64.
    return f32(mixed.y >> 8u) * (1.0 / 16777216.0);
}

// ---------------------------------------------------------------------------------------------
// Blend modes, B(Cb, Cs) of the W3C spec, on all three channels at once: `cb` is the backdrop,
// `cs` the source, both straight sRGB-encoded colour. Branches of the separable modes are taken
// per channel with `select`.

fn screen_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    return cb + cs - cb * cs;
}

fn burn_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    let general = 1.0 - min((1.0 - cb) / cs, vec3(1.0));
    let no_source = select(general, vec3(0.0), cs <= vec3(0.0));
    return select(no_source, vec3(1.0), cb >= vec3(1.0));
}

fn dodge_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    let general = min(cb / (1.0 - cs), vec3(1.0));
    let full_source = select(general, vec3(1.0), cs >= vec3(1.0));
    return select(full_source, vec3(0.0), cb <= vec3(0.0));
}

fn hard_light_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    let low = cs <= vec3(0.5);
    return select(screen_of(cb, 2.0 * cs - 1.0), cb * 2.0 * cs, low);
}

fn soft_light_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    let darkened = cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
    let ramp = select(sqrt(cb), ((16.0 * cb - 12.0) * cb + 4.0) * cb, cb <= vec3(0.25));
    let lightened = cb + (2.0 * cs - 1.0) * (ramp - cb);
    return select(lightened, darkened, cs <= vec3(0.5));
}

fn vivid_light_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    return select(dodge_of(cb, 2.0 * cs - 1.0), burn_of(cb, 2.0 * cs), cs <= vec3(0.5));
}

fn pin_light_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    return select(max(cb, 2.0 * cs - 1.0), min(cb, 2.0 * cs), cs <= vec3(0.5));
}

fn divide_of(cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    return select(min(cb / cs, vec3(1.0)), vec3(1.0), cs <= vec3(0.0));
}

// Rec. 601 luma weights, as the spec's Lum.
fn luma(c: vec3<f32>) -> f32 {
    return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b;
}

fn largest(c: vec3<f32>) -> f32 {
    return max(max(c.r, c.g), c.b);
}

fn smallest(c: vec3<f32>) -> f32 {
    return min(min(c.r, c.g), c.b);
}

// The spec's ClipColor: pull a colour back into [0, 1] towards its own luma.
fn into_gamut(c: vec3<f32>) -> vec3<f32> {
    let l = luma(c);
    let low = smallest(c);
    let high = largest(c);
    var out = c;
    if low < 0.0 {
        out = l + (out - l) * l / max(l - low, 1e-6);
    }
    if high > 1.0 {
        out = l + (out - l) * (1.0 - l) / max(high - l, 1e-6);
    }
    return out;
}

// SetLum.
fn with_luma(c: vec3<f32>, l: f32) -> vec3<f32> {
    return into_gamut(c + (l - luma(c)));
}

// SetSat: the colour's range of channels rescaled to `s`.
fn with_range(c: vec3<f32>, s: f32) -> vec3<f32> {
    let high = largest(c);
    let low = smallest(c);
    if high - low <= 1e-6 {
        return vec3(0.0);
    }
    return (c - low) * s / (high - low);
}

// B(cb, cs) for `mode`, numbered as `gauge_draw::blend::Blend`: 0 Normal, 1 Dissolve, 2 Darken,
// 3 Multiply, 4 Color Burn, 5 Linear Burn, 6 Darker Color, 7 Lighten, 8 Screen, 9 Color Dodge,
// 10 Linear Dodge (Add), 11 Lighter Color, 12 Overlay, 13 Soft Light, 14 Hard Light,
// 15 Vivid Light, 16 Linear Light, 17 Pin Light, 18 Hard Mix, 19 Difference, 20 Exclusion,
// 21 Subtract, 22 Divide, 23 Hue, 24 Saturation, 25 Color, 26 Luminosity.
fn blend_function(mode: u32, cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    switch mode {
        case 2u: { return min(cb, cs); }
        case 3u: { return cb * cs; }
        case 4u: { return burn_of(cb, cs); }
        case 5u: { return max(cb + cs - 1.0, vec3(0.0)); }
        case 6u: { return select(cb, cs, luma(cs) < luma(cb)); }
        case 7u: { return max(cb, cs); }
        case 8u: { return screen_of(cb, cs); }
        case 9u: { return dodge_of(cb, cs); }
        case 10u: { return min(cb + cs, vec3(1.0)); }
        case 11u: { return select(cb, cs, luma(cs) > luma(cb)); }
        case 12u: { return hard_light_of(cs, cb); }
        case 13u: { return soft_light_of(cb, cs); }
        case 14u: { return hard_light_of(cb, cs); }
        case 15u: { return vivid_light_of(cb, cs); }
        case 16u: { return clamp(cb + 2.0 * cs - 1.0, vec3(0.0), vec3(1.0)); }
        case 17u: { return pin_light_of(cb, cs); }
        case 18u: { return select(vec3(0.0), vec3(1.0), vivid_light_of(cb, cs) >= vec3(0.5)); }
        case 19u: { return abs(cb - cs); }
        case 20u: { return cb + cs - 2.0 * cb * cs; }
        case 21u: { return max(cb - cs, vec3(0.0)); }
        case 22u: { return divide_of(cb, cs); }
        case 23u: { return with_luma(with_range(cs, largest(cb) - smallest(cb)), luma(cb)); }
        case 24u: { return with_luma(with_range(cb, largest(cs) - smallest(cs)), luma(cb)); }
        case 25u: { return with_luma(cs, luma(cb)); }
        case 26u: { return with_luma(cb, luma(cs)); }
        default: { return cs; }
    }
}

// The premultiplied colour `color` laid over the pixel `d` at `id` in `mode` (`blend::mix`).
fn mix(d: vec4<f32>, color: vec4<f32>, id: vec2<u32>, mode: u32) -> vec4<f32> {
    if color.a <= 0.0 { return d; }
    var over = color;
    if mode == 1u {
        // Dissolve: all of the colour or none of it, kept with the probability of its alpha.
        if dissolve_threshold(id) >= color.a { return d; }
        over = vec4(color.rgb / color.a, 1.0);
    }
    let sa = over.a;
    let da = d.a;
    if mode <= 1u || da <= 0.0 {
        return over + d * (1.0 - sa);
    }
    let cs = encode_srgb(over.rgb / sa);
    let cb = encode_srgb(d.rgb / da);
    let blended = decode_srgb(clamp(blend_function(mode, cb, cs), vec3(0.0), vec3(1.0)));
    // Source only, backdrop only, and both: the premultiplied general compositing formula.
    let rgb = over.rgb * (1.0 - da) + d.rgb * (1.0 - sa) + sa * da * blended;
    return vec4(rgb, sa + da - sa * da);
}

// `aux` placed over `src` (`blend::composite_placed`, `Placement::sample`).
// When compositing a tight RoI subrectangle `[bounds.x..bounds.y) x [bounds.z..bounds.w)`,
// `src` and `dst` hold that subrectangle and `u.a.zw` carries `(bounds.x, bounds.z)`, so
// `cid = id.xy + u.a.zw` recovers exact global canvas coordinates through the identical shader
// instruction sequence as full-frame compositing (bit-identical even under Metal fast-math).
@compute @workgroup_size(16, 16)
fn composite(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let p = vec2<i32>(id.xy);
    let d = textureLoad(src, p, 0);
    let cid = id.xy + vec2<u32>(u.a.z, u.a.w);
    if cid.x < u.bounds.x || cid.x >= u.bounds.y || cid.y < u.bounds.z || cid.y >= u.bounds.w {
        textureStore(dst, p, d);
        return;
    }
    let px = f32(cid.x) + 0.5;
    let py = f32(cid.y) + 0.5;
    let x = u.m0.x * px + u.m0.z * py + u.m1.x;
    let y = u.m0.y * px + u.m0.w * py + u.m1.y;
    let covered = edge(x - u.rect.x, u.m1.z)
        * edge(u.rect.z - x, u.m1.z)
        * edge(y - u.rect.y, u.m1.w)
        * edge(u.rect.w - y, u.m1.w);
    if covered <= 0.0 {
        textureStore(dst, p, d);
        return;
    }
    let color = sample(
        clamp(x, u.range.x + 0.5, max(u.range.z - 0.5, u.range.x + 0.5)),
        clamp(y, u.range.y + 0.5, max(u.range.w - 0.5, u.range.y + 0.5)),
    );
    textureStore(dst, p, mix(d, color * covered * u.p.x, cid, u.a.x));
}

// Anisotropic Heckbert EWA composite driven by the Riemannian pullback metric tensor `G = J^T J`
// of the inverse affine Jacobian `J = [[m0.x, m0.z], [m0.y, m0.w]]`. At unit/magnifying scale
// (`lambda_max <= 1 + 1e-4`), reduces identically to single-tap `sample(...)`.
@compute @workgroup_size(16, 16)
fn composite_ewa(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let p = vec2<i32>(id.xy);
    let d = textureLoad(src, p, 0);
    let cid = id.xy + vec2<u32>(u.a.z, u.a.w);
    if cid.x < u.bounds.x || cid.x >= u.bounds.y || cid.y < u.bounds.z || cid.y >= u.bounds.w {
        textureStore(dst, p, d);
        return;
    }
    let px = f32(cid.x) + 0.5;
    let py = f32(cid.y) + 0.5;
    let x = u.m0.x * px + u.m0.z * py + u.m1.x;
    let y = u.m0.y * px + u.m0.w * py + u.m1.y;
    let covered = edge(x - u.rect.x, u.m1.z)
        * edge(u.rect.z - x, u.m1.z)
        * edge(y - u.rect.y, u.m1.w)
        * edge(u.rect.w - y, u.m1.w);
    if covered <= 0.0 {
        textureStore(dst, p, d);
        return;
    }
    let ux = u.m0.x;
    let uy = u.m0.z;
    let vx = u.m0.y;
    let vy = u.m0.w;
    let ga = ux * ux + vx * vx;
    let gb = ux * uy + vx * vy;
    let gc = uy * uy + vy * vy;
    let half_tr = 0.5 * (ga + gc);
    let diff = 0.5 * (ga - gc);
    let disc = sqrt(diff * diff + gb * gb);
    let lambda_max = max(half_tr + disc, 0.0);
    let lambda_min = max(half_tr - disc, 0.0);
    let x_lo = u.range.x + 0.5;
    let x_hi = max(u.range.z - 0.5, x_lo);
    let y_lo = u.range.y + 0.5;
    let y_hi = max(u.range.w - 0.5, y_lo);
    var color: vec4<f32>;
    if lambda_max <= 1.0001 {
        color = sample(clamp(x, x_lo, x_hi), clamp(y, y_lo, y_hi));
    } else {
        var vmax = vec2<f32>(1.0, 0.0);
        if abs(gb) > 1e-10 * max(ga + gc, 1.0) {
            let e1 = vec2<f32>(lambda_max - gc, gb);
            let e2 = vec2<f32>(gb, lambda_max - ga);
            let chosen = select(e2, e1, dot(e1, e1) >= dot(e2, e2));
            vmax = chosen * (1.0 / sqrt(max(dot(chosen, chosen), 1e-20)));
        } else if gc > ga {
            vmax = vec2<f32>(0.0, 1.0);
        }
        let vmin = vec2<f32>(-vmax.y, vmax.x);
        let major_uv = vec2<f32>(ux * vmax.x + uy * vmax.y, vx * vmax.x + vy * vmax.y);
        let minor_uv = vec2<f32>(ux * vmin.x + uy * vmin.y, vx * vmin.x + vy * vmin.y);
        let n_maj = i32(clamp(ceil(sqrt(lambda_max)), 1.0, 8.0));
        let n_min = i32(clamp(ceil(sqrt(lambda_min)), 1.0, 2.0));
        var acc = vec4<f32>(0.0);
        var wsum = 0.0;
        for (var j = 0; j < n_min; j++) {
            var tj = 0.0;
            if n_min > 1 {
                tj = (f32(j) + 0.5) / f32(n_min) - 0.5;
            }
            for (var i = 0; i < n_maj; i++) {
                var ti = 0.0;
                if n_maj > 1 {
                    ti = (f32(i) + 0.5) / f32(n_maj) - 0.5;
                }
                let w = exp(-2.0 * (ti * ti + tj * tj));
                let sx = clamp(x + major_uv.x * ti + minor_uv.x * tj, x_lo, x_hi);
                let sy = clamp(y + major_uv.y * ti + minor_uv.y * tj, y_lo, y_hi);
                acc += sample(sx, sy) * w;
                wsum += w;
            }
        }
        color = acc * (1.0 / max(wsum, 1e-8));
    }
    textureStore(dst, p, mix(d, color * covered * u.p.x, cid, u.a.x));
}

// `src` by the alpha of `aux` and by p.x, or (when a.y) by what is left of that.
@compute @workgroup_size(16, 16)
fn by_weight(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let p = vec2<i32>(id.xy);
    let weight = textureLoad(aux, p, 0).a * u.p.x;
    let k = select(weight, 1.0 - weight, u.a.y != 0u);
    textureStore(dst, p, textureLoad(src, p, 0) * k);
}

// `src` plus `aux`.
@compute @workgroup_size(16, 16)
fn plus(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let p = vec2<i32>(id.xy);
    textureStore(dst, p, textureLoad(src, p, 0) + textureLoad(aux, p, 0));
}

// `src` on the way to `aux`, p.x of the way: two frames cross-faded (`gauge_raster::flow::mix_rgba_slices`).
@compute @workgroup_size(16, 16)
fn between(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let p = vec2<i32>(id.xy);
    let first = textureLoad(src, p, 0);
    textureStore(dst, p, first + (textureLoad(aux, p, 0) - first) * u.p.x);
}
