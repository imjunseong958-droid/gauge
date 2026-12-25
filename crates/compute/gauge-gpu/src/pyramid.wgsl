// Multi-resolution Dual Kawase blur/glow pyramid (5-tap down + 8-tap tent up) and SVD low-rank
// separable 1D PSF convolution kernels (`K ≈ Σ_{i=1}^k σ_i u_i v_i^T`), operating directly on
// premultiplied linear-light RGBA32F working textures.
//
// Invariants:
// - `kawase_down` weights sum strictly to 1.0 (0.5 + 4 * 0.125).
// - `kawase_up` weights sum strictly to 1.0 (4 * 1/12 + 4 * 1/6).
// - Premultiplied linear RGBA values are filtered linearly across all 4 channels so constant
//   premultiplied fields `(c * a, a)` are preserved identically with zero color fringes.

struct PyramidU {
    // a.x: repeat_edge (1 = clamp to border, 0 = transparent outside); for glow_combine: 1 = apply q.xyz tint
    // a.y: kernel_len (for PSF 1D passes); for kawase_down: 1 = Karis inverse-luminance firefly weighting
    // a.z: radius (for PSF 1D passes)
    // a.w: accum_aux (1 = add to `aux` for psf_conv_v_accum; 1 = scatter-blend onto `aux` for kawase_up)
    a: vec4<u32>,
    // p.x: Kawase offset `delta_x` (down/up), `threshold` (glow_extract), `intensity` (glow_combine),
    //      or singular value `sigma` (psf_conv_v_accum)
    // p.y: Kawase offset `delta_y` (0 => isotropic = p.x) or soft knee (glow_extract)
    // p.z, p.w: source-to-destination coordinate scale `(src_w / dst_w, src_h / dst_h)`
    p: vec4<f32>,
    // q.x: progressive veiling-glare `scatter` weight (kawase_up when a.w != 0)
    // q.xyz: linear RGB bloom tint (glow_combine when a.x != 0)
    q: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PyramidU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var aux: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;

fn load_src(p: vec2<i32>, s: vec2<i32>, repeat_edge: bool) -> vec4<f32> {
    if repeat_edge {
        return textureLoad(src, clamp(p, vec2<i32>(0), s - 1), 0);
    }
    if p.x < 0 || p.y < 0 || p.x >= s.x || p.y >= s.y {
        return vec4<f32>(0.0);
    }
    return textureLoad(src, p, 0);
}

fn sample_src(x: f32, y: f32, s: vec2<i32>, repeat_edge: bool) -> vec4<f32> {
    var fx = x - 0.5;
    var fy = y - 0.5;
    if repeat_edge {
        fx = clamp(fx, 0.0, f32(s.x - 1));
        fy = clamp(fy, 0.0, f32(s.y - 1));
    }
    let x0 = floor(fx);
    let y0 = floor(fy);
    let tx = fx - x0;
    let ty = fy - y0;
    let i = vec2<i32>(i32(x0), i32(y0));
    let a = load_src(i, s, repeat_edge);
    let b = load_src(i + vec2<i32>(1, 0), s, repeat_edge);
    let c = load_src(i + vec2<i32>(0, 1), s, repeat_edge);
    let d = load_src(i + vec2<i32>(1, 1), s, repeat_edge);
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return top + (bot - top) * ty;
}

// 1-tap bilinear pyramid level transition (4 texel fetches/px; exact 2x2 box average on 2:1 down
// and exact bilinear tent on 1:2 up; weights sum strictly to 1.0).
@compute @workgroup_size(16, 16)
fn kawase_bilinear(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let src_size = vec2<i32>(textureDimensions(src));
    let repeat_edge = u.a.x != 0u;
    let uv = (vec2<f32>(id.xy) + 0.5) * u.p.zw;
    textureStore(dst, vec2<i32>(id.xy), sample_src(uv.x, uv.y, src_size, repeat_edge));
}

fn karis_weight(c: vec4<f32>) -> f32 {
    let luma = max(0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b, 0.0);
    return 1.0 / (1.0 + luma);
}

// 5-tap energy-preserving Dual Kawase downsample (weights: 0.5 center + 4 * 0.125 diagonals = 1.0).
// Supports anisotropic `(delta_x, delta_y)` anamorphic stretch and optional Karis (2014) inverse-luminance
// weighting (`u.a.y != 0`) to suppress single-pixel HDR specular fireflies on mip 0.
@compute @workgroup_size(16, 16)
fn kawase_down(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let src_size = vec2<i32>(textureDimensions(src));
    let repeat_edge = u.a.x != 0u;
    let dx = u.p.x;
    let dy = select(u.p.x, u.p.y, u.p.y > 0.0);
    let uv = (vec2<f32>(id.xy) + 0.5) * u.p.zw;
    let s0 = sample_src(uv.x, uv.y, src_size, repeat_edge);
    let s1 = sample_src(uv.x - dx, uv.y - dy, src_size, repeat_edge);
    let s2 = sample_src(uv.x + dx, uv.y - dy, src_size, repeat_edge);
    let s3 = sample_src(uv.x - dx, uv.y + dy, src_size, repeat_edge);
    let s4 = sample_src(uv.x + dx, uv.y + dy, src_size, repeat_edge);
    if u.a.y != 0u {
        let w0 = 0.5 * karis_weight(s0);
        let w1 = 0.125 * karis_weight(s1);
        let w2 = 0.125 * karis_weight(s2);
        let w3 = 0.125 * karis_weight(s3);
        let w4 = 0.125 * karis_weight(s4);
        let wsum = max(w0 + w1 + w2 + w3 + w4, 1e-6);
        textureStore(dst, vec2<i32>(id.xy), (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + s4 * w4) / wsum);
    } else {
        let acc = s0 * 0.5 + (s1 + s2 + s3 + s4) * 0.125;
        textureStore(dst, vec2<i32>(id.xy), acc);
    }
}

// 8-tap energy-preserving Dual Kawase tent upsample (weights: 4 * 1/12 axial + 4 * 1/6 diag = 1.0).
// Supports anisotropic `(delta_x, delta_y)` and progressive veiling-glare accumulation onto `aux`
// when `u.a.w != 0`: `(aux + scatter * up) / (1 + scatter)` (exact DC preservation).
@compute @workgroup_size(16, 16)
fn kawase_up(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let src_size = vec2<i32>(textureDimensions(src));
    let repeat_edge = u.a.x != 0u;
    let dx = u.p.x;
    let dy = select(u.p.x, u.p.y, u.p.y > 0.0);
    let uv = (vec2<f32>(id.xy) + 0.5) * u.p.zw;
    let w_axial = 1.0 / 12.0;
    let w_diag = 1.0 / 6.0;
    var acc = sample_src(uv.x - 2.0 * dx, uv.y, src_size, repeat_edge) * w_axial;
    acc += sample_src(uv.x + 2.0 * dx, uv.y, src_size, repeat_edge) * w_axial;
    acc += sample_src(uv.x, uv.y - 2.0 * dy, src_size, repeat_edge) * w_axial;
    acc += sample_src(uv.x, uv.y + 2.0 * dy, src_size, repeat_edge) * w_axial;
    acc += sample_src(uv.x - dx, uv.y - dy, src_size, repeat_edge) * w_diag;
    acc += sample_src(uv.x + dx, uv.y - dy, src_size, repeat_edge) * w_diag;
    acc += sample_src(uv.x - dx, uv.y + dy, src_size, repeat_edge) * w_diag;
    acc += sample_src(uv.x + dx, uv.y + dy, src_size, repeat_edge) * w_diag;
    if u.a.w != 0u {
        let s = max(u.q.x, 0.0);
        let prev = textureLoad(aux, vec2<i32>(id.xy), 0);
        acc = (prev + acc * s) / (1.0 + s);
    }
    textureStore(dst, vec2<i32>(id.xy), acc);
}

// Soft-knee linear luminance threshold extraction for Dual Kawase bloom/glow.
@compute @workgroup_size(16, 16)
fn kawase_glow_extract(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let p = vec2<i32>(id.xy);
    let px = textureLoad(src, p, 0);
    if px.a <= 1e-6 {
        textureStore(dst, p, vec4<f32>(0.0));
        return;
    }
    let straight = px.rgb / px.a;
    let luma = max(0.2126 * straight.r + 0.7152 * straight.g + 0.0722 * straight.b, 0.0);
    let threshold = u.p.x;
    let knee = max(u.p.y, 1e-4);
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(luma - threshold, 0.0) + (soft * soft) / (4.0 * knee);
    let scale = select(0.0, contrib / max(luma, 1e-6), luma > 1e-6);
    textureStore(dst, p, vec4<f32>(px.rgb * scale, px.a * min(scale, 1.0)));
}

// Additive linear bloom combine: `src + aux * intensity * tint`.
@compute @workgroup_size(16, 16)
fn kawase_glow_combine(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let p = vec2<i32>(id.xy);
    let base = textureLoad(src, p, 0);
    let glow = textureLoad(aux, p, 0);
    let intensity = u.p.x;
    let tint = select(vec3<f32>(1.0), u.q.xyz, u.a.x != 0u);
    let peak_tint = max(tint.r, max(tint.g, tint.b));
    let a = clamp(base.a + glow.a * intensity * peak_tint * (1.0 - base.a), 0.0, 1.0);
    textureStore(dst, p, vec4<f32>(base.rgb + glow.rgb * intensity * tint, a));
}

// 1D horizontal separable PSF convolution: `dst[x, y] = Σ_{k=0..len} weights[k] * src[x + k - r, y]`.
@compute @workgroup_size(16, 16)
fn psf_conv_h(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let src_size = vec2<i32>(textureDimensions(src));
    let p = vec2<i32>(id.xy);
    let repeat_edge = u.a.x != 0u;
    let len = u.a.y;
    let radius = i32(u.a.z);
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < len; k++) {
        let w = weights[k];
        if w != 0.0 {
            acc += load_src(vec2<i32>(p.x + i32(k) - radius, p.y), src_size, repeat_edge) * w;
        }
    }
    textureStore(dst, p, acc);
}

// 1D vertical separable PSF convolution scaled by singular value `sigma = u.p.x` and optionally
// accumulated onto `aux` (`u.a.w != 0u`) for SVD low-rank 2D PSF synthesis.
@compute @workgroup_size(16, 16)
fn psf_conv_v_accum(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let src_size = vec2<i32>(textureDimensions(src));
    let p = vec2<i32>(id.xy);
    let repeat_edge = u.a.x != 0u;
    let len = u.a.y;
    let radius = i32(u.a.z);
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < len; k++) {
        let w = weights[k];
        if w != 0.0 {
            acc += load_src(vec2<i32>(p.x, p.y + i32(k) - radius), src_size, repeat_edge) * w;
        }
    }
    var out = acc * u.p.x;
    if u.a.w != 0u {
        out += textureLoad(aux, p, 0);
    }
    textureStore(dst, p, out);
}
