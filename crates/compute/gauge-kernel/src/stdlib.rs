//! Programmable Kernel Standard Library.
//!
//! Canonical camera optics, 3D AOV effects, color grades, stylizers, 3D surface manifold
//! shaders, and binary transitions written purely in the Gauge Kernel DSL ([`crate::program`]).
//! Each entry compiles through the same E-Graph SSA pipeline to CPU (`f32`), Forward-Mode AD
//! (`Dual`), and OpenCL-safe WGSL.

/// What a standard-library kernel is intended for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StdlibKind {
    /// Camera-attached 3D AOV optical filter (`depth`, `normal`, `velocity`, lens optics).
    Optics,
    /// Pointwise or spatial clip/camera grade or stylizer.
    Effect,
    /// Binary transition mixing outgoing `a` and incoming `b` by progress `u`.
    Transition,
    /// 3D manifold surface shader (`kernel.fx@1 op=surface` on `gen=mesh` clips).
    Surface,
}

/// One standard-library kernel written in Gauge Kernel DSL.
#[derive(Clone, Copy, Debug)]
pub struct StdlibKernel {
    pub id: &'static str,
    pub kind: StdlibKind,
    pub summary: &'static str,
    /// Default parameter values `[p0..p7]` when used with `kernel.fx` / `kernel.transition`.
    pub defaults: [f32; 8],
    pub code: &'static str,
}

/// Look up a standard-library kernel by id (e.g. `"optics.depth_fog"` or `"transition.radial_wave"`).
pub fn get(id: &str) -> Option<&'static StdlibKernel> {
    ALL.iter().find(|k| k.id == id)
}

/// All standard-library kernels written in Gauge Kernel DSL.
pub const ALL: &[StdlibKernel] = &[
    // ----------------------------------------------------------------- Camera Optics & 3D AOVs
    StdlibKernel {
        id: "optics.chromatic",
        kind: StdlibKind::Optics,
        summary: "Radial lens chromatic aberration (p0=strength, p1=edge_power).",
        defaults: [1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let d = uv - vec2(0.5, 0.5);
let r = length(d);
let shift = d * pow(max(r, 1e-5), max(p1, 0.25)) * (p0 * 0.015);
let rr = sample(color, uv + shift).x;
let gg = sample(color, uv).y;
let bb = sample(color, uv - shift).z;
let aa = sample(color, uv).w;
vec4(rr, gg, bb, aa)
"#,
    },
    StdlibKernel {
        id: "optics.depth_fog",
        kind: StdlibKind::Optics,
        summary: "Atmospheric 3D depth fog using the camera Depth AOV (p0=density, p1=near_cut, c0=fog_color).",
        defaults: [0.85, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let z = depth(uv);
let far = clamp(1.0 - z - p1, 0.0, 1.0);
let fog = 1.0 - exp(-far * max(p0, 0.0) * 3.0);
let col = mix(color.xyz, c0.xyz * color.w, fog);
vec4(col, color.w)
"#,
    },
    StdlibKernel {
        id: "optics.depth_dof",
        kind: StdlibKind::Optics,
        summary: "Depth-aware circular bokeh DOF reading the camera Depth AOV (p0=focus_nearness, p1=aperture_blur).",
        defaults: [0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let z = depth(uv);
let aspect = vec2(size.y / max(size.x, 1.0), 1.0);
let coc = abs(z - p0) * p1 * 0.025;
let acc = for i in 0..8 (sum = sample(color, uv)) {
    let ang = float(i) * (tau / 8.0);
    let off = vec2(cos(ang), sin(ang)) * aspect * coc;
    sum + sample(color, uv + off)
};
acc / 9.0
"#,
    },
    StdlibKernel {
        id: "optics.velocity_blur",
        kind: StdlibKind::Optics,
        summary: "Camera/object motion blur driven by the 3D Velocity AOV (p0=shutter_scale).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let aspect = vec2(size.y / max(size.x, 1.0), 1.0);
let v = velocity(uv) * aspect * p0;
let acc = for i in -3..4 (sum = vec4(0.0, 0.0, 0.0, 0.0)) {
    sum + sample(color, uv + v * (float(i) / 6.0))
};
acc / 7.0
"#,
    },
    StdlibKernel {
        id: "optics.normal_relight",
        kind: StdlibKind::Optics,
        summary: "Screen-space 3D key relighting using the Normals AOV (p0=lx, p1=ly, p2=lz, p3=intensity, c0=light_color).",
        defaults: [0.6, -0.5, 0.8, 0.65, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let n = normalize(normal(uv));
let ldir = normalize(vec3(p0, p1, max(p2, 0.1)));
let ndl = max(dot(n, ldir), 0.0);
let rim = pow(clamp(1.0 - max(n.z, 0.0), 0.0, 1.0), 2.0) * 0.35;
let lit = color.xyz * (vec3(1.0) + c0.xyz * ((ndl + rim) * p3));
vec4(lit, color.w)
"#,
    },
    StdlibKernel {
        id: "optics.depth_edge",
        kind: StdlibKind::Optics,
        summary: "3D geometric ink contour from Depth + Normal discontinuities (p0=threshold, p1=width_px, c0=ink_color).",
        defaults: [0.06, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let step_uv = vec2(max(p1, 0.5), max(p1, 0.5)) / size;
let zc = depth(uv);
let zx = abs(depth(uv + vec2(step_uv.x, 0.0)) - zc);
let zy = abs(depth(uv + vec2(0.0, step_uv.y)) - zc);
let nc = normal(uv);
let nx = length(normal(uv + vec2(step_uv.x, 0.0)) - nc);
let ny = length(normal(uv + vec2(0.0, step_uv.y)) - nc);
let edge = smoothstep(p0 * 0.5, p0 * 1.5, zx + zy + (nx + ny) * 0.18);
vec4(mix(color.xyz, c0.xyz * color.w, edge), color.w)
"#,
    },
    StdlibKernel {
        id: "optics.lens_distort",
        kind: StdlibKind::Optics,
        summary: "Brown-Conrady radial barrel/pincushion lens distortion (p0=k1, p1=k2).",
        defaults: [0.18, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let d = uv - vec2(0.5, 0.5);
let r2 = dot(d, d);
let scale = 1.0 + p0 * r2 + p1 * r2 * r2;
sample(color, vec2(0.5, 0.5) + d * scale)
"#,
    },
    StdlibKernel {
        id: "optics.film_halation",
        kind: StdlibKind::Optics,
        summary: "Warm red-orange cinema film halation bloom around bright highlights (p0=threshold, p1=strength, p2=radius).",
        defaults: [0.8, 0.45, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let aspect = vec2(size.y / max(size.x, 1.0), 1.0);
let rad = max(p2, 0.1) * 0.012;
let glow = for i in 0..8 (acc = vec3(0.0)) {
    let ang = float(i) * (tau / 8.0);
    let s = sample(color, uv + vec2(cos(ang), sin(ang)) * aspect * rad).xyz;
    let hi = max(s - vec3(p0), vec3(0.0));
    acc + hi
};
let halo = (glow / 8.0) * vec3(1.0, 0.38, 0.12) * p1;
vec4(color.xyz + halo, color.w)
"#,
    },
    StdlibKernel {
        id: "optics.anamorphic_flare",
        kind: StdlibKind::Optics,
        summary: "Horizontal anamorphic cinema lens streak (p0=threshold, p1=intensity, p2=spread, c0=streak_tint).",
        defaults: [0.85, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let spread = max(p2, 0.1) * 0.04;
let streak = for i in -4..5 (acc = vec3(0.0)) {
    let w = 1.0 - abs(float(i)) / 5.0;
    let s = sample(color, uv + vec2(float(i) * spread * 0.25, 0.0)).xyz;
    acc + max(s - vec3(p0), vec3(0.0)) * w
};
vec4(color.xyz + (streak / 5.0) * c0.xyz * p1, color.w)
"#,
    },
    // ----------------------------------------------------------------- Pointwise Grades & Stylize
    StdlibKernel {
        id: "grade.exposure",
        kind: StdlibKind::Effect,
        summary: "Linear-light exposure & saturation grade (p0=stops, p1=saturation).",
        defaults: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let gain = pow(2.0, p0);
let c = color.xyz * gain;
let y = luma(c);
vec4(mix(vec3(y), c, max(p1, 0.0)), color.w)
"#,
    },
    StdlibKernel {
        id: "grade.filmic",
        kind: StdlibKind::Effect,
        summary: "ACES-inspired filmic shoulder tone curve with shadow lift and contrast (p0=exposure, p1=contrast, p2=saturation).",
        defaults: [0.0, 1.1, 1.05, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let x = max(rgb * pow(2.0, p0), vec3(0.0));
let aces = (x * (x * 2.51 + vec3(0.03))) / (x * (x * 2.43 + vec3(0.59)) + vec3(0.14));
let s = lin_to_srgb(clamp(aces, vec3(0.0), vec3(1.0)));
let ctr = clamp((s - vec3(0.5)) * max(p1, 0.1) + vec3(0.5), vec3(0.0), vec3(1.0));
let lin = srgb_to_lin(ctr);
let y = luma(lin);
vec4(mix(vec3(y), lin, max(p2, 0.0)) * a, a)
"#,
    },
    StdlibKernel {
        id: "grade.teal_orange",
        kind: StdlibKind::Effect,
        summary: "Split-tone cinema teal shadows / warm amber highlights (p0=strength).",
        defaults: [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let y = clamp(luma(rgb), 0.0, 1.0);
let shadow_tint = vec3(0.75, 0.96, 1.08);
let hi_tint = vec3(1.12, 1.0, 0.84);
let split = mix(shadow_tint, hi_tint, smoothstep(0.15, 0.85, y));
vec4(mix(color.xyz, color.xyz * split, clamp(p0, 0.0, 1.0)), a)
"#,
    },
    StdlibKernel {
        id: "grade.vignette",
        kind: StdlibKind::Effect,
        summary: "Smooth physical cos^4 optical lens vignetting (p0=strength, p1=softness).",
        defaults: [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let d = uv - vec2(0.5, 0.5);
let r2 = dot(d, d) * 2.2;
let falloff = pow(clamp(1.0 - r2 * max(p0, 0.0), 0.0, 1.0), 1.0 + max(p1, 0.0) * 2.0);
vec4(color.xyz * falloff, color.w)
"#,
    },
    StdlibKernel {
        id: "grade.mono_silver",
        kind: StdlibKind::Effect,
        summary: "High-contrast silver-gelatin monochrome with subtle film grain (p0=contrast, p1=grain).",
        defaults: [1.25, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let y = lin_to_srgb(clamp(luma(rgb), 0.0, 1.0));
let fseed = floor(time * 120.0 + 0.5);
let g = (hash21(px + vec2(fseed * 13.0, fseed * 7.0)) - 0.5) * p1;
let c = clamp((y - 0.5) * max(p0, 0.1) + 0.5 + g, 0.0, 1.0);
let lin = srgb_to_lin(c);
vec4(vec3(lin) * a, a)
"#,
    },
    StdlibKernel {
        id: "stylize.duotone",
        kind: StdlibKind::Effect,
        summary: "Luminance duotone mapping between c1 (shadows) and c0 (highlights) (p0=contrast).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let y = clamp(pow(max(luma(rgb), 0.0), max(p0, 0.1)), 0.0, 1.0);
vec4(mix(c1.xyz, c0.xyz, y) * a, a)
"#,
    },
    StdlibKernel {
        id: "stylize.scanlines",
        kind: StdlibKind::Effect,
        summary: "CRT horizontal scanlines with subtle RGB phosphor shimmer (p0=density, p1=strength).",
        defaults: [180.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let line = 0.5 + 0.5 * sin(uv.y * max(p0, 10.0) * tau);
let mask = 1.0 - p1 * (1.0 - line);
vec4(color.xyz * mask, color.w)
"#,
    },
    StdlibKernel {
        id: "stylize.glitch",
        kind: StdlibKind::Effect,
        summary: "Deterministic time/audio-reactive horizontal RGB slice glitch (p0=strength, p1=bands).",
        defaults: [0.35, 18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let band = floor(uv.y * max(p1, 2.0));
let n = hash21(vec2(band, floor(time * 12.0)));
let trigger = step(0.65, n);
let shift = (n - 0.5) * 0.08 * p0 * trigger * (1.0 + onset);
let r = sample(color, vec2(uv.x + shift, uv.y)).x;
let g = sample(color, uv).y;
let b = sample(color, vec2(uv.x - shift, uv.y)).z;
vec4(r, g, b, color.w)
"#,
    },
    // ----------------------------------------------------------------- Binary Transitions
    // Each is exactly `a` at `u = 0` and exactly `b` at `u = 1`, whatever the frame's shape and
    // its parameters: the first frame of a transition is drawn at 0 and the frame after its last
    // is `b` alone, so anything else comes or goes in one frame. One that moves a soft front
    // across a field (a wipe's distance along its angle, an iris's radius, a burn's noise) runs
    // the front from `s` before the field's least value on the frame to `s` past its greatest,
    // `s` being half the band's width, so the band is off the frame at both ends.
    StdlibKernel {
        id: "transition.dissolve",
        kind: StdlibKind::Transition,
        summary: "Smooth linear-light cross dissolve between a and b.",
        defaults: [0.0; 8],
        code: r#"
mix(sample(a, uv), sample(b, uv), smoothstep(0.0, 1.0, u))
"#,
    },
    StdlibKernel {
        id: "transition.luma_wipe",
        kind: StdlibKind::Transition,
        summary: "Luminance-keyed reveal of b through a's brightness map (p0=softness).",
        defaults: [0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let ca = sample(a, uv);
let cb = sample(b, uv);
let rgb_a = ca.xyz / max(ca.w, 1e-5);
let lum = clamp(lin_to_srgb(clamp(luma(rgb_a), 0.0, 1.0)), 0.0, 1.0);
let s = max(p0, 0.01);
let m = smoothstep(u * (1.0 + s) - s, u * (1.0 + s), lum);
mix(cb, ca, m)
"#,
    },
    StdlibKernel {
        id: "transition.radial_wave",
        kind: StdlibKind::Transition,
        summary: "Refractive concentric ripple transition from frame center (p0=frequency, p1=amplitude).",
        defaults: [22.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        // `r` is measured in `uv`, where a corner is `sqrt(0.5)` from the center on any frame.
        code: r#"
let d = uv - vec2(0.5, 0.5);
let r = length(d);
let env = sin(u * pi);
let wave = sin(r * max(p0, 1.0) - u * 10.0) * 0.025 * p1 * env;
let dir = d / max(r, 1e-4);
let ca = sample(a, uv + dir * wave);
let cb = sample(b, uv - dir * wave);
let s = 0.12 * 0.72;
let front = mix(-s, sqrt(0.5) + s, u);
let m = smoothstep(front - s, front + s, r);
mix(cb, ca, m)
"#,
    },
    StdlibKernel {
        id: "transition.chromatic_dissolve",
        kind: StdlibKind::Transition,
        summary: "Prism RGB split zoom dissolve peaking at the cut midpoint (p0=spread).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let env = sin(u * pi);
let d = (uv - vec2(0.5, 0.5)) * (0.03 * p0 * env);
let ca = vec4(
    sample(a, uv + d).x,
    sample(a, uv).y,
    sample(a, uv - d).z,
    sample(a, uv).w
);
let cb = vec4(
    sample(b, uv - d).x,
    sample(b, uv).y,
    sample(b, uv + d).z,
    sample(b, uv).w
);
mix(ca, cb, smoothstep(0.0, 1.0, u))
"#,
    },
    StdlibKernel {
        id: "transition.whip_blur",
        kind: StdlibKind::Transition,
        summary: "Directional whip-pan slide with integrated motion blur (p0=blur_strength).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let t = smoothstep(0.0, 1.0, u);
let speed = sin(u * pi) * 0.04 * max(p0, 0.0);
let acc = for i in -2..3 (sum = vec4(0.0)) {
    let shift = float(i) * speed * 0.25;
    let x = uv.x + t + shift;
    let sample_px = if x < 1.0 {
        sample(a, vec2(x, uv.y))
    } else {
        sample(b, vec2(x - 1.0, uv.y))
    };
    sum + sample_px
};
acc / 5.0
"#,
    },
    StdlibKernel {
        id: "transition.glitch_cut",
        kind: StdlibKind::Transition,
        summary: "Digital horizontal RGB block-tear transition (p0=bands, p1=displacement).",
        defaults: [20.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        // `hash21` is in `[0, 1)` and is 0 for the top row at `u = 0`, so a row takes `b` only
        // where its hash is strictly below `u`: none at 0, all at 1.
        code: r#"
let env = sin(u * pi);
let row = floor(uv.y * max(p0, 2.0));
let h = hash21(vec2(row, floor(u * 16.0)));
let dx = (h - 0.5) * 0.14 * p1 * env;
let ca = vec4(
    sample(a, vec2(uv.x + dx, uv.y)).x,
    sample(a, uv).y,
    sample(a, vec2(uv.x - dx, uv.y)).z,
    sample(a, uv).w
);
let cb = vec4(
    sample(b, vec2(uv.x - dx, uv.y)).x,
    sample(b, uv).y,
    sample(b, vec2(uv.x + dx, uv.y)).z,
    sample(b, uv).w
);
let pick = 1.0 - step(u, h);
mix(ca, cb, pick)
"#,
    },
    StdlibKernel {
        id: "transition.iris_reveal",
        kind: StdlibKind::Transition,
        summary: "Soft circular iris reveal from center (p0=softness).",
        defaults: [0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        // The edge opens to the frame's own farthest corner, so a wide frame's corners open by
        // the end and a tall frame's iris is not fully open long before it.
        code: r#"
let aspect = vec2(size.x / max(size.y, 1.0), 1.0);
let r = length((uv - vec2(0.5, 0.5)) * aspect);
let s = max(p0, 0.005);
let edge = mix(-s, length(aspect * 0.5) + s, u);
let m = smoothstep(edge - s, edge + s, r);
mix(sample(b, uv), sample(a, uv), m)
"#,
    },
    StdlibKernel {
        id: "transition.burn_edge",
        kind: StdlibKind::Transition,
        summary: "Glowing ember burn-through transition (p0=softness, c0=ember_color).",
        defaults: [0.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        // The luma is held to 0..1 so the noise is too: footage brighter than 1 would otherwise
        // lie past where the front ends, and never burn through.
        // The rim's offset is squared by multiplying: `pow` holds its base to 0 and up, so it
        // would make the rim 1 over everything behind the front.
        code: r#"
let ca = sample(a, uv);
let cb = sample(b, uv);
let n = 0.5 * clamp(luma(ca.xyz), 0.0, 1.0) + 0.5 * hash21(floor(uv * 24.0));
let s = max(p0, 0.02);
let front = mix(-s, 1.0 + s, u);
let m = smoothstep(front - s, front + s, n);
let off = (n - front) / (s * 0.6);
let rim = exp(-(off * off)) * sin(u * pi);
let base = mix(cb, ca, m);
vec4(base.xyz + c0.xyz * (rim * 1.8), base.w)
"#,
    },
    StdlibKernel {
        id: "optics.id_isolate",
        kind: StdlibKind::Optics,
        summary: "Exact O(1) 3D object/clip matte isolation via the camera Pass::Ids AOV (c0=target_id_color, p0=tolerance, p1=desat_bg, p2=dim_bg).",
        defaults: [0.025, 0.85, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let id_px = ids(uv);
let id_rgb = id_px.xyz / max(id_px.w, 1e-5);
let d = abs(lin_to_srgb(id_rgb) - lin_to_srgb(c0.xyz));
let dist = max(d.x, max(d.y, d.z));
let tol = max(p0, 0.005);
let matte = (1.0 - smoothstep(tol * 0.5, tol * 1.5, dist)) * step(0.5, id_px.w);
let lum = vec3(luma(color.xyz));
let bg = mix(color.xyz, lum, clamp(p1, 0.0, 1.0)) * clamp(1.0 - p2, 0.0, 1.0);
vec4(mix(bg, color.xyz, matte), color.w)
"#,
    },
    StdlibKernel {
        id: "grade.cdl",
        kind: StdlibKind::Effect,
        summary: "Exact ASC CDL primary grade for matchGrade (p0..p2=slope RGB, p3..p5=offset RGB, p6=power, p7=saturation).",
        defaults: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        code: r#"
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let sloped = rgb * vec3(p0, p1, p2) + vec3(p3, p4, p5);
let pw = vec3(max(p6, 0.05));
let mag = abs(sloped);
let powered = sign(sloped) * pow(max(mag, vec3(1e-7)), pw) * step(vec3(1e-7), mag);
let lum = vec3(luma(powered));
let out_rgb = mix(lum, powered, max(p7, 0.0));
vec4(out_rgb * a, a)
"#,
    },
    StdlibKernel {
        id: "grade.basic",
        kind: StdlibKind::Effect,
        summary: "Linear-light primary grade (p0=exposure_ev, p1=contrast, p2=saturation, p3=temp, p4=tint).",
        defaults: [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let gain = pow(2.0, clamp(p0, -8.0, 8.0));
let wb = vec3(1.0 + p3 * 0.25, 1.0 + p4 * 0.2, 1.0 - p3 * 0.25);
let lit = max(rgb * gain * wb, vec3(0.0));
let pivot = vec3(0.18);
let contrasted = max((lit - pivot) * max(p1, 0.0) + pivot, vec3(0.0));
let lum = vec3(luma(contrasted));
vec4(mix(lum, contrasted, max(p2, 0.0)) * a, a)
"#,
    },
    StdlibKernel {
        id: "grade.film_grain",
        kind: StdlibKind::Effect,
        summary: "Deterministic display-sRGB film grain calibrated for matchSensor (p0=amplitude, p1=size_px, p2=monochrome, p3=shadows, p4=midtones, p5=highlights).",
        defaults: [0.04, 1.0, 0.6, 1.0, 1.0, 1.0, 0.0, 0.0],
        code: r#"
let g = px / max(p1, 1.0);
let i = floor(g);
let f = g - i;
let u = f * f * (vec2(3.0, 3.0) - f * 2.0);
let tseed = floor(time * 120.0 + 0.5) * 17.0;
let o00 = vec2(0.0, 0.0);
let o10 = vec2(1.0, 0.0);
let o01 = vec2(0.0, 1.0);
let o11 = vec2(1.0, 1.0);
let sr = vec2(tseed, 1.0);
let sg = vec2(tseed + 7.0, 3.0);
let sb = vec2(tseed + 19.0, 9.0);
let nr = mix(mix(hash21(i + o00 + sr), hash21(i + o10 + sr), u.x), mix(hash21(i + o01 + sr), hash21(i + o11 + sr), u.x), u.y) - 0.5;
let ng = mix(mix(hash21(i + o00 + sg), hash21(i + o10 + sg), u.x), mix(hash21(i + o01 + sg), hash21(i + o11 + sg), u.x), u.y) - 0.5;
let nb = mix(mix(hash21(i + o00 + sb), hash21(i + o10 + sb), u.x), mix(hash21(i + o01 + sb), hash21(i + o11 + sb), u.x), u.y) - 0.5;
let mono = (nr + ng + nb) / 3.0;
let sat = 1.0 - clamp(p2, 0.0, 1.0);
let n_rgb = mix(vec3(mono), vec3(nr, ng, nb), sat);
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let base = clamp(rgb, vec3(0.0), vec3(1.0));
let hdr_head = max(rgb - vec3(1.0), vec3(0.0));
let neg_tail = min(rgb, vec3(0.0));
let srgb = lin_to_srgb(base);
let lum = clamp(luma(srgb), 0.0, 1.0);
let sh = 1.0 - smoothstep(0.0, 0.5, lum);
let hi = smoothstep(0.5, 1.0, lum);
let weight = p3 * sh + p4 * (1.0 - sh - hi) + p5 * hi;
let noisy = clamp(srgb + n_rgb * (max(p0, 0.0) * weight), vec3(0.0), vec3(1.0));
vec4((srgb_to_lin(noisy) + hdr_head + neg_tail) * a, a)
"#,
    },
    StdlibKernel {
        id: "transition.dip",
        kind: StdlibKind::Transition,
        summary: "Dip through solid color between a and b (c0=dip_color).",
        defaults: [0.0; 8],
        code: r#"
let ca = sample(a, uv);
let cb = sample(b, uv);
let dip_col = vec4(c0.xyz, 1.0);
if u < 0.5 {
    mix(ca, dip_col, clamp(u * 2.0, 0.0, 1.0))
} else {
    mix(dip_col, cb, clamp((u - 0.5) * 2.0, 0.0, 1.0))
}
"#,
    },
    StdlibKernel {
        id: "transition.wipe",
        kind: StdlibKind::Transition,
        summary: "Angled soft linear wipe from a to b (p0=angle_deg, p1=softness).",
        defaults: [0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        // Along `dir` the frame reaches `0.5 * (|cos| + |sin|)` either side of its center: 0.5
        // straight across or straight down, more at any other angle, where a corner lies
        // farther out than the sides do.
        code: r#"
let rad = p0 * (pi / 180.0);
let dir = vec2(cos(rad), sin(rad));
let proj = dot(uv - vec2(0.5, 0.5), dir);
let reach = 0.5 * (abs(dir.x) + abs(dir.y));
let s = max(p1, 0.002);
let front = mix(-reach - s, reach + s, u);
let m = smoothstep(front - s, front + s, proj);
mix(sample(b, uv), sample(a, uv), m)
"#,
    },
    StdlibKernel {
        id: "transition.track_wipe",
        kind: StdlibKind::Transition,
        summary: "Reveal of b in the order an `aux=<track>` picture's brightness gives, dark first (p0=softness, p1=invert, p2=edge_glow, c0=glow_color).",
        defaults: [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let ca = sample(a, uv);
let cb = sample(b, uv);
let lum = lin_to_srgb(clamp(luma(sample(aux, uv).xyz), 0.0, 1.0));
let when = mix(lum, 1.0 - lum, clamp(p1, 0.0, 1.0));
let s = max(p0, 0.005);
let edge = u * (1.0 + 2.0 * s) - s;
let base = mix(cb, ca, smoothstep(edge - s, edge + s, when));
let off = (when - edge) / s;
let glow = exp(-(off * off)) * sin(u * pi) * max(p2, 0.0);
vec4(base.xyz + c0.xyz * glow, base.w)
"#,
    },
    StdlibKernel {
        id: "matte.luma",
        kind: StdlibKind::Effect,
        summary: "Luminance matte keyer modulating premultiplied RGBA by smoothstepped luma (p0=low, p1=high, p2=invert).",
        defaults: [0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let a = color.w;
let rgb = color.xyz / max(a, 1e-5);
let lum = luma(rgb);
let lo = clamp(p0, 0.0, 0.99);
let hi = max(lo + 0.01, clamp(p1, 0.01, 1.0));
let raw_m = smoothstep(lo, hi, lum);
let m = mix(raw_m, 1.0 - raw_m, clamp(p2, 0.0, 1.0));
vec4(color.xyz * m, a * m)
"#,
    },
    StdlibKernel {
        id: "matte.track_luma",
        kind: StdlibKind::Effect,
        summary: "External track luminance matte using `aux=<track>` (p0=low, p1=high, p2=invert).",
        defaults: [0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let aux_px = sample(aux, uv);
let aux_rgb = aux_px.xyz / max(aux_px.w, 1e-5);
let lum = clamp(luma(aux_rgb) * aux_px.w, 0.0, 1.0);
let lo = clamp(p0, 0.0, 0.99);
let hi = max(lo + 0.01, clamp(p1, 0.01, 1.0));
let raw_m = smoothstep(lo, hi, lum);
let m = mix(raw_m, 1.0 - raw_m, clamp(p2, 0.0, 1.0));
vec4(color.xyz * m, color.w * m)
"#,
    },
    StdlibKernel {
        id: "matte.track_alpha",
        kind: StdlibKind::Effect,
        summary: "External track alpha matte using `aux=<track>` (p0=low, p1=high, p2=invert).",
        defaults: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let a_aux = clamp(sample(aux, uv).w, 0.0, 1.0);
let lo = clamp(p0, 0.0, 0.99);
let hi = max(lo + 0.01, clamp(p1, 0.01, 1.0));
let raw_m = clamp((a_aux - lo) / (hi - lo), 0.0, 1.0);
let m = mix(raw_m, 1.0 - raw_m, clamp(p2, 0.0, 1.0));
vec4(color.xyz * m, color.w * m)
"#,
    },
    // ----------------------------------------------------------------- 3D Surface Manifold Shaders
    StdlibKernel {
        id: "surface.curvature_cavity",
        kind: StdlibKind::Surface,
        summary: "DEC mean-curvature ridge highlight and cavity shading on gen=mesh (p0=strength, p1=bias, c0=ridge_color, c1=cavity_color).",
        defaults: [0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let h = clamp((curvature - p1) * 0.25, -1.0, 1.0);
let s = clamp(p0, 0.0, 2.0);
let ridge = max(h, 0.0) * s;
let cavity = max(-h, 0.0) * s;
let tint = mix(base_color.xyz, c0.xyz, clamp(ridge, 0.0, 1.0));
let shaded = mix(tint, c1.xyz, clamp(cavity, 0.0, 1.0));
vec4(max(shaded, vec3(0.0)), base_color.w)
"#,
    },
    StdlibKernel {
        id: "surface.rim_fresnel",
        kind: StdlibKind::Surface,
        summary: "View-dependent Schlick Fresnel rim glow on gen=mesh (p0=power, p1=intensity, c0=rim_color).",
        defaults: [3.0, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let n = normalize(normal);
let v = normalize(view_dir);
let ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
let rim = pow(1.0 - ndotv, max(p0, 0.25)) * max(p1, 0.0);
vec4(max(base_color.xyz + c0.xyz * rim, vec3(0.0)), base_color.w)
"#,
    },
    StdlibKernel {
        id: "surface.iridescent",
        kind: StdlibKind::Surface,
        summary: "Thin-film interference shift driven by viewing angle, DEC curvature, and time (p0=strength, p1=frequency, p2=curvature_shift, p3=speed).",
        defaults: [0.55, 2.5, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0],
        code: r#"
let n = normalize(normal);
let v = normalize(view_dir);
let ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
let phase = (1.0 - ndotv) * max(p1, 0.1) * tau + curvature * p2 + time * p3;
let film = vec3(
    0.5 + 0.5 * cos(phase),
    0.5 + 0.5 * cos(phase + 2.0943951),
    0.5 + 0.5 * cos(phase + 4.1887902)
);
let s = clamp(p0, 0.0, 1.0);
let col = mix(base_color.xyz, base_color.xyz * (0.4 + 1.2 * film), s);
vec4(max(col, vec3(0.0)), base_color.w)
"#,
    },
];
